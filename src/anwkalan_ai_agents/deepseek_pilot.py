"""Private, explicitly enabled, one-turn native DeepSeek pilot."""
import asyncio
import hashlib
import hmac
import json
import os
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4
from fastapi import FastAPI, Request, HTTPException
from .harnesses.deepseek import LAB_PATCH, official_sdk_factory
from .financial_budget import FinancialStore, Tariff
from .live_config import LiveRoute
from .live_transport import post_json
from .paid_dispatch import dispatch_once, CallReceipt

MODEL="deepseek-flash"
TENANT="deepseek-private-pilot"
TARIFF=Tariff("deepseek-flash-peak-20261201",300000,1200000)
LOCK=threading.Lock()
app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)

def key():
    if os.environ.get("AGENTS_DEEPSEEK_PILOT")!="1":
        raise RuntimeError("Pilot disabled")
    return LiveRoute("deepseek",MODEL,Path("/run/secrets/deepseek")).read_key()

def ledger():
    store=FinancialStore("/state/pilot.db")
    with store._tx() as db:
        db.execute("INSERT OR IGNORE INTO financial_accounts(tenant,cap) VALUES(?,?)",(TENANT,1000000))
    return store

def text_blocks(content):
    if isinstance(content,str):
        return content
    if isinstance(content,list) and all(isinstance(b,dict) and b.get("type")=="text"
                                       and isinstance(b.get("text"),str) for b in content):
        return "\n".join(b["text"] for b in content)
    raise ValueError("Only text supported")

def validate(body):
    if not isinstance(body,dict) or set(body)-{"model","messages","max_tokens","temperature","stream"}:
        raise ValueError("Unsupported request fields")
    if body.get("model")!=MODEL or body.get("stream",False) is not False:
        raise ValueError("Unsupported model or streaming")
    cap=body.get("max_tokens")
    if type(cap) is not int or not 1<=cap<=512:
        raise ValueError("Output cap 1–512")
    msgs=body.get("messages")
    if not isinstance(msgs,list) or not 1<=len(msgs)<=32:
        raise ValueError("Invalid messages")
    if any(not isinstance(m,dict) or set(m)!={"role","content"} or
           m["role"] not in ("system","user","assistant") or not isinstance(m["content"],str)
           for m in msgs) or msgs[-1]["role"]!="user":
        raise ValueError("Text messages only")
    if len(json.dumps(msgs,ensure_ascii=False).encode())>32768:
        raise ValueError("Context too large")
    return msgs,cap

class Upstream:
    route="deepseek"
    def __init__(self,secret,payload):
        self.secret=secret
        self.payload=payload
        self.receipt_id=None
    def invoke(self,*,input_limit,output_limit):
        body=post_json("api.deepseek.com","/anthropic/v1/messages",
            {"x-api-key":self.secret,"anthropic-version":"2023-06-01"},
            {**self.payload,"model":MODEL,"max_tokens":output_limit,"stream":False,
             "thinking":{"type":"disabled"}},25)
        if not isinstance(body,dict) or body.get("model") not in (MODEL,"DeepSeek-V4.1-Flash-1017"):
            raise ValueError("Unreviewed model response")
        usage=body["usage"]
        counts=[usage["input_tokens"],usage.get("cache_read_input_tokens",0),
                usage.get("cache_creation_input_tokens",0),usage["output_tokens"]]
        if any(type(v) is not int or v<0 for v in counts) or usage.get("server_tool_use"):
            raise ValueError("Invalid usage")
        rid=body["id"]
        if not isinstance(rid,str) or not rid:
            raise ValueError("Missing response id")
        self.receipt_id=rid
        draft=""
        if body.get("stop_reason") in ("end_turn","stop_sequence"):
            draft=text_blocks(body["content"])
        return CallReceipt(draft,sum(counts[:3]),counts[3],
            "deepseek:"+hashlib.sha256(rid.encode()).hexdigest())

def run_native(msgs,cap,secret):
    store=ledger()
    mid=store.submit(tenant=TENANT,idempotency_key=str(uuid4()),harness="deepseek",payload={})
    store.authorize_mission(tenant=TENANT,mission_id=mid,cap_microusd=301000,
        tariff=TARIFF,max_input=1000000,max_output=512,max_calls=1)
    lease=store.claim(owner="native-pilot",harnesses=["deepseek"],lease_seconds=90)
    if lease is None or lease.mission_id!=mid:
        raise RuntimeError("Pilot queue unavailable")
    received=[]
    gate=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            try:
                with gate:
                    if received or self.path!="/v1/messages":
                        raise ValueError("Only one model turn")
                    received.append(None)
                size=int(self.headers["Content-Length"])
                if not 0<size<=1000000:
                    raise ValueError("Invalid request length")
                data=json.loads(self.rfile.read(size))
                if data.get("model")!=MODEL or data.get("tools") or data.get("mcp_servers"):
                    raise ValueError("Unexpected native capability")
                system=text_blocks(data.get("system",""))
                messages=[{"role":m["role"],"content":text_blocks(m["content"])}
                          for m in data["messages"]]
                if any(m["role"] not in ("user","assistant") for m in messages):
                    raise ValueError("Unexpected native role")
                transport=Upstream(secret,{"system":system,"messages":messages})
                receipt=dispatch_once(store,lease,call_id="native-turn-1",
                    input_limit=1000000,output_limit=cap,transport=transport,expected_tariff=TARIFF)
                received[0]=receipt
                rid=transport.receipt_id
                events=[
                    ("message_start",{"type":"message_start","message":{"id":rid,"type":"message",
                     "role":"assistant","content":[],"model":MODEL,"stop_reason":None,"stop_sequence":None,
                     "usage":{"input_tokens":receipt.input_tokens,"output_tokens":0}}}),
                    ("content_block_start",{"type":"content_block_start","index":0,
                     "content_block":{"type":"text","text":""}}),
                    ("content_block_delta",{"type":"content_block_delta","index":0,
                     "delta":{"type":"text_delta","text":receipt.draft}}),
                    ("content_block_stop",{"type":"content_block_stop","index":0}),
                    ("message_delta",{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":None},
                     "usage":{"input_tokens":receipt.input_tokens,"output_tokens":receipt.output_tokens}}),
                    ("message_stop",{"type":"message_stop"})]
                raw="".join("event: "+k+"\ndata: "+json.dumps(v,ensure_ascii=False)+"\n\n" for k,v in events).encode()
                self.send_response(200);self.send_header("Content-Type","text/event-stream")
                self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
            except Exception:
                self.send_error(503,"Native pilot unavailable")
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with TemporaryDirectory(prefix="anw-native-live-") as tmp:
            root=Path(tmp);home=root/"home";home.mkdir();work=root/"work";work.mkdir()
            patch=root/"safe.yml";patch.write_text(LAB_PATCH)
            system="\n".join(m["content"] for m in msgs if m["role"]=="system")
            prompt=json.dumps([m for m in msgs if m["role"]!="system"],ensure_ascii=False)
            with official_sdk_factory(dsh_home=str(home),cwd=str(work),profile="sdk-minimal",
                provider="deepseek-official",model=MODEL,max_tokens=cap,patches=(str(patch),),
                env={"DEEPSEEK_API_KEY":"loopback-only","DEEPSEEK_BASE_URL":f"http://127.0.0.1:{server.server_port}",
                     "DSH_SYSTEM_PROMPT":system},initialize_timeout_seconds=15,
                request_timeout_seconds=35) as harness:
                result=harness.run(prompt,session_id=str(uuid4()))
            if len(received)!=1 or received[0] is None or result.finish_reason!="completed":
                raise RuntimeError("Native run incomplete")
            receipt=received[0]
            if not isinstance(result.final_response,str) or result.final_response.strip()!=receipt.draft.strip():
                raise RuntimeError("Native draft mismatch")
            store.finish(lease,result={"verified":False,"runtime":"deepseek-harness",
                                       "input_tokens":receipt.input_tokens,"output_tokens":receipt.output_tokens})
            return {"id":"anw-"+mid,"object":"chat.completion","model":MODEL,
                    "choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":receipt.draft}}],
                    "usage":{"prompt_tokens":receipt.input_tokens,"completion_tokens":receipt.output_tokens,
                             "total_tokens":receipt.input_tokens+receipt.output_tokens}}
    except Exception:
        try:store.interrupt(lease)
        except Exception:pass
        raise
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)

@app.get("/health/ready")
def ready():
    key()
    return {"status":"ready","runtime":"deepseek-harness","model":MODEL}

@app.get("/internal/budget")
def budget(request:Request):
    secret=key()
    if not hmac.compare_digest(request.headers.get("Authorization",""),"Bearer "+secret):
        raise HTTPException(401,"Unauthorized")
    return ledger().summary(tenant=TENANT)

@app.post("/v1/chat/completions")
async def completions(request:Request):
    secret=key()
    if not hmac.compare_digest(request.headers.get("Authorization",""),"Bearer "+secret):
        raise HTTPException(401,"Unauthorized")
    raw=bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw)>65536:
            raise HTTPException(413,"Request too large")
    try:msgs,cap=validate(json.loads(raw))
    except Exception:raise HTTPException(422,"Unsupported text-only pilot request") from None
    if not LOCK.acquire(blocking=False):
        raise HTTPException(429,"Pilot busy")
    def execute():
        try:return run_native(msgs,cap,secret)
        finally:LOCK.release()
    try:return await asyncio.to_thread(execute)
    except Exception:raise HTTPException(503,"DeepSeek pilot unavailable; do not retry automatically") from None
