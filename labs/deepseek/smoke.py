"""Native SDK smoke test; local synthetic model only; no external network."""
import json
import os
import tempfile
import pathlib
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from deepseek_harness import DeepSeekHarness

DISABLED = ("persistent-bash", "persistent-pwsh", "tool-fs", "tool-working-directory",
            "session-log-deepseek", "plugin-package-inventory-deepseek")
PATCH = "\n".join(f"- id: {name}\n  disabled: true" for name in DISABLED) + "\n"
seen = []

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        seen.append({"path": self.path, "keys": sorted(payload),
                     "tools": [t.get("function", {}).get("name") for t in payload.get("tools", [])],
                     "model": payload.get("model"), "max_tokens": payload.get("max_tokens"),
                     "stream": payload.get("stream")})
        events = [
            ("message_start", {"type":"message_start","message":{"id":"msg_synthetic","type":"message","role":"assistant","content":[],"model":"deepseek-v4-flash","stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":20,"output_tokens":0}}}),
            ("content_block_start", {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
            ("content_block_delta", {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Compte chaque objet une seule fois."}}),
            ("content_block_stop", {"type":"content_block_stop","index":0}),
            ("message_delta", {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":None},"usage":{"output_tokens":10}}),
            ("message_stop", {"type":"message_stop"})
        ]
        data = "".join("event: "+kind+"\ndata: "+json.dumps(event)+"\n\n" for kind,event in events)
        raw = data.encode()
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream")
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp)
    home=root/"home"; home.mkdir()
    work=root/"workspace"; work.mkdir()
    patch=root/"safe.yml"; patch.write_text(PATCH)
    os.environ.update({"DSH_HOME":str(home),"DEEPSEEK_API_KEY":"synthetic-only",
                       "DEEPSEEK_BASE_URL":f"http://127.0.0.1:{server.server_port}",
                       "DSH_SYSTEM_PROMPT":"Give only a pedagogical hint. No grade."})
    p=subprocess.run(["dsh","--profile","sdk-minimal","--patch",str(patch),"--dump-config"],
                     capture_output=True,text=True,check=True,timeout=15)
    for name in DISABLED:
        block=p.stdout.split("- id: "+name+"\n",1)[1].split("\n- id:",1)[0]
        assert "disabled: true" in block,name
    print("SIX_PLUGINS_DISABLED",flush=True)
    try:
        with DeepSeekHarness(dsh_home=str(home),cwd=str(work),profile="sdk-minimal",
                            provider="deepseek-official",model="deepseek-v4-flash",
                            max_tokens=128,patches=(str(patch),),
                            initialize_timeout_seconds=15,request_timeout_seconds=15) as harness:
            result=harness.run("Synthetic lesson: give a counting hint, not the answer.",session_id="synthetic-01")
            print("FINISH",result.finish_reason,"TEXT",result.final_response,flush=True)
            assert result.finish_reason=="completed"
            assert result.final_response=="Compte chaque objet une seule fois."
    finally:
        print("REQUESTS",json.dumps(seen),flush=True)
    assert len(seen)==1,seen
    assert seen[0]["path"]=="/v1/messages",seen
    assert seen[0]["tools"]==[],seen
    assert seen[0]["max_tokens"]==128,seen
    assert set(seen[0]["keys"]) <= {"max_tokens","messages","model","output_config","stream","system","thinking"},seen
    print("NATIVE_MOCK_PASS",flush=True)
server.shutdown()
