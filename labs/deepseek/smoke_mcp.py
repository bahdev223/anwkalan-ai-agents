"""Real DSH runtime, scripted Messages SSE and actual Engine via MCP."""
import json, os, sys, tempfile, pathlib, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from deepseek_harness import DeepSeekHarness
from anwkalan_engine.pedagogy import decide_next_action

DISABLED=("persistent-bash","persistent-pwsh","tool-fs","tool-working-directory","session-log-deepseek","plugin-package-inventory-deepseek")
seen=[]
name="mcp__pedagogy__decide"
expected=decide_next_action({"outcome":"failure","consecutive_failures":2})
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        payload=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tools=[t.get("name") or t.get("function",{}).get("name") for t in payload.get("tools",[])]
        turn=len(seen)
        tool_results=[block for msg in payload.get("messages",[]) if isinstance(msg.get("content"),list) for block in msg["content"] if isinstance(block,dict) and block.get("type")=="tool_result"]
        seen.append({"path":self.path,"tools":tools,"max_tokens":payload.get("max_tokens"),"tool_results":tool_results})
        if turn==0:
            block={"type":"tool_use","id":"toolu_decide","name":name,"input":{}}
            delta={"type":"input_json_delta","partial_json":json.dumps({"outcome":"failure","consecutive_failures":2})}
            stop="tool_use"
        else:
            block={"type":"text","text":""}
            delta={"type":"text_delta","text":"Compte chaque objet une seule fois."}
            stop="end_turn"
        events=[("message_start",{"type":"message_start","message":{"id":"msg_"+str(turn),"type":"message","role":"assistant","content":[],"model":"deepseek-v4-flash","stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":20,"output_tokens":0}}}),("content_block_start",{"type":"content_block_start","index":0,"content_block":block}),("content_block_delta",{"type":"content_block_delta","index":0,"delta":delta}),("content_block_stop",{"type":"content_block_stop","index":0}),("message_delta",{"type":"message_delta","delta":{"stop_reason":stop,"stop_sequence":None},"usage":{"output_tokens":10}}),("message_stop",{"type":"message_stop"})]
        raw=("".join("event: "+kind+"\ndata: "+json.dumps(event)+"\n\n" for kind,event in events)).encode()
        self.send_response(200);self.send_header("Content-Type","text/event-stream");self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
threading.Thread(target=server.serve_forever,daemon=True).start()
with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp);home=root/"home";home.mkdir();work=root/"workspace";work.mkdir()
    patch=root/"safe.yml"
    server_path=str(pathlib.Path(__file__).with_name("mcp_fixture.py"))
    patch.write_text("\n".join(f"- id: {n}\n  disabled: true" for n in DISABLED)+"\n- insert:\n    - id: mcp-pedagogy\n      name: '@deepseek-ai/dsh-mcp-client'\n      config:\n        serverName: pedagogy\n        transport: stdio\n        command: "+json.dumps(sys.executable)+"\n        args: ["+json.dumps(server_path)+"]\n        failOnStartupError: true\n        startupTimeoutMs: 10000\n        toolCallTimeoutMs: 3000\n")
    os.environ.update({"DSH_HOME":str(home),"DEEPSEEK_API_KEY":"synthetic-only","DEEPSEEK_BASE_URL":f"http://127.0.0.1:{server.server_port}","DSH_SYSTEM_PROMPT":"Use the pedagogy decision tool before giving a hint."})
    try:
        with DeepSeekHarness(dsh_home=str(home),cwd=str(work),profile="sdk-minimal",provider="deepseek-official",model="deepseek-v4-flash",max_tokens=128,patches=(str(patch),),initialize_timeout_seconds=20,request_timeout_seconds=20) as h:
            result=h.run("Synthetic task: two failures. Call pedagogy.decide then give a hint.",session_id="mcp-synthetic-01")
            print("FINISH",result.finish_reason,"TEXT",result.final_response,flush=True)
            assert result.finish_reason=="completed"
    finally:
        print("REQUESTS",json.dumps(seen,ensure_ascii=False),flush=True)
    assert len(seen)==2,seen
    assert name in seen[0]["tools"],seen
    allowed = {name, "list_mcp_resources", "read_mcp_resource", "list_mcp_resource_templates"}
    assert all(set(request["tools"]) == allowed for request in seen),seen
    assert all(request["max_tokens"] == 128 for request in seen),seen
    assert expected["decision"]=="GIVE_HINT"
    assert "GIVE_HINT" in json.dumps(seen[1]["tool_results"]),seen
    assert "SECOND_FAILURE" in json.dumps(seen[1]["tool_results"]),seen
    assert "primary-mali-v1" in json.dumps(seen[1]["tool_results"]),seen
    print("NATIVE_MCP_ENGINE_PASS",flush=True)
server.shutdown()
