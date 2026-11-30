"""Offline, single-tool MCP stdio fixture; not a production server."""
import json
import sys
from anwkalan_ai_agents.tool_registry import pedagogy_tools, ToolDenied
from anwkalan_engine.pedagogy import decide_next_action

registry = pedagogy_tools(decide_next_action)
grants = frozenset({"pedagogy.decide"})
schema = {"type":"object","properties":{"outcome":{"type":"string","enum":["success","failure"]},"consecutive_failures":{"type":"integer","minimum":0,"maximum":100}},"required":["outcome"],"additionalProperties":False}

def handle(method, params):
    if method == "initialize":
        return {"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"anw-pedagogy-lab","version":"0.1.0"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools":[{"name":"decide","description":"Read-only deterministic pedagogical decision","inputSchema":schema,"annotations":{"readOnlyHint":True,"destructiveHint":False}}]}
    if method == "tools/call":
        try:
            if params.get("name") != "decide":
                raise ToolDenied("Not granted")
            result = registry.invoke("pedagogy.decide",params.get("arguments",{}),granted_tools=grants)
            return {"content":[{"type":"text","text":json.dumps(result,ensure_ascii=False)}],"isError":False}
        except Exception:
            return {"content":[{"type":"text","text":"Invalid or forbidden tool request"}],"isError":True}
    raise KeyError(method)

if __name__ == "__main__":
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if "id" not in request:
                continue
            response={"jsonrpc":"2.0","id":request["id"]}
            try:
                response["result"]=handle(request["method"],request.get("params",{}))
            except KeyError:
                response["error"]={"code":-32601,"message":"Method not found"}
            print(json.dumps(response,ensure_ascii=False),flush=True)
        except (ValueError,TypeError,KeyError):
            continue
