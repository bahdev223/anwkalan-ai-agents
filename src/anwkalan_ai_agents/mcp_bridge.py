"""Minimal protocol adapter for the isolated stdio lab, not a network server."""
import json
from .tool_bridge import ScopedToolBridge

class ScopedMCP:
    def __init__(self, bridge: ScopedToolBridge):
        self.bridge = bridge

    def handle(self, method, params):
        if method == "initialize":
            return {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                    "serverInfo": {"name": "anw-scoped-lab", "version": "0.1.0"}}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self.bridge.describe()}
        if method == "tools/call":
            try:
                result = self.bridge.invoke(params.get("name"), params.get("arguments", {}))
                return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                        "isError": False}
            except Exception:
                return {"content": [{"type": "text", "text": "Invalid, forbidden or unavailable tool call"}],
                        "isError": True}
        raise KeyError(method)

    def serve(self, stdin, stdout):
        for line in stdin:
            try:
                request = json.loads(line)
                if not isinstance(request, dict) or "id" not in request:
                    continue
                response = {"jsonrpc": "2.0", "id": request["id"]}
                try:
                    response["result"] = self.handle(request["method"], request.get("params", {}))
                except KeyError:
                    response["error"] = {"code": -32601, "message": "Method not found"}
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()
            except (ValueError, TypeError, KeyError):
                continue
