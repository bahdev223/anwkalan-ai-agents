"""Optional OpenAI Agents SDK tool adapter; no model calls on construction."""
import json
from importlib.metadata import version
from .base import HarnessUnavailable
from ..tool_bridge import ScopedToolBridge

SDK_VERSION = "0.26.1"

def build_openai_tools(bridge: ScopedToolBridge):
    try:
        if version("openai-agents") != SDK_VERSION:
            raise HarnessUnavailable("Unreviewed OpenAI Agents SDK version")
        from agents import FunctionTool
    except ImportError:
        raise HarnessUnavailable("OpenAI Agents SDK unavailable") from None
    def bind(name):
        async def invoke(_context, arguments):
            try:
                # Invalid JSON must also consume a call slot.
                try:
                    payload = json.loads(arguments)
                except (TypeError, ValueError):
                    payload = None
                result = bridge.invoke(name, payload)
                return json.dumps({"ok": True, "result": result}, ensure_ascii=False)
            except Exception:
                return json.dumps({"ok": False, "error": "Invalid, forbidden or unavailable tool call"})
        return invoke
    return [FunctionTool(name=spec["name"], description=spec["description"],
                         params_json_schema=spec["inputSchema"],
                         on_invoke_tool=bind(spec["name"]))
            for spec in bridge.describe()]
