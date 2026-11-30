import json
import pytest
from anwkalan_ai_agents.engine_tools import ToolContext, build_engine_tools
from anwkalan_ai_agents.tool_bridge import ScopedToolBridge
from anwkalan_ai_agents.mcp_bridge import ScopedMCP

pytest.importorskip("anwkalan_engine")

def make(grants=frozenset({"pedagogy.decide"}), budget=3):
    scope = build_engine_tools(ToolContext(True, False, grants, decision={"outcome":"failure","consecutive_failures":2}), max_calls=budget)
    return scope, ScopedMCP(ScopedToolBridge(scope))

def call(server, name, args):
    return server.handle("tools/call", {"name":name,"arguments":args})

def test_listing_only_granted_tool_and_frozen_input():
    scope, server = make()
    tools = server.handle("tools/list", {})["tools"]
    assert [t["name"] for t in tools] == ["pedagogy_decide"]
    assert tools[0]["inputSchema"]["additionalProperties"] is False
    assert call(server,"pedagogy_decide",{"outcome":"success"})["isError"]
    result = call(server,"pedagogy_decide",{})
    assert not result["isError"]
    assert json.loads(result["content"][0]["text"])["decision"] == "GIVE_HINT"
    assert call(server,"math_verify",{"left":"1","right":"1"})["isError"]
    assert scope.remaining == 0
    assert call(server,"pedagogy_decide",{})["isError"]

def test_unknown_resources_not_available():
    _,server = make()
    with pytest.raises(KeyError):
        server.handle("resources/read",{"uri":"file:///etc/passwd"})
