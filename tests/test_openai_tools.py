import asyncio
import json
import pytest
from anwkalan_ai_agents.engine_tools import ToolContext, build_engine_tools
from anwkalan_ai_agents.tool_bridge import ScopedToolBridge
from anwkalan_ai_agents.harnesses.openai_tools import build_openai_tools

pytest.importorskip("anwkalan_engine")
agents = pytest.importorskip("agents")

def test_official_sdk_tools_share_scope():
    scope = build_engine_tools(ToolContext(True, False, frozenset({"pedagogy.decide","math.verify"}),
        decision={"outcome":"failure","consecutive_failures":2}), max_calls=3)
    tools = {t.name:t for t in build_openai_tools(ScopedToolBridge(scope))}
    assert all(isinstance(t,agents.FunctionTool) for t in tools.values())
    assert set(tools) == {"pedagogy_decide","math_verify"}
    async def run():
        result = json.loads(await tools["pedagogy_decide"].on_invoke_tool(None,"{}"))
        assert result["result"]["decision"] == "GIVE_HINT"
        result = json.loads(await tools["math_verify"].on_invoke_tool(None,'{"left":"2+2","right":"4"}'))
        assert result["result"]["equivalent"] is True
        assert not json.loads(await tools["pedagogy_decide"].on_invoke_tool(None,'{"outcome":"success"}'))["ok"]
        assert not json.loads(await tools["pedagogy_decide"].on_invoke_tool(None,"{}"))["ok"]
    asyncio.run(run())
    assert scope.remaining == 0
