"""Trusted synthetic context, never model-supplied."""
import json
import sys
from pathlib import Path
from anwkalan_ai_agents.engine_tools import ToolContext, build_engine_tools
from anwkalan_ai_agents.tool_bridge import ScopedToolBridge
from anwkalan_ai_agents.mcp_bridge import ScopedMCP

source = json.loads(Path(__file__).with_name("number-4.kll.json").read_text())
scope = build_engine_tools(ToolContext(
    assistance_allowed=True, autonomy_check=False,
    grants=frozenset({"pedagogy.decide","math.verify","mastery.calculate","kll.compile"}),
    decision={"outcome":"failure","consecutive_failures":2},
    mastery={"score":0.8,"difficulty":2,"hints":1,"hint_penalty":0.5,"days_since_practice":14},
    kll_source=source,
), max_calls=5)
ScopedMCP(ScopedToolBridge(scope)).serve(sys.stdin,sys.stdout)
