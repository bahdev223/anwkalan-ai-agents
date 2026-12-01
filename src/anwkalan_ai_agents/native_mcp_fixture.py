"""Single trusted math-only scope in a disposable offline child."""
import sys
from .engine_tools import ToolContext,build_engine_tools
from .tool_bridge import ScopedToolBridge
from .mcp_bridge import ScopedMCP

if __name__=="__main__":
    scope=build_engine_tools(ToolContext(True,False,frozenset({"math.verify"})),max_calls=2)
    ScopedMCP(ScopedToolBridge(scope)).serve(sys.stdin,sys.stdout)
