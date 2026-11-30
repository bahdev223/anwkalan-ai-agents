"""Provider-neutral projection of a task-scoped tool registry."""
from .engine_tools import ScopedEngineTools
from .tool_registry import ToolDenied

class ScopedToolBridge:
    def __init__(self, scope: ScopedEngineTools):
        self._scope = scope
        self._names = {}
        self._descriptions = []
        for spec in scope.describe():
            public_name = spec["name"].replace(".", "_")
            if public_name in self._names:
                raise ValueError("Duplicate projected tool name")
            self._names[public_name] = spec["name"]
            self._descriptions.append({
                "name": public_name,
                "description": "Read-only ANW KALAN tool: " + spec["name"],
                "inputSchema": spec["inputSchema"],
                "annotations": {"readOnlyHint": True, "destructiveHint": False},
            })

    def describe(self):
        from copy import deepcopy
        return deepcopy(self._descriptions)

    def invoke(self, name, arguments):
        # Unknown names are deliberately forwarded as an ungranted sentinel:
        # denied calls consume the same task budget.
        return self._scope.invoke(self._names.get(name, "__ungranted__"), arguments)
