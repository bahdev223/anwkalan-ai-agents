"""Typed, read-only business tool boundary; not a native SDK bridge yet."""
from dataclasses import dataclass
from collections.abc import Callable
from pydantic import BaseModel, ConfigDict, Field
import json

class ToolDenied(PermissionError):
    pass

class PedagogicalDecisionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: str = Field(pattern="^(success|failure)$")
    consecutive_failures: int = Field(default=0, ge=0, le=100)

@dataclass(frozen=True)
class ToolSpec:
    name: str
    schema: type[BaseModel]
    handler: Callable

class ToolRegistry:
    def __init__(self, tools: tuple[ToolSpec, ...]):
        self._tools = {tool.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("Duplicate tool")

    def invoke(self, name: str, arguments: dict, *, granted_tools: frozenset[str]) -> dict:
        # grants must be supplied by trusted server policy, never the model.
        if name not in granted_tools or name not in self._tools:
            raise ToolDenied("Tool not granted")
        tool = self._tools[name]
        payload = tool.schema.model_validate(arguments)
        result = tool.handler(payload.model_dump())
        if not isinstance(result, dict) or len(json.dumps(result, allow_nan=False)) > 16000:
            raise ValueError("Invalid tool result")
        return result

def pedagogy_tools(decide: Callable) -> ToolRegistry:
    # The trusted caller supplies the deterministic Engine adapter.
    return ToolRegistry((ToolSpec("pedagogy.decide", PedagogicalDecisionInput, decide),))
