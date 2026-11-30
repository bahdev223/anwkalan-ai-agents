"""Small, versioned boundary; business policy remains with the caller."""
from dataclasses import dataclass
from typing import Protocol
from pydantic import BaseModel, ConfigDict, Field

class HarnessUnavailable(RuntimeError):
    pass

class AgentTask(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    objective: str = Field(min_length=1, max_length=4000)
    learner_message: str = Field(min_length=1, max_length=8000)
    pedagogical_decision: str = Field(min_length=1, max_length=128)
    assistance_allowed: bool
    autonomy_check: bool = False
    required_capabilities: frozenset[str] = frozenset({"draft_text"})
    max_tokens: int = Field(default=800, ge=1, le=2000)

@dataclass(frozen=True)
class HarnessResult:
    harness: str
    model: str
    draft: str
    finish_reason: str
    verified: bool = False

class AgentHarness(Protocol):
    name: str
    capabilities: frozenset[str]
    def run(self, task: AgentTask) -> HarnessResult: ...
