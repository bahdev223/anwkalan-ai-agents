"""Explicit routing, without retrying uncertain/billable native runs."""
from .base import AgentHarness, AgentTask, HarnessResult, HarnessUnavailable

class HarnessRouter:
    def __init__(self):
        self._harnesses: dict[str, AgentHarness] = {}

    def register(self, harness: AgentHarness) -> None:
        if harness.name in self._harnesses:
            raise ValueError("Duplicate harness")
        self._harnesses[harness.name] = harness

    def run(self, name: str, task: AgentTask) -> HarnessResult:
        if task.autonomy_check or not task.assistance_allowed:
            raise HarnessUnavailable("Assistance forbidden by pedagogical policy")
        harness = self._harnesses.get(name)
        if harness is None or not task.required_capabilities <= harness.capabilities:
            raise HarnessUnavailable("Required harness or capability unavailable")
        return harness.run(task)
