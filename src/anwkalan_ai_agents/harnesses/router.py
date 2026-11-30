"""Explicit routing, without retrying uncertain/billable native runs."""
from .base import AgentHarness, AgentTask, HarnessResult, HarnessUnavailable
from .circuit import CircuitBreaker

class HarnessRouter:
    def __init__(self, *, breaker: CircuitBreaker | None = None):
        self._harnesses: dict[str, AgentHarness] = {}
        self._breaker = breaker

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
        if self._breaker is None:
            return harness.run(task)
        permit=self._breaker.acquire(name)
        try:
            result=harness.run(task)
            if not isinstance(result,HarnessResult) or result.finish_reason!="completed":
                raise HarnessUnavailable("Incomplete runtime result")
        except HarnessUnavailable:
            # Existing adapters normalize many distinct failures to this
            # exception. Treat it as runtime degradation, not proof of outage.
            self._breaker.complete(permit,outcome="failure")
            raise
        except BaseException:
            self._breaker.complete(permit,outcome="neutral")
            raise
        self._breaker.complete(permit,outcome="success")
        return result
