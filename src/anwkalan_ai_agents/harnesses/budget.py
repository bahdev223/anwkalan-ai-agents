"""Per-run model-call and observed token limits, independent of the SDK.

The transport still needs its own deadline, retry policy and monetary limits.
Input usage is known after a response: this is not a prepaid cost guarantee.
"""
from dataclasses import dataclass

class BudgetExceeded(RuntimeError):
    pass

@dataclass(frozen=True)
class RunLimits:
    max_model_calls: int = 4
    max_output_tokens: int = 2048
    max_observed_tokens: int = 16000
    timeout_seconds: int = 45

    def __post_init__(self):
        for value, low, high in (
            (self.max_model_calls, 1, 12),
            (self.max_output_tokens, 1, 24000),
            (self.max_observed_tokens, 1, 200000),
            (self.timeout_seconds, 1, 120),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError("Invalid run limit")

class RunBudget:
    """Fresh counter for each sequential run. Never retry a reserved call."""
    def __init__(self, limits: RunLimits):
        self.limits = limits
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._pending = None
        self._failed = False

    def reserve(self, requested: int) -> int:
        if self._failed or self._pending is not None:
            raise BudgetExceeded("Prior call not accounted for")
        if type(requested) is not int or requested < 1:
            raise BudgetExceeded("Invalid output request")
        remaining = min(self.limits.max_output_tokens - self.output_tokens,
                        self.limits.max_observed_tokens - self.input_tokens - self.output_tokens)
        if self.calls >= self.limits.max_model_calls or remaining <= 0:
            raise BudgetExceeded("Run budget exhausted")
        self.calls += 1
        self._pending = min(requested, remaining)
        return self._pending

    def record(self, input_tokens: int, output_tokens: int, requests: int):
        cap = self._pending
        if cap is None:
            raise BudgetExceeded("Unreserved response")
        self._pending = None
        self._failed = True
        if (type(requests) is not int or requests != 1 or
            any(type(v) is not int or v < 0 for v in (input_tokens, output_tokens)) or
            input_tokens + output_tokens == 0):
            raise BudgetExceeded("Unverifiable model usage")
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        if (output_tokens > cap or self.output_tokens > self.limits.max_output_tokens or
            self.input_tokens + self.output_tokens > self.limits.max_observed_tokens):
            raise BudgetExceeded("Observed usage exceeded budget")
        self._failed = False
