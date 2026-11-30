import pytest
from anwkalan_ai_agents.harnesses.budget import RunBudget, RunLimits, BudgetExceeded

def test_cumulative_output_cap_and_calls():
    b = RunBudget(RunLimits(max_model_calls=2,max_output_tokens=20,max_observed_tokens=100))
    assert b.reserve(16)==16
    b.record(10,12,1)
    assert b.reserve(16)==8
    b.record(11,8,1)
    with pytest.raises(BudgetExceeded): b.reserve(1)

@pytest.mark.parametrize("usage",[(0,0,1),(1,1,2),(True,1,1),(10,11,1)])
def test_usage_failure_closes_budget(usage):
    b = RunBudget(RunLimits(max_output_tokens=10))
    b.reserve(10)
    with pytest.raises(BudgetExceeded): b.record(*usage)
    with pytest.raises(BudgetExceeded): b.reserve(1)

def test_pending_call_not_retried():
    b=RunBudget(RunLimits())
    b.reserve(100)
    with pytest.raises(BudgetExceeded): b.reserve(100)

def test_observed_input_budget():
    b=RunBudget(RunLimits(max_observed_tokens=20))
    b.reserve(10)
    with pytest.raises(BudgetExceeded): b.record(19,2,1)
