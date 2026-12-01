import pytest
from anwkalan_ai_agents.observability import AgentTelemetry
from anwkalan_ai_agents.missions import LeaseLost

USAGE={"source":"synthetic","model_calls":2,"input_tokens":40,"output_tokens":20}

@pytest.fixture
def store(tmp_path):
    clock=[1000.]
    return AgentTelemetry(tmp_path/"queue.db",clock=lambda:clock[0]),clock

def claim(s):
    mid=s.submit(tenant="t",idempotency_key="k",harness="openai",payload={})
    lease=s.claim(owner="w",harnesses=["openai"],lease_seconds=10)
    assert lease.mission_id==mid
    return lease

def test_atomic_result_and_usage(store):
    s,clock=store
    lease=claim(s)
    clock[0]+=2
    assert s.finish_with_usage(lease,result={"draft":"x","verified":False},usage=USAGE)=="succeeded"
    group=s.summary(tenant="t",start=900,end=2000)["harnesses"]["openai"]
    assert group["synthetic_model_calls"]==2
    assert group["synthetic_input_tokens"]==40
    assert group["reported_input_tokens"] is None
    with pytest.raises(LeaseLost):
        s.finish_with_usage(lease,result={"draft":"late"},usage=USAGE)

def test_cancel_discards_draft_but_accounts_usage(store):
    s,clock=store
    lease=claim(s)
    s.cancel(tenant="t",mission_id=lease.mission_id)
    assert s.finish_with_usage(lease,result={"draft":"x"},usage=USAGE)=="cancelled"
    assert s.get(tenant="t",mission_id=lease.mission_id)["result"] is None
    assert s.summary(tenant="t",start=900,end=2000)["harnesses"]["openai"]["synthetic_runs"]==1

def test_expired_lease_never_creates_receipt(store):
    s,clock=store
    lease=claim(s)
    clock[0]+=11
    with pytest.raises(LeaseLost):
        s.finish_with_usage(lease,result={"draft":"x"},usage=USAGE)
    s.reap()
    assert s.summary(tenant="t",start=900,end=2000)["harnesses"]["openai"]["unknown_usage_runs"]==1

def test_cannot_claim_real_provider_usage(store):
    s,_=store
    lease=claim(s)
    with pytest.raises(ValueError):
        s.finish_with_usage(lease,result={"draft":"x"},usage={**USAGE,"source":"reported"})
    assert s.get(tenant="t",mission_id=lease.mission_id)["status"]=="running"
