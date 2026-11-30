import pytest
from concurrent.futures import ThreadPoolExecutor
from anwkalan_ai_agents.observability import AgentTelemetry
from anwkalan_ai_agents.missions import MissionConflict

@pytest.fixture
def store(tmp_path):
    now=[1000.]
    return AgentTelemetry(tmp_path/"observability.db",clock=lambda:now[0]),now

def submit(s,key,tenant="t",harness="openai"):
    return s.submit(tenant=tenant,idempotency_key=key,harness=harness,
                    payload={"learner_message":"SYNTHETIC PRIVATE CONTENT"})

def finish(s,now,harness="openai",failed=False):
    l=s.claim(owner="worker",harnesses=[harness])
    now[0]+=2
    if failed:s.finish(l,error_code="provider_unavailable")
    else:s.finish(l,result={"draft":"PRIVATE DRAFT"})
    return l.mission_id

def receipt(s,mid,**kwargs):
    data={"tenant":"t","mission_id":mid,"harness":"openai",
        "source":"reported","model_calls":2,"input_tokens":100,
        "output_tokens":50,"duration_ms":2000,**kwargs}
    return s.record_run(**data)

def summary(s,tenant="t",**kwargs):
    return s.summary(tenant=tenant,start=900,end=2000,**kwargs)["harnesses"]

def test_real_mission_metrics_and_tenant_isolation(store):
    s,now=store
    mid=submit(s,"1")
    assert finish(s,now)==mid
    assert receipt(s,mid)
    mid2=submit(s,"2")
    assert finish(s,now,failed=True)==mid2
    submit(s,"3",harness="google_adk")
    submit(s,"4",tenant="other")
    a=summary(s)["openai"]
    assert a["statuses"]["succeeded"]==1
    assert a["statuses"]["failed"]==1
    assert a["errors"]=={"provider_unavailable":1}
    assert a["mean_execution_ms"]==2000
    assert a["reported_runs"]==1 and a["unknown_usage_runs"]==1
    assert a["reported_input_tokens"]==100
    assert summary(s,"other")["openai"]["statuses"]["queued"]==1
    assert "PRIVATE" not in str(summary(s))

def test_unknown_is_not_zero_and_synthetic_excluded(store):
    s,now=store
    mid=submit(s,"1")
    finish(s,now)
    receipt(s,mid,source="synthetic")
    a=summary(s)["openai"]
    assert a["synthetic_runs"]==1
    assert a["reported_input_tokens"] is None
    mid=submit(s,"2")
    finish(s,now)
    receipt(s,mid,source="unavailable",model_calls=None,input_tokens=None,output_tokens=None)
    assert summary(s)["openai"]["unknown_usage_runs"]==1

def test_idempotent_receipts_under_concurrency(store):
    s,now=store
    mid=submit(s,"1")
    finish(s,now)
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(lambda _:receipt(s,mid),range(8)))==1
    with pytest.raises(MissionConflict):receipt(s,mid,input_tokens=101)

def test_scope_and_terminal_checks(store):
    s,now=store
    mid=submit(s,"1")
    with pytest.raises(MissionConflict):receipt(s,mid)
    finish(s,now)
    with pytest.raises(KeyError):receipt(s,mid,tenant="other")
    with pytest.raises(MissionConflict):receipt(s,mid,harness="google_adk")

@pytest.mark.parametrize("kwargs",[{"input_tokens":-1},{"source":"unavailable"},{"source":"invented"},{"model_calls":True}])
def test_usage_validation(store,kwargs):
    s,now=store
    mid=submit(s,"1")
    finish(s,now)
    with pytest.raises(ValueError):receipt(s,mid,**kwargs)

def test_window_and_retention(store):
    s,now=store
    mid=submit(s,"1")
    finish(s,now)
    receipt(s,mid)
    assert summary(s,harness="google_adk")=={}
    with pytest.raises(ValueError):s.summary(tenant="t",start=0,end=10**9)
    assert s.purge_receipts(before=now[0]+1)==1
    assert summary(s)["openai"]["unknown_usage_runs"]==1
