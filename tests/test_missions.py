from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import pytest
from anwkalan_ai_agents.missions import MissionStore,MissionConflict,LeaseLost

@pytest.fixture
def queue(tmp_path):
    now=[1000.0]
    return MissionStore(tmp_path/"missions.db",clock=lambda:now[0]),now

def submit(q,key="k",tenant="t",**kwargs):
    return q.submit(tenant=tenant,idempotency_key=key,harness="openai",payload={"objective":"synthetic"},**kwargs)

def claim(q,owner="w"):
    return q.claim(owner=owner,harnesses=["openai"],lease_seconds=10)

def test_idempotency_and_tenant_scope(queue):
    q,_=queue
    mid=submit(q)
    assert submit(q)==mid
    assert submit(q,tenant="other")!=mid
    with pytest.raises(MissionConflict):
        q.submit(tenant="t",idempotency_key="k",harness="openai",payload={"objective":"changed"})
    with pytest.raises(KeyError):
        q.get(tenant="unknown",mission_id=mid)

def test_atomic_claim(queue):
    q,_=queue
    mid=submit(q)
    with ThreadPoolExecutor(max_workers=8) as pool:
        leases=list(pool.map(lambda n:claim(q,str(n)),range(8)))
    assert sum(x is not None for x in leases)==1
    lease=next(x for x in leases if x)
    assert lease.mission_id==mid
    with pytest.raises(LeaseLost):
        q.finish(replace(lease,fence="fake"),result={"draft":"x"})
    assert q.finish(lease,result={"draft":"x","verified":False})=="succeeded"
    assert q.get(tenant="t",mission_id=mid)["result"]["draft"]=="x"
    with pytest.raises(LeaseLost):
        q.finish(lease,result={"draft":"duplicate"})

def test_restart_recovers_queue_without_replaying_running(queue):
    q,now=queue
    a=submit(q,"a")
    lease=claim(q)
    assert lease.mission_id==a
    b=submit(q,"b")
    restarted=MissionStore(q.path,clock=lambda:now[0])
    now[0]+=11
    assert restarted.claim(owner="new",harnesses=["openai"]).mission_id==b
    assert restarted.get(tenant="t",mission_id=a)["status"]=="interrupted"
    with pytest.raises(LeaseLost):
        q.finish(lease,result={"draft":"stale"})
    assert claim(restarted) is None

def test_delay_deadline_and_worker_capability(queue):
    q,now=queue
    mid=submit(q,delay_seconds=5,ttl_seconds=9)
    assert claim(q) is None
    now[0]+=5
    assert q.claim(owner="x",harnesses=["google_adk"]) is None
    now[0]+=4
    assert claim(q) is None
    assert q.get(tenant="t",mission_id=mid)["status"]=="expired"

def test_heartbeat_and_deadline(queue):
    q,now=queue
    mid=submit(q,ttl_seconds=15)
    lease=claim(q)
    now[0]+=8
    assert q.heartbeat(lease,lease_seconds=20)
    now[0]+=6
    assert q.heartbeat(lease)
    now[0]+=1
    with pytest.raises(LeaseLost):
        q.finish(lease,result={"draft":"late"})
    assert q.reap()==1
    assert q.get(tenant="t",mission_id=mid)["status"]=="interrupted"

def test_cancel_queued(queue):
    q,_=queue
    mid=submit(q)
    assert q.cancel(tenant="t",mission_id=mid)=="cancelled"
    assert claim(q) is None

def test_cancel_running_discard_result(queue):
    q,_=queue
    mid=submit(q)
    lease=claim(q)
    assert q.cancel(tenant="t",mission_id=mid)=="cancel_requested"
    assert not q.heartbeat(lease)
    assert q.finish(lease,result={"draft":"discard"})=="cancelled"
    assert q.get(tenant="t",mission_id=mid)["result"] is None

def test_failed_outcome_sanitized(queue):
    q,_=queue
    mid=submit(q)
    lease=claim(q)
    with pytest.raises(ValueError):
        q.finish(lease,error_code="raw upstream secret")
    assert q.finish(lease,error_code="execution_failed")=="failed"
    assert q.get(tenant="t",mission_id=mid)["error_code"]=="execution_failed"
