from concurrent.futures import ThreadPoolExecutor
import pytest
from anwkalan_ai_agents.workflows import WorkflowStore
from anwkalan_ai_agents.missions import MissionConflict

@pytest.fixture
def store(tmp_path):
    clock=[1000.]
    return WorkflowStore(tmp_path/"workflows.db",clock=lambda:clock[0]),clock

def plan():
    task={"objective":"Dénombrer","learner_message":"Aide","pedagogical_decision":"GIVE_HINT","assistance_allowed":True}
    return {"steps":[{"name":"draft","harness":"openai","task":task},
        {"name":"review","harness":"google_adk","task":task,"use_previous_draft":True}]}

def submit(s,**kwargs):
    return s.submit_workflow(tenant="t",idempotency_key="k",plan=plan(),**kwargs)

def claim(s,harness="openai"):
    return s.claim(owner="w",harnesses=[harness],lease_seconds=10)

def test_restart_and_atomic_checkpoint(store):
    s,clock=store
    wid=submit(s)
    assert submit(s)==wid
    first=claim(s)
    s.finish(first,result={"draft":"Un indice","verified":False})
    restarted=WorkflowStore(s.path,clock=lambda:clock[0])
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(lambda _:restarted.reconcile(tenant="t",workflow_id=wid),range(8)))==["running"]*8
    steps=restarted.get_workflow(tenant="t",workflow_id=wid)["steps"]
    assert len(steps)==2 and steps[0]["status"]=="succeeded"
    assert steps[0]["mission_id"]==first.mission_id
    assert claim(restarted) is None
    second=claim(restarted,"google_adk")
    assert "Un indice" in second.payload["learner_message"]
    assert second.payload["pedagogical_decision"]=="GIVE_HINT"
    restarted.finish(second,result={"draft":"Reviewed","verified":False})
    assert restarted.reconcile_pending()=={wid:"succeeded"}
    assert restarted.reconcile_pending()=={}
    assert restarted.get_workflow(tenant="t",workflow_id=wid)["total_steps"]==2

def test_uncertain_step_never_replayed(store):
    s,clock=store
    wid=submit(s)
    claim(s)
    clock[0]+=11
    assert s.reconcile(tenant="t",workflow_id=wid)=="interrupted"
    assert len(s.get_workflow(tenant="t",workflow_id=wid)["steps"])==1
    assert claim(s) is None and claim(s,"google_adk") is None

def test_cancel_running_and_preserve_completed_checkpoint(store):
    s,_=store
    wid=submit(s)
    s.finish(claim(s),result={"draft":"ok"})
    s.reconcile(tenant="t",workflow_id=wid)
    lease=claim(s,"google_adk")
    assert s.cancel_workflow(tenant="t",workflow_id=wid)=="running"
    assert not s.heartbeat(lease)
    assert s.finish(lease,result={"draft":"late"})=="cancelled"
    assert s.reconcile(tenant="t",workflow_id=wid)=="cancelled"
    steps=s.get_workflow(tenant="t",workflow_id=wid)["steps"]
    assert steps[0]["result"]["draft"]=="ok" and steps[1]["result"] is None

def test_cancel_queued(store):
    s,_=store
    wid=submit(s)
    assert s.cancel_workflow(tenant="t",workflow_id=wid)=="cancelled"
    assert claim(s) is None

def test_deadline_between_steps(store):
    s,clock=store
    wid=submit(s,ttl_seconds=20)
    s.finish(claim(s),result={"draft":"ok"})
    clock[0]+=20
    assert s.reconcile(tenant="t",workflow_id=wid)=="expired"
    assert claim(s,"google_adk") is None

def test_invalid_previous_draft_fails_closed(store):
    s,_=store
    wid=submit(s)
    s.finish(claim(s),result={"draft":"x"*16000})
    assert s.reconcile(tenant="t",workflow_id=wid)=="failed"
    assert len(s.get_workflow(tenant="t",workflow_id=wid)["steps"])==1

def test_tenant_and_idempotency(store):
    s,_=store
    wid=submit(s)
    with pytest.raises(KeyError):s.get_workflow(tenant="other",workflow_id=wid)
    with pytest.raises(KeyError):s.cancel_workflow(tenant="other",workflow_id=wid)
    with pytest.raises(MissionConflict):submit(s,ttl_seconds=100)
    assert s.submit_workflow(tenant="other",idempotency_key="k",plan=plan())!=wid

def test_no_assistance_in_autonomous_step(store):
    s,_=store
    p=plan()
    p["steps"][0]["task"]["autonomy_check"]=True
    with pytest.raises(ValueError):s.submit_workflow(tenant="t",idempotency_key="k",plan=p)

def test_failed_step_stops_workflow(store):
    s,_=store
    wid=submit(s)
    s.finish(claim(s),error_code="provider_unavailable")
    assert s.reconcile(tenant="t",workflow_id=wid)=="failed"
    assert claim(s,"google_adk") is None

def test_capability_order_idempotency(store):
    s,_=store
    p=plan()
    p["steps"][0]["task"]["required_capabilities"]=["native_tools","draft_text"]
    wid=s.submit_workflow(tenant="t",idempotency_key="caps",plan=p)
    p["steps"][0]["task"]["required_capabilities"].reverse()
    assert s.submit_workflow(tenant="t",idempotency_key="caps",plan=p)==wid
    with s._db() as db:
        import json
        data=json.loads(db.execute("SELECT plan FROM workflows WHERE id=?",(wid,)).fetchone()["plan"])
        assert data["steps"][0]["task"]["required_capabilities"]==["draft_text","native_tools"]

def test_worker_end_to_end(tmp_path):
    import os,sys
    from pathlib import Path
    from anwkalan_ai_agents.workers import WorkerManager
    if os.name!="posix":pytest.skip("POSIX worker required")
    s=WorkflowStore(tmp_path/"worker-workflow.db")
    p=plan()
    p["steps"][1]["harness"]="openai"
    wid=s.submit_workflow(tenant="t",idempotency_key="worker",plan=p)
    root=Path(__file__).resolve().parents[1]
    worker=WorkerManager(s,owner="worker",commands={"openai":(sys.executable,"-m",
        "anwkalan_ai_agents.worker_child","worker_lab_factory:build")},
        child_env={"PYTHONPATH":os.pathsep.join([str(root/"src"),str(root/"tests/fixtures")])},
        lease_seconds=3,timeout_seconds=5)
    assert worker.run_once().status=="succeeded"
    assert s.reconcile_pending()=={wid:"running"}
    assert worker.run_once().status=="succeeded"
    assert s.reconcile_pending()=={wid:"succeeded"}
    assert worker.run_once() is None
    result=s.get_workflow(tenant="t",workflow_id=wid)
    assert all(step["result"]["verified"] is False for step in result["steps"])
