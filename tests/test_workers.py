import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
import pytest
from anwkalan_ai_agents.missions import MissionStore
from anwkalan_ai_agents.workers import WorkerManager

pytestmark=pytest.mark.skipif(os.name!="posix",reason="POSIX process groups")

def setup(tmp_path, message="help", timeout=5, **overrides):
    store=MissionStore(tmp_path/"queue.db")
    task={"objective":"Dénombrer","learner_message":message,"pedagogical_decision":"GIVE_HINT",
          "assistance_allowed":True,**overrides}
    mid=store.submit(tenant="t",idempotency_key="k",harness="openai",payload=task)
    root=Path(__file__).resolve().parents[1]
    pythonpath=os.pathsep.join([str(root/"src"),str(root/"tests/fixtures")])
    worker=WorkerManager(store,owner="w",commands={"openai":(sys.executable,"-m",
        "anwkalan_ai_agents.worker_child","worker_lab_factory:build")},
        child_env={"PYTHONPATH":pythonpath},lease_seconds=3,timeout_seconds=timeout)
    return store,mid,worker

def test_real_child_success(tmp_path,monkeypatch):
    monkeypatch.setenv("UNRELATED_TEST_SECRET","synthetic")
    store,mid,worker=setup(tmp_path)
    assert worker.run_once().status=="succeeded"
    result=store.get(tenant="t",mission_id=mid)["result"]
    assert result["draft"]=="Compte chaque objet une fois."
    assert result["verified"] is False
    assert worker.run_once() is None

def test_timeout_never_replayed(tmp_path):
    store,mid,worker=setup(tmp_path,"sleep",timeout=0.5)
    before=time.monotonic()
    assert worker.run_once().status=="interrupted"
    assert time.monotonic()-before<5
    assert store.get(tenant="t",mission_id=mid)["error_code"]=="execution_timeout"
    assert worker.run_once() is None

def test_cancel_running(tmp_path):
    store,mid,worker=setup(tmp_path,"sleep")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(worker.run_once)
        limit=time.monotonic()+3
        while store.get(tenant="t",mission_id=mid)["status"]!="running" and time.monotonic()<limit:
            time.sleep(0.02)
        assert store.cancel(tenant="t",mission_id=mid)=="cancel_requested"
        assert future.result(timeout=5).status=="cancelled"
    assert store.get(tenant="t",mission_id=mid)["result"] is None

def test_stop_does_not_claim(tmp_path):
    store,mid,worker=setup(tmp_path)
    event=Event();event.set()
    assert worker.run_once(event) is None
    assert store.get(tenant="t",mission_id=mid)["status"]=="queued"

def test_autonomy_refused_before_child(tmp_path):
    store,mid,worker=setup(tmp_path,autonomy_check=True)
    assert worker.run_once().status=="failed"
    assert store.get(tenant="t",mission_id=mid)["error_code"]=="invalid_task"

def test_upstream_error_sanitized(tmp_path):
    store,mid,worker=setup(tmp_path,"fail")
    assert worker.run_once().status=="failed"
    assert store.get(tenant="t",mission_id=mid)["error_code"]=="provider_unavailable"
