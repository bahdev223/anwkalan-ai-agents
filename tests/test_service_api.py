import os
import time
import pytest
from fastapi.testclient import TestClient
from anwkalan_ai_agents.service_api import app,store
from anwkalan_ai_agents.service import open_store
from anwkalan_ai_agents.workers import WorkerManager
from pathlib import Path
import sys

TOKEN="test-only-"+"a"*40
HEADERS={"X-Service-Token":TOKEN}
TASK={"objective":"Dénombrer","learner_message":"Aide","pedagogical_decision":"GIVE_HINT","assistance_allowed":True}

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setenv("AGENTS_LAB_MODE","1")
    monkeypatch.setenv("AGENTS_STATE_DIR",str(tmp_path))
    monkeypatch.setenv("AGENTS_MISSION_TENANT","lab")
    monkeypatch.setenv("AGENTS_MISSION_TOKEN",TOKEN)
    store.cache_clear()
    yield TestClient(app)
    store.cache_clear()

def test_auth_and_scope(client):
    assert client.get("/health/ready").status_code==200
    assert client.get("/v1/internal/missions/missing").status_code==401
    assert client.get("/v1/internal/missions/missing",headers=HEADERS).status_code==404
    body={"idempotency_key":"key","harness":"lab_draft","task":TASK}
    r=client.post("/v1/internal/missions",json={**body,"tenant":"other"},headers=HEADERS)
    assert r.status_code==422
    assert "other" not in r.text
    r=client.post("/v1/internal/missions",json={**body,"task":{**TASK,"autonomy_check":True}},headers=HEADERS)
    assert r.status_code==403

def test_mission_idempotency_and_cancel(client):
    body={"idempotency_key":"key","harness":"lab_draft","task":TASK}
    def post(b):return client.post("/v1/internal/missions",json=b,headers=HEADERS)
    r=post(body)
    assert r.status_code==202
    mid=r.json()["mission_id"]
    assert post(body).json()["mission_id"]==mid
    assert post({**body,"task":{**TASK,"learner_message":"changed"}}).status_code==409
    assert client.post(f"/v1/internal/missions/{mid}/cancel",headers=HEADERS).json()["status"]=="cancelled"

@pytest.mark.skipif(os.name!="posix",reason="POSIX worker")
def test_api_workflow_workers_and_metrics(client,tmp_path):
    plan={"steps":[{"name":"draft","harness":"lab_draft","task":TASK},
                   {"name":"review","harness":"lab_review","task":TASK,"use_previous_draft":True}]}
    r=client.post("/v1/internal/workflows",headers=HEADERS,json={"idempotency_key":"flow","plan":plan})
    assert r.status_code==202,r.text
    wid=r.json()["workflow_id"]
    s=open_store()
    env={"AGENTS_CIRCUIT_DB":str(tmp_path/"circuit.db"),
         "PYTHONPATH":str(Path(__file__).resolve().parents[1]/"src")}
    for route,factory in [("lab_draft","build_draft"),("lab_review","build_review")]:
        w=WorkerManager(s,owner=route,commands={route:(sys.executable,"-m",
            "anwkalan_ai_agents.worker_child","anwkalan_ai_agents.lab_factory:"+factory)},child_env=env,
            timeout_seconds=5,lease_seconds=5)
        assert w.run_once().status=="succeeded"
        s.reconcile_pending()
    result=client.get(f"/v1/internal/workflows/{wid}",headers=HEADERS).json()
    assert result["status"]=="succeeded"
    assert all(x["result"]["verified"] is False for x in result["steps"])
    now=time.time()
    metrics=client.get("/v1/internal/metrics",params={"start":now-300,"end":now+300},headers=HEADERS).json()
    assert metrics["harnesses"]["lab_draft"]["statuses"]["succeeded"]==1
    assert metrics["harnesses"]["lab_review"]["unknown_usage_runs"]==1
    assert client.get("/v1/internal/circuits",headers=HEADERS).json()["lab_draft"]["state"]=="closed"
