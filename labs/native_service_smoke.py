"""API -> persistent workflow -> native SDK processes -> Engine -> receipts.
Run in a disposable network-disabled container with the pinned public Engine.
"""
import os
import tempfile
import sys
import time
from fastapi.testclient import TestClient
from anwkalan_ai_agents.service_api import app, store as api_store
from anwkalan_ai_agents.service import open_store, NATIVE_ROUTES
from anwkalan_ai_agents.workers import WorkerManager
from anwkalan_ai_agents.harnesses.circuit import CircuitBreaker
from anwkalan_ai_agents.memory import MemoryStore, MemoryScope
from anwkalan_ai_agents.native_lab import METHOD

def main():
    with tempfile.TemporaryDirectory() as root:
        os.environ.update(AGENTS_LAB_MODE="1",AGENTS_NATIVE_LAB="1",
            AGENTS_STATE_DIR=root,AGENTS_MISSION_TENANT="synthetic",
            AGENTS_MISSION_TOKEN="lab-only-"+"a"*40)
        api_store.cache_clear()
        c=TestClient(app)
        headers={"X-Service-Token":os.environ["AGENTS_MISSION_TOKEN"]}
        task={"objective":"Vérification mathématique synthétique","learner_message":"Aide",
            "pedagogical_decision":"GIVE_HINT","assistance_allowed":True,
            "required_capabilities":["native_tools"],"max_tokens":128}
        plan={"steps":[{"name":route,"harness":route,"task":task,"use_previous_draft":i>0}
                       for i,route in enumerate(NATIVE_ROUTES)]}
        body={"idempotency_key":"native-flow","plan":plan}
        r=c.post("/v1/internal/workflows",headers=headers,json=body)
        assert r.status_code==202,r.text
        wid=r.json()["workflow_id"]
        assert c.post("/v1/internal/workflows",headers=headers,json=body).json()["workflow_id"]==wid
        store=open_store()
        env={"AGENTS_CIRCUIT_DB":CircuitBreaker(root+"/circuit.db").path,
            "AGENTS_NATIVE_LAB":"1","AGENTS_LAB_STATE":root,"AGENTS_LAB_TENANT":"synthetic",
            "PYTHONPATH":os.environ.get("PYTHONPATH",""),
            "OTEL_SDK_DISABLED":"true","OPENAI_AGENTS_DISABLE_TRACING":"1"}
        for route,factory in NATIVE_ROUTES.items():
            w=WorkerManager(store,owner=route,commands={route:(sys.executable,"-m",
                "anwkalan_ai_agents.worker_child","anwkalan_ai_agents.native_lab:"+factory)},
                child_env=env,timeout_seconds=45,lease_seconds=15)
            result=w.run_once()
            print(route,result,flush=True)
            assert result.status=="succeeded",c.get("/v1/internal/workflows/"+wid,headers=headers).json()
            store.reconcile_pending()
        result=c.get("/v1/internal/workflows/"+wid,headers=headers).json()
        assert result["status"]=="succeeded"
        assert len(result["steps"])==3
        assert all(step["result"]["verified"] is False for step in result["steps"])
        now=time.time()
        metrics=c.get("/v1/internal/metrics",params={"start":now-300,"end":now+300},headers=headers).json()["harnesses"]
        expected={"openai":(2,40,20),"google_adk":(2,40,24),"deepseek":(2,40,20)}
        for route,group in metrics.items():
            counts=tuple(group["synthetic_"+field] for field in ("model_calls","input_tokens","output_tokens"))
            print(route,counts,flush=True)
            assert counts==expected[route]
            assert group["synthetic_runs"]==1 and group["reported_input_tokens"] is None
        assert set(metrics)==set(expected)
        memory=MemoryStore(root+"/memory.db")
        records=memory.recall(MemoryScope("synthetic",read_kinds=frozenset({"procedural"})),kind="procedural")
        assert len(records)==1 and records[0]["content"]==METHOD
        assert all(state["state"]=="closed" for state in c.get("/v1/internal/circuits",headers=headers).json().values()
                   if state)
        print("NATIVE_SERVICE_PASS",flush=True)

if __name__=="__main__":
    main()
