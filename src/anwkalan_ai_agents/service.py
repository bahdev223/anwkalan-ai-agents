"""Single-host service composition for the explicit offline laboratory."""
import os
import signal
import sys
from pathlib import Path
from threading import Event
from .workflows import WorkflowStore
from .observability import AgentTelemetry
from .memory import MemoryStore
from .harnesses.circuit import CircuitBreaker
from .workers import WorkerManager

LAB_ROUTES = {"lab_draft":"build_draft","lab_review":"build_review"}

NATIVE_ROUTES={"openai":"build_openai","google_adk":"build_google","deepseek":"build_deepseek"}

def routes():
    native=os.environ.get("AGENTS_NATIVE_LAB")=="1"
    if os.environ.get("AGENTS_NATIVE_ONLY")=="1":
        return NATIVE_ROUTES.copy() if native else {}
    return LAB_ROUTES | (NATIVE_ROUTES if native else {})

class ServiceStore(WorkflowStore, AgentTelemetry):
    """Cooperative initialization creates workflow, mission and receipt tables."""

def configuration():
    if os.environ.get("AGENTS_LAB_MODE")!="1" or os.environ.get("AGENTS_LIVE_ENABLED")=="1":
        raise RuntimeError("Explicit offline lab mode required")
    state=Path(os.environ.get("AGENTS_STATE_DIR","/state")).resolve()
    if not state.is_dir():
        raise RuntimeError("State directory missing")
    tenant=os.environ.get("AGENTS_MISSION_TENANT","")
    if not tenant.strip() or len(tenant)>128:
        raise RuntimeError("Fixed trusted tenant required")
    return state,tenant

def open_store():
    state,_=configuration()
    return ServiceStore(state/"missions.db")

def run_loop(role, stop):
    state,_=configuration()
    store=open_store()
    if role=="coordinator":
        memory=MemoryStore(state/"memory.db")
        while not stop.is_set():
            store.reconcile_pending()
            memory.purge_expired()
            stop.wait(0.5)
        return
    if role not in routes():
        raise ValueError("Unknown service role")
    breaker=CircuitBreaker(state/"circuit.db")
    native=role in NATIVE_ROUTES
    factory_module="native_lab" if native else "lab_factory"
    command=(sys.executable,"-m","anwkalan_ai_agents.worker_child",
             "anwkalan_ai_agents."+factory_module+":"+routes()[role])
    child_env={}
    if native:
        engine=os.environ.get("AGENTS_LAB_ENGINE_PATH","")
        if engine:
            if not Path(engine).is_absolute() or not Path(engine).is_dir():
                raise RuntimeError("Invalid explicit Engine checkout")
            child_env["PYTHONPATH"]=engine
    worker=WorkerManager(store,owner=role+":"+str(os.getpid()),
        commands={role:command}, child_env={**child_env,"AGENTS_CIRCUIT_DB":breaker.path,
            "AGENTS_NATIVE_LAB":"1" if native else "0","AGENTS_LAB_STATE":str(state),
            "AGENTS_LAB_TENANT":configuration()[1],"OTEL_SDK_DISABLED":"true","OPENAI_AGENTS_DISABLE_TRACING":"1"},
        timeout_seconds=45 if native else 15,lease_seconds=15)
    while not stop.is_set():
        outcome=worker.run_once(stop)
        if outcome is None:
            stop.wait(0.25)

def main():
    if len(sys.argv)!=2:
        raise SystemExit("Supply a service role")
    stop=Event()
    def shutdown(*_):
        stop.set()
    signal.signal(signal.SIGTERM,shutdown)
    signal.signal(signal.SIGINT,shutdown)
    run_loop(sys.argv[1],stop)

if __name__=="__main__":
    main()
