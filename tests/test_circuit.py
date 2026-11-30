from concurrent.futures import ThreadPoolExecutor
import pytest
from anwkalan_ai_agents.harnesses.circuit import CircuitBreaker,CircuitPolicy,CircuitOpen
from anwkalan_ai_agents.harnesses.base import AgentTask,HarnessUnavailable,HarnessResult
from anwkalan_ai_agents.harnesses.router import HarnessRouter

@pytest.fixture
def circuit(tmp_path):
    now=[1000.]
    return CircuitBreaker(tmp_path/"circuit.db",policy=CircuitPolicy(3,10,30),clock=lambda:now[0]),now

def failure(b,route="openai"):
    assert b.complete(b.acquire(route),outcome="failure")

def open_circuit(b):
    for _ in range(3):failure(b)

def test_threshold_and_isolation(circuit):
    b,_=circuit
    open_circuit(b)
    assert b.snapshot("openai")["state"]=="open"
    with pytest.raises(CircuitOpen):b.acquire("openai")
    assert b.complete(b.acquire("google_adk"),outcome="success")

def test_success_resets_failure_streak(circuit):
    b,_=circuit
    failure(b);failure(b)
    b.complete(b.acquire("openai"),outcome="success")
    assert b.snapshot("openai")["failures"]==0
    failure(b)
    assert b.snapshot("openai")["state"]=="closed"

def test_persisted_single_probe(circuit):
    b,now=circuit
    open_circuit(b)
    reopened=CircuitBreaker(b.path,policy=b.policy,clock=lambda:now[0])
    now[0]+=10
    def probe(_):
        try:return reopened.acquire("openai")
        except CircuitOpen:return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        permits=list(pool.map(probe,range(8)))
    valid=[p for p in permits if p]
    assert len(valid)==1
    assert reopened.snapshot("openai")["state"]=="half_open"
    assert reopened.complete(valid[0],outcome="success")
    assert b.snapshot("openai")["state"]=="closed"

@pytest.mark.parametrize("outcome",["failure","neutral"])
def test_failed_probe_reopens(circuit,outcome):
    b,now=circuit
    open_circuit(b);now[0]+=10
    p=b.acquire("openai")
    assert b.complete(p,outcome=outcome)
    assert b.snapshot("openai")["state"]=="open"
    with pytest.raises(CircuitOpen):b.acquire("openai")

def test_expired_probe_reopens_and_rejects_late_result(circuit):
    b,now=circuit
    open_circuit(b);now[0]+=10
    p=b.acquire("openai");now[0]+=30
    with pytest.raises(CircuitOpen):b.acquire("openai")
    assert b.snapshot("openai")["state"]=="open"
    assert not b.complete(p,outcome="success")
    now[0]+=10
    assert b.complete(b.acquire("openai"),outcome="success")

def test_duplicate_and_stale_completion(circuit):
    b,_=circuit
    old=b.acquire("openai")
    p=b.acquire("openai")
    assert b.complete(p,outcome="failure")
    assert not b.complete(p,outcome="failure")
    assert b.snapshot("openai")["failures"]==1
    failure(b);failure(b)
    assert not b.complete(old,outcome="success")
    assert b.snapshot("openai")["state"]=="open"

class Synthetic:
    capabilities=frozenset({"draft_text"})
    def __init__(self,name,fail=False):
        self.name=name;self.calls=0;self.fail=fail
    def run(self,task):
        self.calls+=1
        if self.fail:raise HarnessUnavailable("synthetic failure")
        return HarnessResult(self.name,"synthetic","Un indice","completed")

def task(**kwargs):
    return AgentTask(**{"objective":"Dénombrer","learner_message":"Aide",
        "pedagogical_decision":"GIVE_HINT","assistance_allowed":True,**kwargs})

def test_router_no_retry_no_fallback(circuit):
    b,_=circuit
    router=HarnessRouter(breaker=b)
    a=Synthetic("openai",True);other=Synthetic("google_adk")
    router.register(a);router.register(other)
    for _ in range(3):
        with pytest.raises(HarnessUnavailable):router.run("openai",task())
    with pytest.raises(CircuitOpen):router.run("openai",task())
    assert a.calls==3 and other.calls==0
    assert router.run("google_adk",task()).draft=="Un indice"

def test_policy_denial_does_not_affect_circuit(circuit):
    b,_=circuit
    r=HarnessRouter(breaker=b);a=Synthetic("openai",True);r.register(a)
    for _ in range(4):
        with pytest.raises(HarnessUnavailable):r.run("openai",task(autonomy_check=True))
    assert a.calls==0 and b.snapshot("openai")["failures"]==0
