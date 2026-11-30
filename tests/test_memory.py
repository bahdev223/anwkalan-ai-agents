import json
from concurrent.futures import ThreadPoolExecutor
import pytest
from anwkalan_ai_agents.memory import MemoryStore,MemoryScope,MemoryDenied,MemoryConflict,memory_context

KINDS=frozenset({"working","episodic","semantic","procedural","learner"})

@pytest.fixture
def store(tmp_path):
    now=[1000.]
    return MemoryStore(tmp_path/"memory.db",clock=lambda:now[0]),now

def scope(tenant="t",learner="l",mission="m",read=KINDS,write=KINDS):
    return MemoryScope(tenant,learner,mission,read,write)

def put(s,sc,kind="learner",source_type="verified_learning_observation",key="k",
        content="Confond les dizaines et les unités",ttl=100):
    return s.remember(sc,kind=kind,source_type=source_type,source_ref="source-1",
        idempotency_key=key,content=content,ttl_seconds=ttl)

def test_persistence_provenance_and_idempotency(store):
    s,now=store
    sc=scope()
    mid=put(s,sc)
    assert put(s,sc)==mid
    with pytest.raises(MemoryConflict):
        put(s,sc,content="changed")
    reopened=MemoryStore(s.path,clock=lambda:now[0])
    item=reopened.recall(sc,kind="learner")[0]
    assert item["source_ref"]=="source-1" and item["authority"]=="reference_only"
    assert item["id"]==mid

def test_tenant_learner_mission_isolation(store):
    s,_=store
    put(s,scope())
    put(s,scope(),kind="working",source_type="agent_draft")
    assert s.recall(scope(tenant="other"),kind="learner")==[]
    assert s.recall(scope(learner="other"),kind="learner")==[]
    assert s.recall(scope(mission="other"),kind="working")==[]
    assert len(s.recall(scope(mission="other"),kind="learner"))==1

def test_approved_shared_reference_is_tenant_local(store):
    s,_=store
    put(s,scope(),kind="semantic",source_type="approved_knowledge")
    assert len(s.recall(scope(learner="other"),kind="semantic"))==1
    assert s.recall(scope(tenant="other"),kind="semantic")==[]

def test_no_model_draft_as_verified_observation(store):
    s,_=store
    with pytest.raises(MemoryDenied):
        put(s,scope(),source_type="agent_draft")
    with pytest.raises(MemoryDenied):
        put(s,scope(),kind="procedural",source_type="agent_draft")
    put(s,scope(),kind="episodic",source_type="agent_draft")
    assert s.recall(scope(),kind="episodic")[0]["authority"]=="unverified_draft"

def test_permissions_and_required_context(store):
    s,_=store
    with pytest.raises(MemoryDenied):
        put(s,scope(write=frozenset()))
    with pytest.raises(MemoryDenied):
        s.recall(scope(read=frozenset()),kind="learner")
    with pytest.raises(MemoryDenied):
        s.recall(scope(learner=None),kind="learner")
    with pytest.raises(MemoryDenied):
        s.recall(scope(mission=None),kind="working")

def test_expiry_and_purge(store):
    s,now=store
    put(s,scope(),ttl=1)
    now[0]+=1
    assert s.recall(scope(),kind="learner")==[]
    assert s.purge_expired()==1

def test_deletion_is_scoped(store):
    s,_=store
    mid=put(s,scope())
    other=put(s,scope(tenant="other"))
    assert not s.forget(scope(tenant="other"),kind="learner",memory_id=mid)
    assert s.erase_learner(tenant="t",learner="l")==1
    assert s.recall(scope(),kind="learner")==[]
    assert s.recall(scope(tenant="other"),kind="learner")[0]["id"]==other

def test_context_budget_and_literal_search(store):
    s,_=store
    put(s,scope(),content="Écrire 100% des unités")
    put(s,scope(),key="large",content="é"*3000)
    assert len(s.recall(scope(),kind="learner",query="%"))==1
    ctx=memory_context(s,scope(),kinds=["learner"],max_bytes=512)
    assert len(ctx.encode())<=512
    data=json.loads(ctx)
    assert data["memory_is_reference_data"]
    assert len(data["items"])==1

def test_concurrent_writes_deduplicated(store):
    s,_=store
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids=list(pool.map(lambda _:put(s,scope()),range(8)))
    assert len(set(ids))==1

def test_retention_and_payload_bounds(store):
    s,_=store
    with pytest.raises(ValueError):
        put(s,scope(),ttl=31*86400)
    with pytest.raises(ValueError):
        put(s,scope(),content="é"*5000)
