from concurrent.futures import ThreadPoolExecutor
import pytest
from anwkalan_ai_agents.financial_budget import FinancialStore,FundsUnavailable,Tariff
from anwkalan_ai_agents.missions import MissionConflict,LeaseLost

TARIFF=Tariff("synthetic-price-v1",1000000,2000000)

@pytest.fixture
def ledger(tmp_path):
    now=[1000.]
    s=FinancialStore(tmp_path/"queue.db",clock=lambda:now[0])
    s.configure_account(tenant="t",cap_microusd=300)
    return s,now

def mission(s,key,cap=200):
    mid=s.submit(tenant="t",idempotency_key=key,harness="openai",payload={})
    s.authorize_mission(tenant="t",mission_id=mid,cap_microusd=cap,tariff=TARIFF,
                        max_input=100,max_output=100,max_calls=3)
    return s.claim(owner=key,harnesses=["openai"],lease_seconds=10)

def reserve(s,l,key="one"):
    return s.reserve(l,call_id=key,input_limit=100,output_limit=50)

def test_unapproved_mission_cannot_spend(ledger):
    s,_=ledger
    s.submit(tenant="t",idempotency_key="x",harness="openai",payload={})
    l=s.claim(owner="w",harnesses=["openai"])
    with pytest.raises(FundsUnavailable):reserve(s,l)

def test_reserve_settle_and_no_replay(ledger):
    s,_=ledger
    l=mission(s,"a")
    r=reserve(s,l)
    assert r.reserved_microusd==200
    assert s.summary(tenant="t")["reserved_microusd"]==200
    assert s.settle(r,input_tokens=20,output_tokens=10,evidence_ref="usage-1")==40
    assert s.settle(r,input_tokens=20,output_tokens=10,evidence_ref="usage-1")==40
    with pytest.raises(FundsUnavailable):reserve(s,l)
    with pytest.raises(FundsUnavailable):reserve(s,l,"two")
    assert s.summary(tenant="t")["settled_microusd"]==40

def test_account_concurrency(ledger):
    s,_=ledger
    leases=[mission(s,"a"),mission(s,"b")]
    def attempt(l):
        try:return reserve(s,l)
        except FundsUnavailable:return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(attempt,leases))
    assert sum(x is not None for x in results)==1
    assert s.summary(tenant="t")["remaining_microusd"]==100

def test_uncertain_hold_survives_restart_and_expiry(ledger):
    s,now=ledger
    l=mission(s,"a")
    r=reserve(s,l)
    now[0]+=11
    s.reap()
    restarted=FinancialStore(s.path,clock=lambda:now[0])
    assert restarted.summary(tenant="t")["reserved_microusd"]==200
    with pytest.raises(LeaseLost):reserve(restarted,l,"two")
    l2=mission(restarted,"b")
    with pytest.raises(FundsUnavailable):reserve(restarted,l2)
    assert restarted.settle(r,input_tokens=20,output_tokens=10,evidence_ref="late-receipt")==40
    assert reserve(restarted,l2).reserved_microusd==200

def test_overrun_debits_and_freezes(ledger):
    s,_=ledger
    l=mission(s,"a")
    r=reserve(s,l)
    assert s.settle(r,input_tokens=101,output_tokens=100,evidence_ref="overrun")==301
    assert s.summary(tenant="t")["settled_microusd"]==301
    assert s.summary(tenant="t")["cap_microusd"]==0
    with pytest.raises(FundsUnavailable):
        s.reserve(l,call_id="two",input_limit=1,output_limit=1)

def test_no_zero_release_and_cancel(ledger):
    s,_=ledger
    l=mission(s,"a");r=reserve(s,l)
    with pytest.raises(ValueError):s.settle(r,input_tokens=0,output_tokens=0,evidence_ref="unknown")
    s.cancel(tenant="t",mission_id=l.mission_id)
    with pytest.raises(FundsUnavailable):reserve(s,l,"two")
    assert s.summary(tenant="t")["reserved_microusd"]==200

def test_tariff_rounds_up():
    assert Tariff("fraction",1,1).estimate(1,1)==1
