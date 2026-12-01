import pytest
from anwkalan_ai_agents.financial_budget import FinancialStore,Tariff,FundsUnavailable
from anwkalan_ai_agents.paid_dispatch import dispatch_once,CallReceipt,DispatchUncertain

class FakeTransport:
    route="openai"
    calls=0
    def __init__(self,fail=False,overrun=False):
        self.fail=fail
        self.overrun=overrun
    def invoke(self,*,input_limit,output_limit):
        self.calls+=1
        assert input_limit==100 and output_limit==50
        if self.fail:
            raise RuntimeError("PRIVATE SECRET")
        return CallReceipt("Brouillon",101 if self.overrun else 20,10,"fake-receipt")

@pytest.fixture
def setup(tmp_path):
    s=FinancialStore(tmp_path/"ledger.db")
    s.configure_account(tenant="t",cap_microusd=300)
    mid=s.submit(tenant="t",idempotency_key="k",harness="openai",payload={})
    s.authorize_mission(tenant="t",mission_id=mid,cap_microusd=200,
        tariff=Tariff("synthetic-v1",1000000,2000000),max_input=100,max_output=50,max_calls=2)
    l=s.claim(owner="w",harnesses=["openai"])
    return s,l

def call(s,l,t,key="one"):
    return dispatch_once(s,l,call_id=key,input_limit=100,output_limit=50,transport=t)

def test_reservation_precedes_dispatch_and_duplicate_blocked(setup):
    s,l=setup
    t=FakeTransport()
    assert call(s,l,t).draft=="Brouillon"
    assert s.summary(tenant="t")["settled_microusd"]==40
    with pytest.raises(FundsUnavailable):call(s,l,t)
    with pytest.raises(FundsUnavailable):call(s,l,t,"two")
    assert t.calls==1

def test_insufficient_funds_do_not_contact_transport(setup):
    s,l=setup
    s.configure_account(tenant="t",cap_microusd=1)
    t=FakeTransport()
    with pytest.raises(FundsUnavailable):call(s,l,t)
    assert t.calls==0

def test_uncertain_transport_keeps_hold_no_retry(setup):
    s,l=setup
    t=FakeTransport(fail=True)
    with pytest.raises(DispatchUncertain,match="uncertain") as exc:
        call(s,l,t)
    assert "PRIVATE" not in str(exc.value)
    assert s.summary(tenant="t")["reserved_microusd"]==200
    with pytest.raises(FundsUnavailable):call(s,l,t,"two")
    assert t.calls==1

def test_overrun_settled_but_draft_rejected(setup):
    s,l=setup
    t=FakeTransport(overrun=True)
    with pytest.raises(FundsUnavailable):call(s,l,t)
    assert s.summary(tenant="t")["settled_microusd"]==121
    assert s.summary(tenant="t")["cap_microusd"]==0

def test_wrong_route_does_not_reserve(setup):
    s,l=setup
    t=FakeTransport();t.route="deepseek"
    with pytest.raises(FundsUnavailable):call(s,l,t)
    assert t.calls==0 and s.summary(tenant="t")["reserved_microusd"]==0
