import json
import pytest
from anwkalan_ai_agents.financial_budget import FinancialStore,FundsUnavailable,Tariff
from anwkalan_ai_agents.live_transport import ReviewedProfile,dispatch_live
from anwkalan_ai_agents.paid_dispatch import DispatchUncertain

TASK={"objective":"Comprendre","learner_message":"Aide","pedagogical_decision":"GIVE_HINT",
      "assistance_allowed":True,"max_tokens":50}

def profile(route="openai"):
    return ReviewedProfile(route,"reviewed-model","reviewed-version","test-review",100,50,
                           1000000,2000000,2000)

def prepare(tmp_path,p,tariff=None,cap=1000):
    s=FinancialStore(tmp_path/"queue.db",clock=lambda:1000.)
    s.configure_account(tenant="t",cap_microusd=cap)
    mid=s.submit(tenant="t",idempotency_key="k",harness=p.route,payload=TASK)
    s.authorize_mission(tenant="t",mission_id=mid,cap_microusd=1000,tariff=tariff or p.tariff(),
        max_input=100,max_output=50,max_calls=2)
    lease=s.claim(owner="w",harnesses=[p.route])
    key=tmp_path/"secret";key.write_text("synthetic-only");key.chmod(0o400)
    prefix="AGENTS_"+p.route.upper()
    env={"AGENTS_LIVE_ENABLED":"1",prefix+"_MODEL":p.model,prefix+"_KEY_FILE":str(key)}
    return s,lease,env

def chat(**changes):
    return {"id":"synthetic-id","model":"reviewed-version","usage":{"prompt_tokens":20,
        "completion_tokens":10,"total_tokens":30},"choices":[{"finish_reason":"stop",
        "message":{"content":"Un indice"}}],**changes}

def gemini():
    return {"responseId":"synthetic-id","modelVersion":"reviewed-version",
        "usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":10,
            "thoughtsTokenCount":2,"totalTokenCount":32},
        "candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"Un indice"}]}}]}

@pytest.mark.parametrize("route,host,path",[
    ("openai","api.openai.com","/v1/chat/completions"),
    ("deepseek","api.deepseek.com","/chat/completions"),
    ("google_adk","generativelanguage.googleapis.com","/v1beta/models/reviewed-model:generateContent")])
def test_contract_and_settlement(tmp_path,route,host,path):
    p=profile(route);s,l,env=prepare(tmp_path,p)
    seen=[]
    def send(h,pa,headers,payload,timeout):
        seen.append(1)
        assert (h,pa)==(host,path)
        assert s.summary(tenant="t")["reserved_microusd"]==200
        assert "tools" not in payload and "synthetic-only" not in json.dumps(payload)
        if route=="google_adk":
            assert headers=={"x-goog-api-key":"synthetic-only"}
            assert payload["generationConfig"]["maxOutputTokens"]==50
            return gemini()
        assert headers=={"Authorization":"Bearer synthetic-only"}
        if route=="openai":
            assert payload["max_completion_tokens"]==50 and payload["store"] is False
        else:
            assert payload["max_tokens"]==50 and payload["thinking"]=={"type":"disabled"}
        return chat()
    args=dict(profile=p,call_id="a",task=TASK,env=env,clock=lambda:1000.,sender=send)
    assert dispatch_live(s,l,**args).draft=="Un indice"
    assert s.summary(tenant="t")["settled_microusd"]==(44 if route=="google_adk" else 40)
    with pytest.raises(FundsUnavailable):dispatch_live(s,l,**args)
    assert len(seen)==1

@pytest.mark.parametrize("reason",["expired","price","funds","mode","task","model"])
def test_denials_before_network(tmp_path,reason):
    p=profile()
    s,l,env=prepare(tmp_path,p,tariff=Tariff("other",1,1) if reason=="price" else None,
                    cap=1 if reason=="funds" else 1000)
    if reason=="mode":env["AGENTS_LAB_MODE"]="1"
    if reason=="model":env["AGENTS_OPENAI_MODEL"]="other"
    args=dict(profile=p,call_id="a",task={**TASK,"learner_message":"changed"} if reason=="task" else TASK,
        env=env,clock=lambda:2000. if reason=="expired" else 1000.,
        sender=lambda *a:pytest.fail("Unexpected network"))
    with pytest.raises((FundsUnavailable,ValueError)):dispatch_live(s,l,**args)
    assert s.summary(tenant="t")["reserved_microusd"]==0

@pytest.mark.parametrize("body",[chat(usage={}),chat(model="unknown"),{"error":"private"}])
def test_uncertain_response_holds_funds(tmp_path,body):
    p=profile();s,l,env=prepare(tmp_path,p)
    with pytest.raises(DispatchUncertain):
        dispatch_live(s,l,profile=p,call_id="a",task=TASK,env=env,clock=lambda:1000.,
                      sender=lambda *a:body)
    assert s.summary(tenant="t")["reserved_microusd"]==200

def test_truncated_output_settled_not_delivered(tmp_path):
    p=profile();s,l,env=prepare(tmp_path,p)
    with pytest.raises(DispatchUncertain):
        dispatch_live(s,l,profile=p,call_id="a",task=TASK,env=env,clock=lambda:1000.,
            sender=lambda *a:chat(choices=[{"finish_reason":"length","message":{"content":"partial"}}]))
    assert s.summary(tenant="t")["settled_microusd"]==40

def test_mutated_lease_rejected_before_network(tmp_path):
    p=profile();s,l,env=prepare(tmp_path,p)
    l.payload["learner_message"]="Changed after claim"
    with pytest.raises(FundsUnavailable):
        dispatch_live(s,l,profile=p,call_id="a",task=l.payload,env=env,clock=lambda:1000.,
                      sender=lambda *a:pytest.fail("Unexpected network"))
    assert s.summary(tenant="t")["reserved_microusd"]==0

@pytest.mark.parametrize("status",[302,429,503])
def test_http_failure_never_redirects_or_retries(monkeypatch,status):
    from anwkalan_ai_agents.live_transport import post_json
    calls=[]
    class Response:
        def __init__(self):self.status=status
    class Connection:
        def __init__(self,*args,**kwargs):pass
        def request(self,*args,**kwargs):calls.append(args)
        def getresponse(self):return Response()
        def close(self):pass
    monkeypatch.setattr("anwkalan_ai_agents.live_transport.http.client.HTTPSConnection",Connection)
    with pytest.raises(RuntimeError):post_json("api.openai.com","/v1/chat/completions",{}, {},25)
    assert len(calls)==1
