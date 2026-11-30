import json
import pytest
pytest.importorskip("anwkalan_engine")
pytest.importorskip("agents")
from agents import Model, ModelResponse, Usage
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText
from anwkalan_ai_agents.engine_tools import ToolContext, build_engine_tools
from anwkalan_ai_agents.harnesses.base import AgentTask, HarnessUnavailable
from anwkalan_ai_agents.harnesses.budget import RunLimits
from anwkalan_ai_agents.harnesses.openai_runner import OpenAIHarness

class ScriptedModel(Model):
    def __init__(self, endless=False, excessive=False):
        self.calls=[]
        self.endless=endless
        self.excessive=excessive
        self.closed=False
    async def get_response(self, system_instructions, input, model_settings, tools,
                           output_schema, handoffs, tracing, **kwargs):
        self.calls.append((input,model_settings.max_tokens))
        assert tracing.is_disabled()
        assert model_settings.store is False
        assert not handoffs
        assert {t.name for t in tools}=={"pedagogy_decide"}
        n=len(self.calls)
        if n==1 or self.endless:
            output=[ResponseFunctionToolCall(type="function_call",name="pedagogy_decide",
                call_id=f"call_{n}",arguments="{}")]
        else:
            serialized=json.dumps(input,default=str,ensure_ascii=False)
            assert "GIVE_HINT" in serialized and "SECOND_FAILURE" in serialized
            output=[ResponseOutputMessage(id="msg_test",type="message",role="assistant",status="completed",
                content=[ResponseOutputText(type="output_text",text="Compte chaque objet une fois.",annotations=[])])]
        return ModelResponse(output=output,usage=Usage(requests=1,input_tokens=20,
            output_tokens=1000 if self.excessive else 10),response_id=None)
    def stream_response(self,*args,**kwargs):
        raise AssertionError("No streaming")
    async def close(self):
        self.closed=True

def task(**overrides):
    return AgentTask(**{"objective":"Dénombrer","learner_message":"Je bloque",
       "pedagogical_decision":"GIVE_HINT","assistance_allowed":True,
       "required_capabilities":{"native_tools"},"max_tokens":128,**overrides})

def harness(model, limits=RunLimits()):
    return OpenAIHarness(lambda:model,lambda _: build_engine_tools(ToolContext(True,False,
        frozenset({"pedagogy.decide"}),decision={"outcome":"failure","consecutive_failures":2})),
        model_label="scripted-offline",limits=limits)

def test_real_sdk_runner_round_trip():
    model=ScriptedModel()
    result=harness(model,RunLimits(max_output_tokens=135)).run(task())
    assert result.draft=="Compte chaque objet une fois."
    assert result.verified is False
    assert [cap for _,cap in model.calls]==[128,125]
    assert model.closed

def test_turn_limit_fails_closed():
    model=ScriptedModel(endless=True)
    with pytest.raises(HarnessUnavailable):
        harness(model,RunLimits(max_model_calls=2)).run(task())
    assert len(model.calls)==2 and model.closed

def test_usage_excess_no_next_turn():
    model=ScriptedModel(excessive=True)
    with pytest.raises(HarnessUnavailable):
        harness(model).run(task())
    assert len(model.calls)==1 and model.closed

def test_autonomy_blocked_before_model():
    model=ScriptedModel()
    with pytest.raises(HarnessUnavailable):
        harness(model).run(task(autonomy_check=True))
    assert not model.calls
