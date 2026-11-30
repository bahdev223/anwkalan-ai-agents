import json
import pytest
pytest.importorskip("anwkalan_engine")
pytest.importorskip("google.adk")
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import Field
from anwkalan_ai_agents.harnesses.google_adk import GoogleADKHarness, account_usage
from anwkalan_ai_agents.harnesses.base import AgentTask,HarnessUnavailable
from anwkalan_ai_agents.harnesses.budget import RunBudget,RunLimits,BudgetExceeded
from anwkalan_ai_agents.engine_tools import ToolContext,build_engine_tools

class ScriptedLlm(BaseLlm):
    model: str = "scripted-offline"
    caps: list[int] = Field(default_factory=list)
    endless: bool = False
    parallel: bool = False
    excessive: bool = False
    async def generate_content_async(self,llm_request,stream=False):
        assert not stream
        self.caps.append(llm_request.config.max_output_tokens)
        assert set(llm_request.tools_dict)=={"pedagogy_decide"}
        n=len(self.caps)
        if n==1 or self.endless:
            parts=[types.Part(function_call=types.FunctionCall(name="pedagogy_decide",args={},id=f"call_{n}"))]
            if self.parallel:
                parts.append(types.Part(function_call=types.FunctionCall(name="pedagogy_decide",args={},id="call_extra")))
        else:
            serialized=json.dumps([x.model_dump(mode="json") for x in llm_request.contents],ensure_ascii=False)
            assert "GIVE_HINT" in serialized and "SECOND_FAILURE" in serialized
            parts=[types.Part(text="Compte chaque objet une fois.")]
        output=1000 if self.excessive else 10
        yield LlmResponse(content=types.Content(role="model",parts=parts),
            finish_reason=types.FinishReason.STOP,partial=False,
            usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=20,
                candidates_token_count=output,thoughts_token_count=2,total_token_count=22+output))

def task(**overrides):
    return AgentTask(**{"objective":"Dénombrer","learner_message":"Je bloque",
        "pedagogical_decision":"GIVE_HINT","assistance_allowed":True,
        "required_capabilities":{"native_tools"},"max_tokens":128,**overrides})

def harness(model,limits=RunLimits()):
    return GoogleADKHarness(lambda:model,lambda _:build_engine_tools(ToolContext(True,False,
        frozenset({"pedagogy.decide"}),decision={"outcome":"failure","consecutive_failures":2})),
        model_label="scripted-offline",limits=limits)

def test_native_runner():
    model=ScriptedLlm()
    result=harness(model,RunLimits(max_output_tokens=135)).run(task())
    assert result.draft=="Compte chaque objet une fois."
    assert not result.verified
    assert model.caps==[128,123]

@pytest.mark.parametrize("kwargs",[{"parallel":True},{"excessive":True}])
def test_invalid_turn_rejected(kwargs):
    model=ScriptedLlm(**kwargs)
    with pytest.raises(HarnessUnavailable):
        harness(model).run(task())
    assert len(model.caps)==1

def test_turn_limit():
    model=ScriptedLlm(endless=True)
    with pytest.raises(HarnessUnavailable):
        harness(model,RunLimits(max_model_calls=2)).run(task())
    assert len(model.caps)==2

def test_autonomy_blocked():
    model=ScriptedLlm()
    with pytest.raises(HarnessUnavailable):
        harness(model).run(task(autonomy_check=True))
    assert not model.caps

def test_usage_missing():
    budget=RunBudget(RunLimits())
    budget.reserve(128)
    with pytest.raises(BudgetExceeded):
        account_usage(budget,None)
