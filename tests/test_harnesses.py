from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
import pytest
from pydantic import ValidationError
from anwkalan_ai_agents.harnesses.base import AgentTask, HarnessUnavailable
from anwkalan_ai_agents.harnesses.router import HarnessRouter
from anwkalan_ai_agents.harnesses.deepseek import DeepSeekLabHarness
from anwkalan_ai_agents.tool_registry import pedagogy_tools, ToolDenied

def task(**changes):
    return AgentTask(**{"objective":"Dénombrer", "learner_message":"Je ne sais pas", "pedagogical_decision":"GIVE_HINT", "assistance_allowed":True, **changes})

def test_deepseek_adapter_contract_and_isolation():
    calls = []
    @contextmanager
    def factory(**kwargs):
        assert kwargs["profile"] == "sdk-minimal"
        assert kwargs["provider"] == "deepseek-official"
        assert Path(kwargs["dsh_home"]).is_dir()
        assert "disabled: true" in Path(kwargs["patches"][0]).read_text()
        def run(prompt, session_id):
            assert "GIVE_HINT" in prompt
            calls.append((kwargs["dsh_home"], session_id))
            return SimpleNamespace(final_response="Compte chaque objet une fois.", finish_reason="completed")
        yield SimpleNamespace(run=run)
    router = HarnessRouter()
    router.register(DeepSeekLabHarness(factory))
    result = router.run("deepseek", task())
    assert not result.verified
    assert result.draft
    router.run("deepseek", task())
    assert calls[0] != calls[1]
    assert all(not Path(home).exists() for home, _ in calls)

@pytest.mark.parametrize("changes", [{"assistance_allowed":False}, {"autonomy_check":True}, {"required_capabilities":{"native_tools"}}])
def test_policy_or_capability_blocks_before_runtime(changes):
    def forbidden(**kwargs):
        pytest.fail("runtime must not start")
    router = HarnessRouter()
    router.register(DeepSeekLabHarness(forbidden))
    with pytest.raises(HarnessUnavailable):
        router.run("deepseek",task(**changes))

def test_no_silent_fallback():
    router = HarnessRouter()
    with pytest.raises(HarnessUnavailable):
        router.run("unconfigured",task())

def test_incomplete_or_error_is_not_success():
    @contextmanager
    def factory(**kwargs):
        yield SimpleNamespace(run=lambda *a, **k: SimpleNamespace(final_response="partial", finish_reason="max-tokens"))
    with pytest.raises(HarnessUnavailable):
        DeepSeekLabHarness(factory).run(task())

def test_tool_grant_and_schema():
    observed = []
    def decide(payload):
        observed.append(payload)
        return {"decision":"GIVE_HINT"}
    tools = pedagogy_tools(decide)
    with pytest.raises(ToolDenied):
        tools.invoke("pedagogy.decide", {"outcome":"failure"}, granted_tools=frozenset())
    with pytest.raises(ValidationError):
        tools.invoke("pedagogy.decide", {"outcome":"failure","mastery":1}, granted_tools=frozenset({"pedagogy.decide"}))
    assert observed == []
    result = tools.invoke("pedagogy.decide", {"outcome":"failure"}, granted_tools=frozenset({"pedagogy.decide"}))
    assert result["decision"] == "GIVE_HINT"
    assert len(observed) == 1
