"""Run with the pinned public Engine source in PYTHONPATH or installed."""
import json
import os
from pathlib import Path
import pytest
from pydantic import ValidationError
from anwkalan_ai_agents.engine_tools import ToolContext, build_engine_tools
from anwkalan_ai_agents.tool_registry import ToolDenied

pytest.importorskip("anwkalan_engine")

def context(**overrides):
    return ToolContext(**{"assistance_allowed": True, "autonomy_check": False,
        "grants": frozenset({"math.verify","pedagogy.decide","mastery.calculate"}),
        "decision":{"outcome":"failure","consecutive_failures":2},
        "mastery":{"score":0.8,"difficulty":2,"hints":1,"hint_penalty":0.5,
                   "days_since_practice":14}, **overrides})

def test_real_decision_uses_frozen_server_snapshot():
    decision = {"outcome":"failure","consecutive_failures":2}
    tools = build_engine_tools(context(decision=decision))
    decision["consecutive_failures"] = 99
    with pytest.raises(ValidationError):
        tools.invoke("pedagogy.decide", {"outcome":"success"})
    result = tools.invoke("pedagogy.decide", {})
    assert result["decision"] == "GIVE_HINT"
    assert result["reason_code"] == "SECOND_FAILURE"
    assert result["reveal_answer"] is False

def test_real_math():
    tools = build_engine_tools(context())
    assert tools.invoke("math.verify", {"left":"2*(x+1)","right":"2*x+2"})["equivalent"]
    assert not tools.invoke("math.verify", {"left":"x+1","right":"x+2"})["equivalent"]
    assert not tools.invoke("math.verify", {"left":"__import__('os')","right":"__import__('os')"})["equivalent"]

def test_real_mastery_preview():
    result = build_engine_tools(context()).invoke("mastery.calculate", {})
    assert result["effective_attempt_score"] == "0.460"
    assert result["retention_factor"] == "0.700"
    assert result["official_mastery"] is False

@pytest.mark.parametrize("flags", [{"autonomy_check":True},{"assistance_allowed":False}])
def test_assistance_forbidden(flags):
    with pytest.raises(ToolDenied):
        build_engine_tools(context(**flags))

def test_grants_and_budget():
    tools = build_engine_tools(context(grants=frozenset({"math.verify"})), max_calls=2)
    assert [t["name"] for t in tools.describe()] == ["math.verify"]
    with pytest.raises(ToolDenied):
        tools.invoke("pedagogy.decide", {})
    with pytest.raises(ValidationError):
        tools.invoke("math.verify", {"left":"2","right":"2","extra":True})
    assert tools.remaining == 0
    with pytest.raises(ToolDenied):
        tools.invoke("math.verify", {"left":"2","right":"2"})

def test_missing_context_denied():
    with pytest.raises(ToolDenied):
        build_engine_tools(context(decision=None))

@pytest.mark.parametrize("version,filename", [("v0.1","lesson-reference.json"),("v0.2","number-4.kll.json")])
def test_actual_kll_compilation(version, filename):
    root = os.environ.get("ANW_ENGINE_FIXTURES")
    assert root, "Set ANW_ENGINE_FIXTURES to the pinned Engine specifications/kll directory"
    source = json.loads((Path(root)/version/"fixtures"/filename).read_text())
    tools = build_engine_tools(context(grants=frozenset({"kll.compile"}), kll_source=source, kll_version=version))
    result = tools.invoke("kll.compile", {})
    assert result["node_count"] > 0
    assert result["integrity"]["algorithm"] == "sha256"
    assert result["published"] is False
    assert result["physical_assets_verified"] is False
    with pytest.raises(ValidationError):
        tools.invoke("kll.compile", {"asset_root":"/etc"})
