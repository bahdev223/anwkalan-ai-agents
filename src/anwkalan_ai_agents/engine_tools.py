"""Task-scoped, provider-neutral tools for the existing Engine.

The caller supplies trusted, minimized snapshots and grants. This module
does not authenticate a caller, query students, persist scores or publish KLL.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import json
from threading import Lock
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from .tool_registry import ToolRegistry, ToolSpec, ToolDenied

ENGINE_REVISION = "851dfbac55d5ec18a9578b9185b036b156f10893"

class EmptyInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

class MathInput(EmptyInput):
    left: str = Field(min_length=1, max_length=256)
    right: str = Field(min_length=1, max_length=256)

class TrustedDecision(EmptyInput):
    outcome: Literal["success", "failure"]
    consecutive_failures: int = Field(default=0, ge=0, le=100)
    phase: str = Field(default="independent_practice", max_length=128)
    progression_status: str = Field(default="LEARNING", max_length=128)

class TrustedMastery(EmptyInput):
    score: float = Field(ge=0, le=1, allow_inf_nan=False)
    difficulty: Literal[1, 2, 3]
    hints: int = Field(default=0, ge=0, le=100)
    hint_penalty: float = Field(default=1, ge=0, le=1, allow_inf_nan=False)
    activity_attempt: int | None = Field(default=None, ge=1, le=1000)
    days_since_practice: int = Field(default=0, ge=0, le=3650)
    half_life_days: int = Field(default=14, ge=1, le=365)

@dataclass(frozen=True)
class ToolContext:
    assistance_allowed: bool
    autonomy_check: bool
    grants: frozenset[str]
    decision: Mapping | None = None
    mastery: Mapping | None = None
    kll_source: Mapping | None = None
    kll_version: Literal["v0.1", "v0.2"] = "v0.2"

class ScopedEngineTools:
    """One instance per trusted task; never reuse across learners."""
    def __init__(self, registry: ToolRegistry, specs: tuple[ToolSpec, ...],
                 grants: frozenset[str], max_calls: int):
        if type(max_calls) is not int or not 1 <= max_calls <= 16:
            raise ValueError("Invalid tool-call budget")
        self._registry = registry
        self._specs = specs
        self._grants = grants
        self._remaining = max_calls
        self._lock = Lock()

    def describe(self) -> list[dict]:
        return [{"name": s.name, "inputSchema": s.schema.model_json_schema()}
                for s in self._specs if s.name in self._grants]

    @property
    def remaining(self) -> int:
        with self._lock:
            return self._remaining

    def invoke(self, name: str, arguments: dict) -> dict:
        # Invalid and denied requests also consume a call slot.
        with self._lock:
            if not self._remaining:
                raise ToolDenied("Task tool budget exhausted")
            self._remaining -= 1
        return self._registry.invoke(name, arguments, granted_tools=self._grants)

def build_engine_tools(context: ToolContext, *, max_calls: int = 6) -> ScopedEngineTools:
    if context.autonomy_check or not context.assistance_allowed:
        raise ToolDenied("Assistance forbidden by trusted task policy")
    # Optional local dependency: no direct import when importing this module.
    from anwkalan_engine.pedagogy import decide_next_action, equivalent_math
    from anwkalan_engine.pedagogy.maitrise import score_effectif, facteur_de_retention
    from anwkalan_engine.kll.integrity import verify_ir_integrity
    from anwkalan_engine.kll import compile_lesson as compile_v1
    from anwkalan_engine.kll.v2 import compile_lesson as compile_v2

    # Snapshots are copied and validated before any model invocation.
    decision = TrustedDecision.model_validate(dict(context.decision)) if context.decision is not None else None
    mastery = TrustedMastery.model_validate(dict(context.mastery)) if context.mastery is not None else None
    source = None
    if context.kll_source is not None:
        encoded = json.dumps(dict(context.kll_source), allow_nan=False)
        if len(encoded.encode("utf-8")) > 65536:
            raise ValueError("KLL snapshot too large")
        source = json.loads(encoded)
    if context.kll_version not in ("v0.1", "v0.2"):
        raise ValueError("Unknown KLL version")

    def decide(_):
        return decide_next_action(decision.model_dump())

    def math_verify(data):
        return {"equivalent": equivalent_math(data["left"], data["right"], allow_text_fallback=False),
                "scope": "supported_math_subset_v1", "official_grade": False}

    def mastery_preview(_):
        effective = score_effectif(mastery.score, difficulte=mastery.difficulty,
            indices=mastery.hints, numero_tentative=mastery.activity_attempt,
            penalite_indice=mastery.hint_penalty)
        retention = facteur_de_retention(mastery.days_since_practice, mastery.half_life_days)
        return {"effective_attempt_score": str(effective), "retention_factor": str(retention),
                "official_mastery": False, "heuristic": True}

    def kll_compile(_):
        # No model-provided paths, network, files or source changes.
        compiler = compile_v1 if context.kll_version == "v0.1" else compile_v2
        ir = compiler(source)
        if not verify_ir_integrity(ir):
            raise ValueError("Compiled IR failed integrity check")
        return {"language_version": ir["language_version"], "entry": ir["entry"],
                "node_count": len(ir["nodes"]), "required_capabilities": ir["required_capabilities"],
                "integrity": ir["integrity"], "published": False,
                "physical_assets_verified": False}

    specs = [ToolSpec("math.verify", MathInput, math_verify)]
    if decision is not None:
        specs.append(ToolSpec("pedagogy.decide", EmptyInput, decide))
    if mastery is not None:
        specs.append(ToolSpec("mastery.calculate", EmptyInput, mastery_preview))
    if source is not None:
        specs.append(ToolSpec("kll.compile", EmptyInput, kll_compile))
    specs = tuple(specs)
    grants = frozenset(context.grants)
    if not grants <= {s.name for s in specs}:
        raise ToolDenied("Grant has no available trusted tool context")
    return ScopedEngineTools(ToolRegistry(specs), specs, grants, max_calls)
