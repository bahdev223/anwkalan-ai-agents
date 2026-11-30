"""TaskEnvelope — Contrat compact d'interaction pour N'kalan et SahelTech Edge.

Ce module compile la décision pédagogique du moteur et les fragments pertinents
du LearnerSnapshot v2 en un paquet compact (80 à 300 tokens).
Il évite de renvoyer l'historique brut ou toute la base de données au modèle.

Règle d'or :
- Le moteur pédagogique décide.
- N'kalan humanise, verbalise et encourage.
"""

from typing import Any, Dict, Optional


def build_task_envelope(
    task: str,
    snapshot: Dict[str, Any],
    plan_or_decision: Dict[str, Any],
    user_message: Optional[str] = None,
    knowledge_cards: Optional[list] = None,
    max_tokens: int = 150,
) -> Dict[str, Any]:
    """Compile une enveloppe de tâche fermée pour l'inférence du LLM local ou distant."""
    context = snapshot.get("context", {})
    goals = snapshot.get("goals", [])

    short_goal = next((g["title"] for g in goals if g.get("horizon") == "short_term"), None)
    long_goal = next((g["title"] for g in goals if g.get("horizon") == "long_term"), None)
    if not short_goal and goals:
        short_goal = goals[0].get("title")

    # Extraire la langue appropriée
    language = context.get("language", "fr")
    guidance_language = context.get("guidance_language", language)
    steps = [dict(step) for step in (plan_or_decision.get("steps") or []) if isinstance(step, dict)]
    selected_order = plan_or_decision.get("active_step_order")
    current_step = next((step for step in steps if step.get("order") == selected_order), steps[0] if steps else None)
    current_index = steps.index(current_step) if current_step else -1
    autonomous = bool(current_step and (
        current_step.get("is_autonomy_check") or current_step.get("assistance_allowed") is False
    ))
    allow_reveal = bool(plan_or_decision.get("devoiler_la_reponse", False)) and not autonomous

    envelope = {
        "task": task,
        "learner": {
            "audience": context.get("audience", "adolescent"),
            "level": context.get("level", "9e"),
            "system": context.get("education_system", "formal"),
            "language": language,
            "guidance_language": guidance_language,
        },
        "goal": {
            "short_term": short_goal,
            "long_term": long_goal,
        },
        "current_focus": {
            "target_id": current_step.get("target_id") if current_step else plan_or_decision.get("primary_target_id") or plan_or_decision.get("target"),
            "target_title": current_step.get("title") if current_step else plan_or_decision.get("primary_target_title") or plan_or_decision.get("action"),
        },
        "pedagogical_decision": {
            "strategy": plan_or_decision.get("strategy") or plan_or_decision.get("action"),
            "reason": plan_or_decision.get("reason"),
            "allow_reveal_answer": allow_reveal,
        },
        "session_plan": {
            "steps": steps,
            "duration_minutes": plan_or_decision.get("suggested_session_duration_minutes"),
            "remediation": plan_or_decision.get("remediation"),
            "learner_goal": plan_or_decision.get("learner_goal"),
            "class_objective": plan_or_decision.get("class_objective"),
            "current_step": current_step,
            "next_step": steps[current_index + 1] if 0 <= current_index < len(steps) - 1 else None,
        },
        "user_query": user_message or "",
        "knowledge_references": [
            card.get("title") or card.get("id")
            for card in (knowledge_cards or [])
            if isinstance(card, dict)
        ],
        "constraints": {
            "max_tokens": max_tokens,
            "tone": "encouraging_direct_pedagogical",
            "never_reveal_direct_answer": not allow_reveal,
            "assistance_allowed": not autonomous,
            "autonomy_check": autonomous,
        },
    }
    return envelope
