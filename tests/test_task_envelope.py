from anwkalan_ai_agents.task_envelope import build_task_envelope

def test_guided_step_preserves_pedagogical_decision():
    snapshot = {"context": {"language": "fr"}, "goals": [{"title": "Compter", "horizon": "short_term"}]}
    plan = {"strategy": "GIVE_HINT", "steps": [{"order": 1, "title": "Compter"}], "active_step_order": 1}
    result = build_task_envelope("tutor", snapshot, plan)
    assert result["pedagogical_decision"]["strategy"] == "GIVE_HINT"
    assert result["constraints"]["never_reveal_direct_answer"] is True
    assert result["goal"]["short_term"] == "Compter"

def test_autonomy_overrides_answer_permission():
    plan = {"devoiler_la_reponse": True, "steps": [{"order": 1, "is_autonomy_check": True}]}
    result = build_task_envelope("tutor", {}, plan)
    assert result["constraints"]["autonomy_check"] is True
    assert result["constraints"]["assistance_allowed"] is False
    assert result["pedagogical_decision"]["allow_reveal_answer"] is False

def test_next_step_and_knowledge_references():
    plan = {"steps": [{"order": 1}, {"order": 2}], "active_step_order": 1}
    result = build_task_envelope("tutor", {}, plan, knowledge_cards=[{"id": 7, "title": "Synthetic reference"}])
    assert result["session_plan"]["next_step"]["order"] == 2
    assert result["knowledge_references"] == ["Synthetic reference"]
