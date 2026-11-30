from fastapi.testclient import TestClient
from anwkalan_ai_agents.api import app

def test_live():
    assert TestClient(app).get("/health/live").json()["service"] == "ai-agents"

def test_not_ready_without_service_auth(monkeypatch):
    monkeypatch.delenv("AGENTS_SERVICE_TOKEN", raising=False)
    assert TestClient(app).get("/health/ready").status_code == 503
