from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from anwkalan_ai_agents.api import app
from anwkalan_ai_agents.config import ProviderConfig, ModelConfig, load_provider
from anwkalan_ai_agents.gateway import ProviderGateway
from anwkalan_ai_agents.providers import (
    OpenAICompatibleProvider, Requete, ProviderIndisponible, token_usage,
)

def test_deepseek_modes(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "synthetic")
    config = ProviderConfig("DeepSeek", "openai_compatible", "https://api.deepseek.com", "TEST_KEY")
    request = Requete("Aide", "Explique")
    flash = OpenAICompatibleProvider(config, ModelConfig("deepseek-v4-flash"))
    pro = OpenAICompatibleProvider(config, ModelConfig("deepseek-v4-pro", frozenset({"text", "reasoning"})))
    assert flash._charge_utile(request)["thinking"] == {"type": "disabled"}
    assert pro._charge_utile(request)["thinking"] == {"type": "enabled"}

@pytest.mark.parametrize("usage,expected", [({"i":3,"o":4},(3,4,True)), ({"i":True,"o":4},(0,0,False)), ({},(0,0,False))])
def test_usage(usage, expected):
    assert token_usage(usage,"i","o") == expected

def test_missing_provider(monkeypatch):
    monkeypatch.delenv("AGENTS_PROVIDER_TYPE", raising=False)
    with pytest.raises(ProviderIndisponible):
        ProviderGateway.from_environment()

def test_untrusted_scheme(monkeypatch):
    monkeypatch.setenv("AGENTS_PROVIDER_TYPE","openai_compatible")
    monkeypatch.setenv("AGENTS_PROVIDER_BASE_URL","file:///etc/passwd")
    with pytest.raises(ValueError):
        load_provider()

def test_internal_stub(monkeypatch):
    monkeypatch.setenv("AGENTS_PROVIDER_TYPE","stub")
    monkeypatch.setenv("AGENTS_SERVICE_TOKEN","synthetic-test-token")
    client = TestClient(app)
    data = {"instructions":"Guide", "message":"Explique"}
    assert client.post("/v1/internal/generate",json=data).status_code == 401
    headers = {"X-Service-Token":"synthetic-test-token"}
    result = client.post("/v1/internal/generate",json=data,headers=headers)
    assert result.status_code == 200
    assert result.json()["llm_used"] is False
    assert client.get("/health/ready").status_code == 200
    assert client.post("/v1/internal/generate",json={**data,"base_url":"https://example.test"},headers=headers).status_code == 422

def test_unavailable_is_sanitised(monkeypatch):
    monkeypatch.setenv("AGENTS_SERVICE_TOKEN","synthetic-test-token")
    monkeypatch.delenv("AGENTS_PROVIDER_TYPE", raising=False)
    with patch("anwkalan_ai_agents.api.ProviderGateway.from_environment", side_effect=RuntimeError("private upstream text")):
        result = TestClient(app).post("/v1/internal/generate",json={"instructions":"Guide","message":"Explique"},headers={"X-Service-Token":"synthetic-test-token"})
    assert result.status_code == 503
    assert "private upstream" not in result.text
