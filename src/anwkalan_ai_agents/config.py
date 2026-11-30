"""Trusted operator configuration, never supplied by HTTP request bodies."""
import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

@dataclass(frozen=True)
class ProviderConfig:
    name: str
    provider_type: str
    base_url: str = ""
    api_key_env: str = ""

    @property
    def cle(self) -> str:
        return os.environ.get(self.api_key_env, "").strip() if self.api_key_env else ""

@dataclass(frozen=True)
class ModelConfig:
    identifier: str
    capabilities: frozenset[str] = frozenset({"text"})

    def sait(self, capability: str) -> bool:
        return capability in self.capabilities

def load_provider():
    kind = os.getenv("AGENTS_PROVIDER_TYPE", "").strip()
    if not kind:
        return None
    if kind not in {"openai", "openai_compatible", "gemini", "anthropic", "stub"}:
        raise ValueError("Unsupported provider type")
    base = os.getenv("AGENTS_PROVIDER_BASE_URL", "").strip()
    if base:
        url = urlsplit(base)
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Provider URL must be an operator-configured HTTPS base URL")
    if kind == "openai_compatible" and not base:
        raise ValueError("Compatible provider requires an explicit base URL")
    key_env = os.getenv("AGENTS_PROVIDER_KEY_ENV", "").strip()
    if key_env and not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key_env):
        raise ValueError("Invalid credential variable name")
    model = os.getenv("AGENTS_MODEL", "").strip()
    if kind != "stub" and (not model or not key_env):
        raise ValueError("Model and credential variable name required")
    capabilities = frozenset(v.strip() for v in os.getenv("AGENTS_MODEL_CAPABILITIES", "text").split(",") if v.strip())
    return ProviderConfig(kind, kind, base, key_env), ModelConfig(model or "stub-pedagogique", capabilities)
