"""Initial provider boundary; no network access or credentials in the domain."""
from typing import Protocol

class TextProvider(Protocol):
    async def generate(self, prompt: str, *, timeout_seconds: float) -> str:
        """Return generated text or raise a typed provider failure."""
        ...

class ProviderUnavailable(RuntimeError):
    """The configured provider cannot complete a request."""
