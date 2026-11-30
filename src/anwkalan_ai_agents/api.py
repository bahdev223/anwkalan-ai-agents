"""Independent internal FastAPI adapter. No database access or live tools."""
import hmac
import os
from dataclasses import asdict
from typing import Annotated
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from . import __version__
from .gateway import ProviderGateway
from .providers import Requete

app = FastAPI(title="ANW KALAN AI Agents", version=__version__)

class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instructions: str = Field(min_length=1, max_length=12000)
    message: str = Field(min_length=1, max_length=8000)
    temperature: float = Field(default=0.2, ge=0, le=1)
    max_tokens: int = Field(default=800, ge=1, le=2000)

def authorised(token: str | None):
    expected = os.environ.get("AGENTS_SERVICE_TOKEN", "")
    if not expected or not token or not hmac.compare_digest(expected.encode(), token.encode()):
        raise HTTPException(status_code=401, detail="Service authentication required")

@app.get("/health/live")
def live() -> dict:
    return {"status": "ok", "service": "ai-agents", "version": __version__}

@app.get("/health/ready")
def ready():
    try:
        if not os.environ.get("AGENTS_SERVICE_TOKEN", "") or not ProviderGateway.from_environment().available():
            raise ValueError
    except Exception:
        return JSONResponse(status_code=503, content={"status": "not_ready", "reason": "Service authentication or provider unavailable"})
    return {"status": "ready", "capabilities": ["internal_text_generation"], "extraction_complete": False}

@app.post("/v1/internal/generate")
def generate(request: GenerationRequest, x_service_token: Annotated[str | None, Header()] = None):
    authorised(x_service_token)
    try:
        gateway = ProviderGateway.from_environment()
        response = gateway.generate(Requete(**request.model_dump()))
        return asdict(response)
    except Exception:
        # Provider exceptions can contain credentials or private upstream text.
        raise HTTPException(status_code=503, detail="Generation unavailable") from None
