"""Optional HTTP adapter; no live provider or production agent is connected."""
from fastapi import FastAPI
from . import __version__

app = FastAPI(title="ANW KALAN AI Agents", version=__version__)

@app.get("/health/live")
def live() -> dict:
    return {"status": "ok", "service": "ai-agents", "version": __version__}

@app.get("/health/ready", status_code=503)
def ready() -> dict:
    return {"status": "not_ready", "reason": "agent extraction and provider configuration pending"}
