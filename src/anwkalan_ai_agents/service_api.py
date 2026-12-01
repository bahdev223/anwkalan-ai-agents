"""Internal offline-lab API. Fixed trusted tenant, no public user endpoint."""
import hmac
import os
from functools import lru_cache
from typing import Annotated, Literal
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from .harnesses.base import AgentTask
from .harnesses.circuit import CircuitBreaker
from .missions import MissionConflict
from .service import configuration, open_store, LAB_ROUTES, routes, NATIVE_ROUTES
from .workflows import WorkflowPlan

app=FastAPI(title="ANW KALAN Agent Operations — offline laboratory",docs_url=None,redoc_url=None,openapi_url=None)

class MissionRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    idempotency_key:str=Field(min_length=1,max_length=128)
    harness:str=Field(min_length=1,max_length=128)
    task:AgentTask
    delay_seconds:int=Field(default=0,ge=0,le=86399,strict=True)
    ttl_seconds:int=Field(default=3600,ge=1,le=86400,strict=True)

class WorkflowRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    idempotency_key:str=Field(min_length=1,max_length=128)
    plan:WorkflowPlan
    ttl_seconds:int=Field(default=3600,ge=1,le=86400,strict=True)

def auth(x_service_token:Annotated[str|None,Header()]=None):
    expected=os.environ.get("AGENTS_MISSION_TOKEN","")
    if len(expected)<32 or not x_service_token or not hmac.compare_digest(expected.encode(),x_service_token.encode()):
        raise HTTPException(401,"Service authentication required")
    try:
        return configuration()[1]
    except Exception:
        raise HTTPException(503,"Service unavailable") from None

@lru_cache(maxsize=1)
def store():
    return open_store()

def safe_task(task,harness):
    if harness not in routes():
        raise HTTPException(422,"Unknown laboratory route")
    if task.autonomy_check or not task.assistance_allowed:
        raise HTTPException(403,"Assistance forbidden")
    if not task.required_capabilities<=frozenset({"draft_text","native_tools"} if harness in NATIVE_ROUTES else {"draft_text"}):
        raise HTTPException(422,"Unsupported laboratory capability")
    data=task.model_dump(mode="json")
    data["required_capabilities"]=sorted(data["required_capabilities"])
    return data

def call(fn,**kwargs):
    try:
        return fn(**kwargs)
    except KeyError:
        raise HTTPException(404,"Resource not found") from None
    except MissionConflict:
        raise HTTPException(409,"Conflicting request") from None
    except ValueError:
        raise HTTPException(422,"Invalid request") from None
    except Exception:
        raise HTTPException(503,"Storage unavailable") from None

@app.exception_handler(422)
async def invalid_request(_request,_exc):
    return JSONResponse(status_code=422,content={"detail":"Invalid request"})

from fastapi.exceptions import RequestValidationError
@app.exception_handler(RequestValidationError)
async def validation_error(_request,_exc):
    return JSONResponse(status_code=422,content={"detail":"Invalid request"})

@app.get("/health/live")
def live():
    return {"status":"ok","mode":"offline_lab"}

@app.get("/health/ready")
def ready():
    try:
        configuration()
        if len(os.environ.get("AGENTS_MISSION_TOKEN",""))<32:
            raise ValueError
        with store()._db() as db:
            db.execute("SELECT 1 FROM missions LIMIT 1")
    except Exception:
        return JSONResponse(status_code=503,content={"status":"not_ready"})
    return {"status":"ready","scope":"api_storage","mode":"offline_lab"}

@app.post("/v1/internal/missions",status_code=202)
def create_mission(request:MissionRequest,tenant=Depends(auth)):
    payload=safe_task(request.task,request.harness)
    mid=call(store().submit,tenant=tenant,idempotency_key=request.idempotency_key,
             harness=request.harness,payload=payload,delay_seconds=request.delay_seconds,
             ttl_seconds=request.ttl_seconds)
    return {"mission_id":mid}

@app.get("/v1/internal/missions/{mission_id}")
def get_mission(mission_id:str,tenant=Depends(auth)):
    return call(store().get,tenant=tenant,mission_id=mission_id)

@app.post("/v1/internal/missions/{mission_id}/cancel")
def cancel_mission(mission_id:str,tenant=Depends(auth)):
    return {"status":call(store().cancel,tenant=tenant,mission_id=mission_id)}

@app.post("/v1/internal/workflows",status_code=202)
def create_workflow(request:WorkflowRequest,tenant=Depends(auth)):
    for step in request.plan.steps:
        if step.harness not in routes():
            raise HTTPException(422,"Unknown laboratory route")
        safe_task(step.task,step.harness)
    wid=call(store().submit_workflow,tenant=tenant,idempotency_key=request.idempotency_key,
             plan=request.plan,ttl_seconds=request.ttl_seconds)
    return {"workflow_id":wid}

@app.get("/v1/internal/workflows/{workflow_id}")
def get_workflow(workflow_id:str,tenant=Depends(auth)):
    return call(store().get_workflow,tenant=tenant,workflow_id=workflow_id)

@app.post("/v1/internal/workflows/{workflow_id}/cancel")
def cancel_workflow(workflow_id:str,tenant=Depends(auth)):
    return {"status":call(store().cancel_workflow,tenant=tenant,workflow_id=workflow_id)}

@app.get("/v1/internal/metrics")
def metrics(start:float,end:float,tenant=Depends(auth)):
    return call(store().summary,tenant=tenant,start=start,end=end)

@app.get("/v1/internal/circuits")
def circuits(tenant=Depends(auth)):
    try:
        state,_=configuration()
        breaker=CircuitBreaker(state/"circuit.db")
        return {route:breaker.snapshot(route) for route in routes()}
    except Exception:
        raise HTTPException(503,"Circuit state unavailable") from None
