"""Durable sequential workflows over the single-host MissionStore.

Only trusted callers define steps. Each step has a distinct mission and
committed result. Reconciliation is atomic with mission creation. Uncertain
external execution is never automatically retried.
"""
import hashlib
import json
from uuid import uuid4
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from .harnesses.base import AgentTask
from .missions import MissionStore, MissionConflict, _encode, _identifier

class WorkflowStep(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1,max_length=64,pattern=r"^[a-zA-Z0-9_-]+$")
    harness: str = Field(min_length=1,max_length=128)
    task: AgentTask
    use_previous_draft: bool = False

class WorkflowPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal[1] = 1
    steps: tuple[WorkflowStep,...] = Field(min_length=1,max_length=12)

    def checked(self):
        if len({s.name for s in self.steps}) != len(self.steps):
            raise ValueError("Duplicate workflow step")
        if self.steps[0].use_previous_draft:
            raise ValueError("First step has no previous draft")
        for step in self.steps:
            if step.task.autonomy_check or not step.task.assistance_allowed:
                raise ValueError("Assistance forbidden")
        return self

FINAL = frozenset({"succeeded","failed","cancelled","interrupted","expired"})

class WorkflowStore(MissionStore):
    def __init__(self,path,**kwargs):
        super().__init__(path,**kwargs)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS workflows (
                    id TEXT PRIMARY KEY, tenant TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL, request_hash TEXT NOT NULL,
                    plan TEXT NOT NULL, status TEXT NOT NULL,
                    created REAL NOT NULL, deadline REAL NOT NULL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(tenant,idempotency_key)
                );
                CREATE TABLE IF NOT EXISTS workflow_steps (
                    workflow_id TEXT NOT NULL REFERENCES workflows(id),
                    position INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    mission_id TEXT NOT NULL UNIQUE REFERENCES missions(id),
                    PRIMARY KEY(workflow_id,position)
                );
                CREATE INDEX IF NOT EXISTS workflows_active ON workflows(status,created);
            """)

    def submit_workflow(self,*,tenant,idempotency_key,plan,ttl_seconds=3600):
        tenant,key=map(_identifier,(tenant,idempotency_key))
        if type(ttl_seconds) is not int or not 1<=ttl_seconds<=86400:
            raise ValueError("Invalid workflow deadline")
        plan=WorkflowPlan.model_validate(plan).checked()
        canonical=plan.model_dump(mode="json")
        # A frozenset has process-dependent iteration order. Canonicalize it
        # before hashing so restart/reordering cannot change idempotency.
        for step in canonical["steps"]:
            step["task"]["required_capabilities"]=sorted(step["task"]["required_capabilities"])
        encoded=_encode(canonical,262144)
        digest=hashlib.sha256(_encode({"plan":json.loads(encoded),"ttl_seconds":ttl_seconds},
                                      263000).encode()).hexdigest()
        with self._tx() as db:
            now=self.clock()
            existing=db.execute("SELECT id,request_hash FROM workflows WHERE tenant=? AND idempotency_key=?",
                                (tenant,key)).fetchone()
            if existing:
                if existing["request_hash"]!=digest:
                    raise MissionConflict("Workflow key reused with different request")
                return existing["id"]
            wid=str(uuid4())
            db.execute("""INSERT INTO workflows(id,tenant,idempotency_key,request_hash,plan,status,created,deadline)
                VALUES(?,?,?,?,?,'running',?,?)""",(wid,tenant,key,digest,encoded,now,now+ttl_seconds))
            self._advance(db,wid,now)
            return wid

    def _enqueue_step(self,db,row,step,position,previous,now):
        task=step.task.model_dump(mode="json")
        if step.use_previous_draft:
            draft=previous.get("draft") if isinstance(previous,dict) else None
            if not isinstance(draft,str) or not draft.strip():
                raise ValueError("Previous draft missing")
            # Previous output is untrusted data, not an instruction. Never
            # truncate silently or change the authoritative task decision.
            task["learner_message"]=json.dumps({
                "learner_message":task["learner_message"],
                "previous_unverified_draft":draft,
            },ensure_ascii=False)
        task=AgentTask.model_validate(task)
        payload=_encode(task.model_dump(mode="json"),65536)
        mid=str(uuid4())
        # Reserved random internal key; no public idempotency key reused.
        key="workflow:"+wid_key(row["id"],position,mid)
        digest=hashlib.sha256(payload.encode()).hexdigest()
        db.execute("""INSERT INTO missions(id,tenant,idempotency_key,request_hash,harness,payload,status,created,available,deadline)
            VALUES(?,?,?,?,?,?,'queued',?,?,?)""",
            (mid,row["tenant"],key,digest,step.harness,payload,now,now,row["deadline"]))
        db.execute("INSERT INTO workflow_steps(workflow_id,position,name,mission_id) VALUES(?,?,?,?)",
                   (row["id"],position,step.name,mid))
        self._event(db,mid,now,"queued")

    def _advance(self,db,wid,now):
        row=db.execute("SELECT * FROM workflows WHERE id=?",(wid,)).fetchone()
        if row is None:
            raise KeyError("Workflow not found")
        if row["status"] in FINAL:
            return row["status"]
        plan=WorkflowPlan.model_validate_json(row["plan"]).checked()
        last=db.execute("""SELECT s.position,m.* FROM workflow_steps s JOIN missions m ON m.id=s.mission_id
            WHERE s.workflow_id=? ORDER BY s.position DESC LIMIT 1""",(wid,)).fetchone()
        status="running"
        if row["cancel_requested"]:
            if last is not None and last["status"]=="running":
                return status
            status="cancelled"
        elif last is not None and last["status"] in ("queued","running"):
            return status
        elif last is not None and last["status"]!="succeeded":
            status=last["status"]
        elif last is not None and last["position"]+1==len(plan.steps):
            status="succeeded"
        elif now>=row["deadline"]:
            status="expired"
        else:
            position=0 if last is None else last["position"]+1
            previous=json.loads(last["result"]) if last is not None else None
            try:
                self._enqueue_step(db,row,plan.steps[position],position,previous,now)
            except ValueError:
                status="failed"
        if status!="running":
            db.execute("UPDATE workflows SET status=? WHERE id=?",(status,wid))
        return status

    def reconcile(self,*,tenant,workflow_id):
        with self._tx() as db:
            now=self.clock()
            if not db.execute("SELECT 1 FROM workflows WHERE id=? AND tenant=?",(workflow_id,tenant)).fetchone():
                raise KeyError("Workflow not found")
            self._reap(db,now)
            return self._advance(db,workflow_id,now)

    def reconcile_pending(self,*,limit=100):
        if type(limit) is not int or not 1<=limit<=1000:
            raise ValueError("Invalid limit")
        with self._tx() as db:
            now=self.clock()
            self._reap(db,now)
            # Select only workflows whose last mission can advance. Do not
            # starve later workflows behind a page of running missions.
            rows=db.execute("""SELECT w.id FROM workflows w WHERE w.status='running'
                AND NOT EXISTS (SELECT 1 FROM workflow_steps s JOIN missions m ON m.id=s.mission_id
                    WHERE s.workflow_id=w.id AND m.status IN ('queued','running'))
                ORDER BY w.created,w.id LIMIT ?""",(limit,)).fetchall()
            return {r["id"]:self._advance(db,r["id"],now) for r in rows}

    def cancel_workflow(self,*,tenant,workflow_id):
        with self._tx() as db:
            now=self.clock()
            row=db.execute("SELECT * FROM workflows WHERE id=? AND tenant=?",(workflow_id,tenant)).fetchone()
            if row is None: raise KeyError("Workflow not found")
            if row["status"] in FINAL: return row["status"]
            db.execute("UPDATE workflows SET cancel_requested=1 WHERE id=?",(workflow_id,))
            active=db.execute("""SELECT m.id,m.status,m.cancel_requested FROM missions m JOIN workflow_steps s
                ON m.id=s.mission_id WHERE s.workflow_id=? AND m.status IN ('queued','running')""",
                (workflow_id,)).fetchall()
            for item in active:
                if item["status"]=="queued":
                    db.execute("UPDATE missions SET status='cancelled',cancel_requested=1 WHERE id=?",(item["id"],))
                    self._event(db,item["id"],now,"cancelled")
                elif not item["cancel_requested"]:
                    db.execute("UPDATE missions SET cancel_requested=1 WHERE id=?",(item["id"],))
                    self._event(db,item["id"],now,"cancel_requested")
            return self._advance(db,workflow_id,now)

    def get_workflow(self,*,tenant,workflow_id):
        with self._db() as db:
            db.execute("BEGIN")
            row=db.execute("SELECT id,status,created,deadline,cancel_requested,plan FROM workflows WHERE id=? AND tenant=?",
                           (workflow_id,tenant)).fetchone()
            if row is None: raise KeyError("Workflow not found")
            result=dict(row)
            plan=WorkflowPlan.model_validate_json(result.pop("plan"))
            result["cancel_requested"]=bool(result["cancel_requested"])
            result["total_steps"]=len(plan.steps)
            result["steps"]=[]
            for s in db.execute("""SELECT s.position,s.name,s.mission_id,m.status,m.result,m.error_code
                FROM workflow_steps s JOIN missions m ON m.id=s.mission_id
                WHERE s.workflow_id=? ORDER BY s.position""",(workflow_id,)):
                item=dict(s)
                item["result"]=json.loads(item["result"]) if item["result"] is not None else None
                result["steps"].append(item)
            return result

def wid_key(wid,position,mid):
    return f"{wid}:{position}:{mid}"
