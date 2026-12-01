"""Read-only mission metrics and durable, sanitized run-usage records.

This reference implementation does not send traces to a third party.
No learner text, prompts, tool outputs, credentials or upstream errors.
"""
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .missions import MissionStore, _identifier, MissionConflict

STATUSES=("queued","running","succeeded","failed","cancelled","interrupted","expired")
OUTCOMES=frozenset({"succeeded","failed","cancelled","interrupted"})
USAGE_SOURCES=frozenset({"reported","synthetic","unavailable"})

def _window(start,end):
    import math
    if (type(start) not in (int,float) or type(end) not in (int,float)
        or not math.isfinite(start) or not math.isfinite(end)
        or not 0<=start<end or end-start>31*86400):
        raise ValueError("Invalid metrics window")
    return start,end

def _duration(value):
    if type(value) is not int or not 0<=value<=86400000:
        raise ValueError("Invalid duration")
    return value

class AgentTelemetry(MissionStore):
    """Share the queue DB, so run receipts are attached to real missions.

    Only a trusted worker/coordinator may record usage. Receipt submission
    validates the current mission's tenant and harness and terminal status.
    """
    def __init__(self,path,**kwargs):
        super().__init__(path,**kwargs)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS agent_run_receipts (
                    mission_id TEXT PRIMARY KEY REFERENCES missions(id),
                    recorded REAL NOT NULL,
                    source TEXT NOT NULL,
                    model_calls INTEGER,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    duration_ms INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS agent_receipt_recorded
                    ON agent_run_receipts(recorded);
            """)

    def record_run(self,*,tenant,mission_id,harness,source,duration_ms,
                   model_calls=None,input_tokens=None,output_tokens=None):
        tenant,mission_id,harness=map(_identifier,(tenant,mission_id,harness))
        duration_ms=_duration(duration_ms)
        if source not in USAGE_SOURCES:
            raise ValueError("Invalid usage source")
        counts=(model_calls,input_tokens,output_tokens)
        if source=="unavailable":
            if any(n is not None for n in counts):
                raise ValueError("Unknown usage must remain null")
        elif (any(type(n) is not int or not 0<=n<=100000000 for n in counts)
              or model_calls>10000 or (model_calls==0 and (input_tokens or output_tokens))):
            raise ValueError("Invalid token usage")
        with self._tx() as db:
            mission=db.execute("SELECT harness,status FROM missions WHERE id=? AND tenant=?",
                               (mission_id,tenant)).fetchone()
            if mission is None:
                raise KeyError("Mission not found")
            if mission["harness"]!=harness or mission["status"] not in OUTCOMES:
                raise MissionConflict("Receipt requires matching terminal mission")
            receipt=(source,*counts,duration_ms)
            old=db.execute("""SELECT source,model_calls,input_tokens,output_tokens,duration_ms
                FROM agent_run_receipts WHERE mission_id=?""",(mission_id,)).fetchone()
            if old:
                if tuple(old)!=receipt:
                    raise MissionConflict("Conflicting usage receipt")
                return False
            db.execute("""INSERT INTO agent_run_receipts(mission_id,recorded,source,
                model_calls,input_tokens,output_tokens,duration_ms) VALUES(?,?,?,?,?,?,?)""",
                (mission_id,self.clock(),*receipt))
            return True

    def finish_with_usage(self,lease,*,result,usage):
        """Atomically persist the fenced terminal draft and synthetic usage."""
        from .missions import _encode
        encoded=_encode(result,65536)
        if (set(usage)!={"source","model_calls","input_tokens","output_tokens"}
            or usage["source"]!="synthetic" or any(type(usage[k]) is not int or not 0<=usage[k]<=1000000
                for k in ("model_calls","input_tokens","output_tokens"))):
            raise ValueError("Invalid synthetic usage")
        with self._tx() as db:
            now=self.clock()
            row=self._active(db,lease,now)
            status="cancelled" if row["cancel_requested"] else "succeeded"
            db.execute("""UPDATE missions SET status=?,result=?,error_code=NULL,owner=NULL,
                fence=NULL,lease_until=NULL WHERE id=?""",
                (status,encoded if status=="succeeded" else None,lease.mission_id))
            self._event(db,lease.mission_id,now,status)
            claimed=db.execute("SELECT MIN(at) FROM events WHERE mission_id=? AND kind='claimed'",(lease.mission_id,)).fetchone()[0]
            db.execute("""INSERT INTO agent_run_receipts(mission_id,recorded,source,model_calls,input_tokens,
                output_tokens,duration_ms) VALUES(?,?,?,?,?,?,?)""",(lease.mission_id,now,usage["source"],
                usage["model_calls"],usage["input_tokens"],usage["output_tokens"],
                max(0,round((now-claimed)*1000))))
            return status

    def summary(self,*,tenant,start,end,harness=None):
        """Cohort of missions submitted in the requested [start,end) window.

        Status and receipts are their current state, not an as-of reconstruction.
        Latency is derived from claim/terminal transitions. Missing usage is
        counted separately and never silently treated as zero.
        """
        tenant=_identifier(tenant)
        start,end=_window(start,end)
        where="m.tenant=? AND m.created>=? AND m.created<?"
        params=[tenant,start,end]
        if harness is not None:
            where+=" AND m.harness=?"
            params.append(_identifier(harness))
        with self._db() as db:
            db.execute("BEGIN")
            rows=db.execute(f"""SELECT m.harness,m.status,m.error_code,
                r.source,r.model_calls,r.input_tokens,r.output_tokens,r.duration_ms,
                (SELECT MIN(e.at) FROM events e WHERE e.mission_id=m.id AND e.kind='claimed') AS claimed,
                (SELECT MAX(e.at) FROM events e WHERE e.mission_id=m.id AND e.kind=m.status
                    AND e.kind IN ('succeeded','failed','cancelled','interrupted')) AS finished
                FROM missions m LEFT JOIN agent_run_receipts r ON r.mission_id=m.id
                WHERE {where}""",params).fetchall()
        result={}
        for row in rows:
            name=row["harness"]
            group=result.setdefault(name,{"statuses":dict.fromkeys(STATUSES,0),
                "errors":{},"duration_count":0,"duration_sum_ms":0,
                "reported_runs":0,"synthetic_runs":0,"unknown_usage_runs":0,
                "reported_model_calls":0,"reported_input_tokens":0,"reported_output_tokens":0,
                "synthetic_model_calls":0,"synthetic_input_tokens":0,"synthetic_output_tokens":0})
            group["statuses"][row["status"]]+=1
            if row["error_code"]:
                code=row["error_code"]
                group["errors"][code]=group["errors"].get(code,0)+1
            if row["claimed"] is not None and row["finished"] is not None:
                elapsed=max(0,round(1000*(row["finished"]-row["claimed"])))
                group["duration_count"]+=1
                group["duration_sum_ms"]+=elapsed
            if row["source"]=="reported":
                group["reported_runs"]+=1
                for field in ("model_calls","input_tokens","output_tokens"):
                    group["reported_"+field]+=row[field]
            elif row["source"]=="synthetic":
                group["synthetic_runs"]+=1
                for field in ("model_calls","input_tokens","output_tokens"):
                    group["synthetic_"+field]+=row[field]
            elif row["status"] in OUTCOMES:
                group["unknown_usage_runs"]+=1
        for group in result.values():
            n=group["duration_count"]
            group["mean_execution_ms"]=round(group.pop("duration_sum_ms")/n,2) if n else None
            if group["reported_runs"]==0:
                for field in ("model_calls","input_tokens","output_tokens"):
                    group["reported_"+field]=None
        return {"start":start,"end":end,"harnesses":result}

    def purge_receipts(self,*,before,limit=1000):
        """Privileged retention maintenance, not a learner erasure mechanism."""
        import math
        if (type(before) not in (int,float) or not math.isfinite(before)
            or type(limit) is not int or not 1<=limit<=10000):
            raise ValueError("Invalid purge")
        with self._tx() as db:
            return db.execute("""DELETE FROM agent_run_receipts WHERE mission_id IN
                (SELECT mission_id FROM agent_run_receipts WHERE recorded<? ORDER BY recorded LIMIT ?)""",
                (before,limit)).rowcount
