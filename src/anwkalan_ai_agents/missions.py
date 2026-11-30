"""Durable single-host mission queue, with leases and fencing.

SQLite is an initial reference backend. All times are epoch seconds, from
the trusted server clock. Never automatically replay a mission after an
ambiguous provider execution. Mission payloads contain only minimized data.
"""
import hashlib
import json
import math
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

class MissionConflict(RuntimeError):
    pass

class LeaseLost(MissionConflict):
    pass

TERMINAL = frozenset({"succeeded","failed","cancelled","interrupted","expired"})

def _encode(value, limit):
    if not isinstance(value, dict):
        raise ValueError("Expected object")
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",",":"), allow_nan=False)
    if len(data.encode("utf-8")) > limit:
        raise ValueError("Object exceeds size limit")
    return data

def _identifier(value):
    if not isinstance(value,str) or not value.strip() or len(value)>128:
        raise ValueError("Invalid identifier")
    return value

@dataclass(frozen=True)
class Lease:
    mission_id: str
    owner: str
    fence: str
    harness: str
    payload: dict
    lease_until: float
    deadline: float

class MissionStore:
    def __init__(self, path, *, clock=time.time):
        self.path = str(Path(path).resolve())
        self.clock = clock
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS missions (
                    id TEXT PRIMARY KEY, tenant TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL, request_hash TEXT NOT NULL,
                    harness TEXT NOT NULL, payload TEXT NOT NULL,
                    status TEXT NOT NULL, created REAL NOT NULL,
                    available REAL NOT NULL, deadline REAL NOT NULL,
                    owner TEXT, fence TEXT, lease_until REAL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    result TEXT, error_code TEXT,
                    UNIQUE(tenant,idempotency_key)
                );
                CREATE INDEX IF NOT EXISTS mission_queue ON missions(status,available,created);
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    mission_id TEXT NOT NULL REFERENCES missions(id),
                    at REAL NOT NULL, kind TEXT NOT NULL
                );
            """)

    @contextmanager
    def _db(self):
        db=sqlite3.connect(self.path, timeout=5, isolation_level=None)
        db.row_factory=sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA busy_timeout=5000")
            yield db
        finally:
            db.close()

    @contextmanager
    def _tx(self):
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    @staticmethod
    def _event(db, mid, at, kind):
        db.execute("INSERT INTO events(mission_id,at,kind) VALUES(?,?,?)",(mid,at,kind))

    def submit(self, *, tenant, idempotency_key, harness, payload,
               delay_seconds=0, ttl_seconds=3600):
        tenant,key,harness=map(_identifier,(tenant,idempotency_key,harness))
        if (type(delay_seconds) is not int or type(ttl_seconds) is not int
            or not 0<=delay_seconds<ttl_seconds<=86400):
            raise ValueError("Invalid scheduling bounds")
        encoded=_encode(payload,65536)
        digest=hashlib.sha256(_encode({"harness":harness,"payload":payload,
            "delay_seconds":delay_seconds,"ttl_seconds":ttl_seconds},70000).encode()).hexdigest()
        with self._tx() as db:
            now=self.clock()
            row=db.execute("SELECT id,request_hash FROM missions WHERE tenant=? AND idempotency_key=?",
                           (tenant,key)).fetchone()
            if row:
                if row["request_hash"]!=digest:
                    raise MissionConflict("Idempotency key reused with different request")
                return row["id"]
            mid=str(uuid4())
            db.execute("""INSERT INTO missions(id,tenant,idempotency_key,request_hash,harness,payload,status,created,available,deadline)
                VALUES(?,?,?,?,?,?,'queued',?,?,?)""",
                (mid,tenant,key,digest,harness,encoded,now,now+delay_seconds,now+ttl_seconds))
            self._event(db,mid,now,"queued")
            return mid

    def _reap(self,db,now):
        rows=db.execute("""SELECT id,status,cancel_requested,deadline FROM missions
            WHERE (status='queued' AND deadline<=?)
            OR (status='running' AND (deadline<=? OR lease_until<=?))""",(now,now,now)).fetchall()
        for row in rows:
            status=("cancelled" if row["cancel_requested"] else
                    "expired" if row["status"]=="queued" else "interrupted")
            db.execute("""UPDATE missions SET status=?,owner=NULL,fence=NULL,lease_until=NULL,
                error_code=? WHERE id=?""",(status,"execution_uncertain" if status=="interrupted" else None,row["id"]))
            self._event(db,row["id"],now,status)
        return len(rows)

    def reap(self):
        with self._tx() as db:
            return self._reap(db,self.clock())

    def claim(self, *, owner, harnesses, lease_seconds=60):
        _identifier(owner)
        names=tuple(sorted(set(harnesses)))
        if not names or len(names)>32:
            raise ValueError("Invalid worker capability list")
        for name in names: _identifier(name)
        if type(lease_seconds) is not int or not 1<=lease_seconds<=300:
            raise ValueError("Invalid lease duration")
        with self._tx() as db:
            now=self.clock()
            self._reap(db,now)
            placeholders=",".join("?" for _ in names)
            row=db.execute(f"""SELECT * FROM missions WHERE status='queued'
                AND available<=? AND deadline>? AND harness IN ({placeholders})
                ORDER BY available,created,id LIMIT 1""",(now,now,*names)).fetchone()
            if row is None: return None
            fence=str(uuid4())
            until=min(now+lease_seconds,row["deadline"])
            db.execute("""UPDATE missions SET status='running',owner=?,fence=?,lease_until=?
                WHERE id=?""",(owner,fence,until,row["id"]))
            self._event(db,row["id"],now,"claimed")
            return Lease(row["id"],owner,fence,row["harness"],json.loads(row["payload"]),until,row["deadline"])

    def _active(self,db,lease,now):
        row=db.execute("SELECT * FROM missions WHERE id=?",(lease.mission_id,)).fetchone()
        if (not row or row["status"]!="running" or row["owner"]!=lease.owner
            or row["fence"]!=lease.fence or row["lease_until"]<=now or row["deadline"]<=now):
            raise LeaseLost("Lease expired or revoked")
        return row

    def heartbeat(self,lease,*,lease_seconds=60):
        if type(lease_seconds) is not int or not 1<=lease_seconds<=300:
            raise ValueError("Invalid lease duration")
        with self._tx() as db:
            now=self.clock()
            row=self._active(db,lease,now)
            if row["cancel_requested"]:
                return False
            db.execute("UPDATE missions SET lease_until=? WHERE id=?",
                       (min(now+lease_seconds,row["deadline"]),lease.mission_id))
            return True

    def finish(self,lease,*,result=None,error_code=None):
        if (result is None)==(error_code is None):
            raise ValueError("Provide exactly one outcome")
        encoded=_encode(result,65536) if result is not None else None
        if error_code is not None and error_code not in {"execution_failed","invalid_task","budget_exceeded","provider_unavailable"}:
            raise ValueError("Unapproved error code")
        with self._tx() as db:
            now=self.clock()
            row=self._active(db,lease,now)
            status="cancelled" if row["cancel_requested"] else "succeeded" if result is not None else "failed"
            db.execute("""UPDATE missions SET status=?,result=?,error_code=?,owner=NULL,fence=NULL,lease_until=NULL
                WHERE id=?""",(status,encoded if status=="succeeded" else None,
                error_code if status=="failed" else None,lease.mission_id))
            self._event(db,lease.mission_id,now,status)
            return status

    def interrupt(self,lease,*,reason="execution_uncertain"):
        """Record an uncertain outcome without replaying external actions."""
        if reason not in {"execution_uncertain","execution_timeout","worker_stopped"}:
            raise ValueError("Unapproved interruption code")
        with self._tx() as db:
            now=self.clock()
            row=self._active(db,lease,now)
            status="cancelled" if row["cancel_requested"] else "interrupted"
            db.execute("""UPDATE missions SET status=?,error_code=?,owner=NULL,fence=NULL,lease_until=NULL
                WHERE id=?""",(status,reason if status=="interrupted" else None,lease.mission_id))
            self._event(db,lease.mission_id,now,status)
            return status

    def cancel(self,*,tenant,mission_id):
        with self._tx() as db:
            now=self.clock()
            row=db.execute("SELECT status,cancel_requested FROM missions WHERE id=? AND tenant=?",
                           (mission_id,tenant)).fetchone()
            if row is None: raise KeyError("Mission not found")
            if row["status"] in TERMINAL: return row["status"]
            if row["status"]=="queued":
                db.execute("UPDATE missions SET status='cancelled',cancel_requested=1 WHERE id=?",(mission_id,))
                self._event(db,mission_id,now,"cancelled")
                return "cancelled"
            if not row["cancel_requested"]:
                db.execute("UPDATE missions SET cancel_requested=1 WHERE id=?",(mission_id,))
                self._event(db,mission_id,now,"cancel_requested")
            return "cancel_requested"

    def get(self,*,tenant,mission_id):
        with self._db() as db:
            row=db.execute("""SELECT id,harness,status,created,available,deadline,cancel_requested,result,error_code
                FROM missions WHERE id=? AND tenant=?""",(mission_id,tenant)).fetchone()
            if row is None: raise KeyError("Mission not found")
            out=dict(row)
            out["result"]=json.loads(out["result"]) if out["result"] is not None else None
            out["cancel_requested"]=bool(out["cancel_requested"])
            out["events"]=[dict(e) for e in db.execute("SELECT at,kind FROM events WHERE mission_id=? ORDER BY seq",(mission_id,))]
            return out
