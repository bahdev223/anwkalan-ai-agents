"""Durable single-host circuit breaker for runtime availability.

The circuit tracks a configured route, not a verified provider outage.
No automatic fallback, retry or paid health probe is performed.
"""
import math
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from .base import HarnessUnavailable

class CircuitOpen(HarnessUnavailable):
    pass

@dataclass(frozen=True)
class CircuitPolicy:
    failure_threshold: int = 3
    cooldown_seconds: int = 60
    permit_seconds: int = 300

    def __post_init__(self):
        for value,lo,hi in ((self.failure_threshold,1,20),
                            (self.cooldown_seconds,1,3600),
                            (self.permit_seconds,1,3600)):
            if type(value) is not int or not lo<=value<=hi:
                raise ValueError("Invalid circuit policy")

@dataclass(frozen=True)
class Permit:
    route: str
    token: str

class CircuitBreaker:
    def __init__(self,path,*,policy=CircuitPolicy(),clock=time.time):
        self.path=str(Path(path).resolve())
        self.policy=policy
        self.clock=clock
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS circuits (
                    route TEXT PRIMARY KEY, state TEXT NOT NULL,
                    generation INTEGER NOT NULL, failures INTEGER NOT NULL,
                    until_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS circuit_permits (
                    token TEXT PRIMARY KEY, route TEXT NOT NULL REFERENCES circuits(route),
                    generation INTEGER NOT NULL, expires REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS circuit_permits_expiry ON circuit_permits(expires);
            """)

    @contextmanager
    def _db(self):
        db=sqlite3.connect(self.path,timeout=5,isolation_level=None)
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
    def _route(route):
        if not isinstance(route,str) or not route.strip() or len(route)>128:
            raise ValueError("Invalid circuit route")
        return route

    def _now(self):
        now=self.clock()
        if not math.isfinite(now):
            raise ValueError("Invalid circuit clock")
        return now

    @staticmethod
    def _change(db,route,state,generation,failures,until_at):
        db.execute("""UPDATE circuits SET state=?,generation=?,failures=?,until_at=?
            WHERE route=?""",(state,generation,failures,until_at,route))

    def acquire(self,route):
        route=self._route(route)
        denied=False
        permit=None
        with self._tx() as db:
            now=self._now()
            db.execute("DELETE FROM circuit_permits WHERE expires<=?",(now,))
            db.execute("INSERT OR IGNORE INTO circuits VALUES(?,'closed',0,0,0)",(route,))
            row=db.execute("SELECT * FROM circuits WHERE route=?",(route,)).fetchone()
            generation=row["generation"]
            if row["state"]=="half_open":
                if row["until_at"]<=now:
                    self._change(db,route,"open",generation+1,row["failures"],
                                 now+self.policy.cooldown_seconds)
                denied=True
            elif row["state"]=="open":
                if now<row["until_at"]:
                    denied=True
                else:
                    generation+=1
                    self._change(db,route,"half_open",generation,row["failures"],
                                 now+self.policy.permit_seconds)
            if not denied:
                permit=Permit(route,str(uuid4()))
                db.execute("INSERT INTO circuit_permits VALUES(?,?,?,?)",
                           (permit.token,route,generation,now+self.policy.permit_seconds))
        if denied:
            raise CircuitOpen("Runtime circuit unavailable")
        return permit

    def complete(self,permit,*,outcome):
        """Idempotent completion; stale or expired permits have no authority."""
        if outcome not in {"success","failure","neutral"}:
            raise ValueError("Invalid circuit outcome")
        with self._tx() as db:
            now=self._now()
            ticket=db.execute("SELECT * FROM circuit_permits WHERE token=? AND route=?",
                              (permit.token,permit.route)).fetchone()
            if ticket is None:
                return False
            db.execute("DELETE FROM circuit_permits WHERE token=?",(permit.token,))
            row=db.execute("SELECT * FROM circuits WHERE route=?",(permit.route,)).fetchone()
            if ticket["expires"]<=now or ticket["generation"]!=row["generation"]:
                return False
            generation=row["generation"]
            if row["state"]=="half_open":
                if outcome=="success":
                    self._change(db,permit.route,"closed",generation+1,0,0)
                else:
                    self._change(db,permit.route,"open",generation+1,row["failures"],
                                 now+self.policy.cooldown_seconds)
            elif row["state"]=="closed":
                if outcome=="success":
                    self._change(db,permit.route,"closed",generation,0,0)
                elif outcome=="failure":
                    failures=row["failures"]+1
                    if failures>=self.policy.failure_threshold:
                        self._change(db,permit.route,"open",generation+1,failures,
                                     now+self.policy.cooldown_seconds)
                    else:
                        self._change(db,permit.route,"closed",generation,failures,0)
            else:
                return False
            return True

    def snapshot(self,route):
        route=self._route(route)
        with self._db() as db:
            row=db.execute("SELECT state,failures,until_at FROM circuits WHERE route=?",
                           (route,)).fetchone()
            return dict(row) if row else {"state":"closed","failures":0,"until_at":0}
