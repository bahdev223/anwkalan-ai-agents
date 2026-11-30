"""Scoped reference memory, not the official learning record.

All identity, grants, source classifications and retention decisions come
from an authenticated application adapter. No model-facing write endpoint.
"""
from dataclasses import dataclass
import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

MemoryKind = Literal["working","episodic","semantic","procedural","learner"]
KINDS = frozenset({"working","episodic","semantic","procedural","learner"})
PERSONAL = frozenset({"working","episodic","learner"})
SOURCE_POLICY = {
    "working": frozenset({"task_context","agent_draft"}),
    "episodic": frozenset({"verified_interaction","agent_draft"}),
    "semantic": frozenset({"approved_knowledge"}),
    "procedural": frozenset({"approved_method"}),
    "learner": frozenset({"verified_learning_observation","learner_preference"}),
}
MAX_TTL = {"working":86400,"episodic":30*86400,"semantic":180*86400,
           "procedural":180*86400,"learner":30*86400}

class MemoryDenied(PermissionError):
    pass

class MemoryConflict(ValueError):
    pass

def identifier(value):
    if not isinstance(value,str) or not value.strip() or len(value)>128:
        raise ValueError("Invalid identifier")
    return value

@dataclass(frozen=True)
class MemoryScope:
    tenant: str
    learner: str | None = None
    mission: str | None = None
    read_kinds: frozenset[str] = frozenset()
    write_kinds: frozenset[str] = frozenset()

    def __post_init__(self):
        identifier(self.tenant)
        for value in (self.learner,self.mission):
            if value is not None:
                identifier(value)
        for name in ("read_kinds","write_kinds"):
            kinds=frozenset(getattr(self,name))
            if not kinds<=KINDS:
                raise ValueError("Invalid memory permissions")
            object.__setattr__(self,name,kinds)

    def partition(self,kind,*,write=False):
        if kind not in (self.write_kinds if write else self.read_kinds):
            raise MemoryDenied("Memory kind not granted")
        if kind in PERSONAL and self.learner is None:
            raise MemoryDenied("Learner scope required")
        if kind=="working" and self.mission is None:
            raise MemoryDenied("Mission scope required")
        return (self.tenant,self.learner if kind in PERSONAL else "",
                self.mission if kind=="working" else "",kind)

class MemoryStore:
    """Bounded SQLite reference store; use a separate protected DB."""
    def __init__(self,path,*,clock=time.time):
        self.path=str(Path(path).resolve())
        self.clock=clock
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
            CREATE TABLE IF NOT EXISTS memories(
              id TEXT PRIMARY KEY, tenant TEXT NOT NULL, learner TEXT NOT NULL,
              mission TEXT NOT NULL, kind TEXT NOT NULL,
              source_type TEXT NOT NULL, source_ref TEXT NOT NULL,
              idempotency_key TEXT NOT NULL, digest TEXT NOT NULL,
              content TEXT NOT NULL, created REAL NOT NULL, expires REAL NOT NULL,
              UNIQUE(tenant,learner,mission,kind,idempotency_key)
            );
            CREATE INDEX IF NOT EXISTS memory_scope ON memories(tenant,learner,mission,kind,expires,created);
            CREATE INDEX IF NOT EXISTS memory_expiry ON memories(expires);
            """)

    @contextmanager
    def _db(self):
        db=sqlite3.connect(self.path,timeout=5,isolation_level=None)
        db.row_factory=sqlite3.Row
        try:
            db.execute("PRAGMA busy_timeout=5000")
            db.execute("PRAGMA secure_delete=ON")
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

    def remember(self,scope:MemoryScope,*,kind,source_type,source_ref,
                 idempotency_key,content,ttl_seconds):
        partition=scope.partition(kind,write=True)
        source_ref=identifier(source_ref)
        key=identifier(idempotency_key)
        if source_type not in SOURCE_POLICY[kind]:
            raise MemoryDenied("Source classification not allowed")
        if type(ttl_seconds) is not int or not 1<=ttl_seconds<=MAX_TTL[kind]:
            raise ValueError("Invalid retention")
        if not isinstance(content,str) or not content.strip() or len(content.encode("utf-8"))>8192:
            raise ValueError("Invalid memory content")
        digest=hashlib.sha256(json.dumps([source_type,source_ref,content,ttl_seconds],
                                      ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        with self._tx() as db:
            now=self.clock()
            old=db.execute("""SELECT id,digest,expires FROM memories WHERE
                tenant=? AND learner=? AND mission=? AND kind=? AND idempotency_key=?""",
                (*partition,key)).fetchone()
            if old:
                if old["digest"]!=digest or old["expires"]<=now:
                    raise MemoryConflict("Memory key conflict or expired")
                return old["id"]
            # Hard per-partition cap, no silent eviction of live memories.
            count=db.execute("""SELECT count(*) FROM memories WHERE
                tenant=? AND learner=? AND mission=? AND kind=? AND expires>?""",
                (*partition,now)).fetchone()[0]
            if count>=256:
                raise MemoryConflict("Memory partition capacity reached")
            mid=str(uuid4())
            db.execute("""INSERT INTO memories(id,tenant,learner,mission,kind,
                source_type,source_ref,idempotency_key,digest,content,created,expires)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (mid,*partition,source_type,source_ref,key,digest,content,now,now+ttl_seconds))
            return mid

    def recall(self,scope:MemoryScope,*,kind,query=None,limit=8):
        partition=scope.partition(kind)
        if type(limit) is not int or not 1<=limit<=32:
            raise ValueError("Invalid memory limit")
        if query is not None and (not isinstance(query,str) or not query.strip() or len(query)>256):
            raise ValueError("Invalid query")
        # Literal substring matching, not vector search. No SQL wildcard expansion.
        with self._db() as db:
            rows=db.execute("""SELECT id,kind,source_type,source_ref,content,created,expires
                FROM memories WHERE tenant=? AND learner=? AND mission=? AND kind=? AND expires>?
                ORDER BY created DESC,id DESC""",(*partition,self.clock())).fetchall()
        result=[]
        for row in rows:
            if query is not None and query.casefold() not in row["content"].casefold():
                continue
            item=dict(row)
            item["authority"]="unverified_draft" if item["source_type"]=="agent_draft" else "reference_only"
            result.append(item)
            if len(result)>=limit:
                break
        return result

    def forget(self,scope:MemoryScope,*,kind,memory_id):
        partition=scope.partition(kind,write=True)
        with self._tx() as db:
            return db.execute("""DELETE FROM memories WHERE id=? AND tenant=? AND learner=?
                AND mission=? AND kind=?""",(identifier(memory_id),*partition)).rowcount==1

    def purge_expired(self,*,limit=1000):
        if type(limit) is not int or not 1<=limit<=10000:
            raise ValueError("Invalid purge batch")
        with self._tx() as db:
            return db.execute("""DELETE FROM memories WHERE id IN
                (SELECT id FROM memories WHERE expires<=? ORDER BY expires LIMIT ?)""",
                (self.clock(),limit)).rowcount

    def erase_learner(self,*,tenant,learner):
        """Privileged maintenance operation: authorize at the application boundary."""
        with self._tx() as db:
            return db.execute("DELETE FROM memories WHERE tenant=? AND learner=?",
                              (identifier(tenant),identifier(learner))).rowcount

def memory_context(store:MemoryStore,scope:MemoryScope,*,kinds,query=None,max_bytes=8192):
    """Return bounded JSON data, never system instructions or authoritative scores."""
    if type(max_bytes) is not int or not 128<=max_bytes<=32768:
        raise ValueError("Invalid context budget")
    requested=tuple(dict.fromkeys(kinds))
    if len(requested)>len(KINDS):
        raise ValueError("Invalid kinds")
    items=[]
    # Explicit ordering chosen by the trusted caller.
    for kind in requested:
        for item in store.recall(scope,kind=kind,query=query):
            compact={k:item[k] for k in ("kind","source_type","source_ref","authority","content")}
            candidate=json.dumps({"memory_is_reference_data":True,"items":items+[compact]},
                                 ensure_ascii=False,separators=(",",":"))
            if len(candidate.encode("utf-8"))<=max_bytes:
                items.append(compact)
    return json.dumps({"memory_is_reference_data":True,"items":items},
                      ensure_ascii=False,separators=(",",":"))
