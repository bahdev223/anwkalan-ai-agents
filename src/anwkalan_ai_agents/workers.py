"""Single-host POSIX subprocess supervisor for trusted worker commands.

A process group is not a security sandbox. Deploy workers with external
container/cgroup limits, restricted egress and only scoped credentials.
"""
import json
import os
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from collections.abc import Mapping
from .missions import MissionStore, LeaseLost
from .harnesses.base import AgentTask

@dataclass(frozen=True)
class WorkerOutcome:
    mission_id: str
    status: str

class WorkerManager:
    def __init__(self,store:MissionStore,*,owner:str,commands:Mapping[str,tuple[str,...]],
                 child_env:Mapping[str,str]|None=None,lease_seconds:int=15,
                 timeout_seconds:float=60,poll_seconds:float=0.1):
        if os.name!="posix":
            raise RuntimeError("POSIX worker required")
        if not commands or any(not cmd or not os.path.isabs(cmd[0]) for cmd in commands.values()):
            raise ValueError("Trusted absolute worker commands required")
        if type(lease_seconds) is not int or not 2<=lease_seconds<=300:
            raise ValueError("Invalid lease")
        if not 0.05<=poll_seconds<=min(1,lease_seconds/4) or not 0.1<=timeout_seconds<=300:
            raise ValueError("Invalid timing")
        self.store=store
        self.owner=owner
        self.commands={name:tuple(cmd) for name,cmd in commands.items()}
        self.child_env=dict(child_env or {})
        self.lease_seconds=lease_seconds
        self.timeout_seconds=timeout_seconds
        self.poll_seconds=poll_seconds

    @staticmethod
    def _kill_group(process):
        # The child starts a new session; never signal the supervisor's group.
        try:
            os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)

    def _finish(self,lease,usage=None,**kwargs):
        try:
            if usage is not None and hasattr(self.store,"finish_with_usage"):
                status=self.store.finish_with_usage(lease,usage=usage,**kwargs)
            else:
                status=self.store.finish(lease,**kwargs)
            return WorkerOutcome(lease.mission_id,status)
        except LeaseLost:
            self.store.reap()
            return WorkerOutcome(lease.mission_id,"lease_lost")

    def _interrupt(self,lease,reason):
        try:
            return WorkerOutcome(lease.mission_id,self.store.interrupt(lease,reason=reason))
        except LeaseLost:
            self.store.reap()
            return WorkerOutcome(lease.mission_id,"lease_lost")

    @staticmethod
    def _result(raw,harness):
        data=json.loads(raw)
        if not isinstance(data,dict):
            raise ValueError("Invalid protocol")
        if data.get("ok") is False and set(data)=={"ok","error_code"}:
            code=data["error_code"]
            if code not in {"execution_failed","invalid_task","provider_unavailable","budget_exceeded"}:
                raise ValueError("Invalid failure")
            return {"error_code":code}
        if data.get("ok") is not True or set(data) not in ({"ok","result"},{"ok","result","usage"}):
            raise ValueError("Invalid protocol")
        r=data["result"]
        if not isinstance(r,dict) or set(r)!={"harness","model","draft","finish_reason","verified"}:
            raise ValueError("Invalid result")
        if (r["harness"]!=harness or r["finish_reason"]!="completed" or r["verified"] is not False
            or not isinstance(r["model"],str) or not 1<=len(r["model"])<=128
            or not isinstance(r["draft"],str) or not r["draft"].strip()
            or len(r["draft"])>16000):
            raise ValueError("Invalid draft")
        outcome={"result":r}
        if "usage" in data:
            u=data["usage"]
            if (not isinstance(u,dict) or set(u)!={"source","model_calls","input_tokens","output_tokens"}
                or u["source"]!="synthetic"
                or any(type(u[k]) is not int or not 0<=u[k]<=1000000 for k in ("model_calls","input_tokens","output_tokens"))):
                raise ValueError("Invalid synthetic usage")
            outcome["usage"]=u
        return outcome

    def run_once(self,stop:Event|None=None):
        if stop is not None and stop.is_set():
            return None
        lease=self.store.claim(owner=self.owner,harnesses=self.commands,lease_seconds=self.lease_seconds)
        if lease is None:
            return None
        try:
            task=AgentTask.model_validate(lease.payload)
            if task.autonomy_check or not task.assistance_allowed:
                raise ValueError("Assistance forbidden")
            payload=json.dumps({"harness":lease.harness,"task":task.model_dump(mode="json")},
                               ensure_ascii=False,allow_nan=False).encode()
            if len(payload)>65536:
                raise ValueError("Oversized envelope")
        except Exception:
            return self._finish(lease,error_code="invalid_task")
        process=None
        try:
            with tempfile.TemporaryDirectory(prefix="anw-worker-") as directory:
                # No ambient credentials: only operator-configured environment.
                env={"PATH":os.defpath,"LANG":"C.UTF-8","PYTHONIOENCODING":"utf-8",**self.child_env,
                     "HOME":directory,"TMPDIR":directory}
                with tempfile.TemporaryFile(dir=directory) as inp,tempfile.TemporaryFile(dir=directory) as out:
                    inp.write(payload); inp.seek(0)
                    if not self.store.heartbeat(lease,lease_seconds=self.lease_seconds):
                        return self._interrupt(lease,"worker_stopped")
                    if stop is not None and stop.is_set():
                        return self._interrupt(lease,"worker_stopped")
                    remaining=lease.deadline-self.store.clock()
                    if remaining<=0:
                        return self._interrupt(lease,"execution_timeout")
                    end=time.monotonic()+min(self.timeout_seconds,remaining)
                    process=subprocess.Popen(self.commands[lease.harness],stdin=inp,stdout=out,
                        stderr=subprocess.DEVNULL,cwd=directory,env=env,start_new_session=True,
                        close_fds=True)
                    while True:
                        if stop is not None and stop.is_set():
                            self._kill_group(process)
                            return self._interrupt(lease,"worker_stopped")
                        if time.monotonic()>=end or os.fstat(out.fileno()).st_size>65536:
                            self._kill_group(process)
                            return self._interrupt(lease,"execution_timeout")
                        if not self.store.heartbeat(lease,lease_seconds=self.lease_seconds):
                            self._kill_group(process)
                            return self._interrupt(lease,"worker_stopped")
                        rc=process.poll()
                        if rc is not None:
                            # Clean up remaining descendants in the same session.
                            self._kill_group(process)
                            if rc!=0:
                                return self._interrupt(lease,"execution_uncertain")
                            out.seek(0)
                            try:
                                raw=out.read(65537)
                                if len(raw)>65536:
                                    raise ValueError("Oversized output")
                                outcome=self._result(raw,lease.harness)
                            except (ValueError,TypeError,KeyError):
                                return self._interrupt(lease,"execution_uncertain")
                            return self._finish(lease,**outcome)
                        time.sleep(self.poll_seconds)
        except LeaseLost:
            self.store.reap()
            return WorkerOutcome(lease.mission_id,"lease_lost")
        except Exception:
            return self._interrupt(lease,"execution_uncertain")
        finally:
            if process is not None and process.poll() is None:
                self._kill_group(process)
