"""Trusted operator-selected harness factory, invoked in a disposable child."""
import importlib
import json
import os
import sys
from dataclasses import asdict
from .harnesses.base import AgentTask, HarnessResult, HarnessUnavailable

def main():
    try:
        raw=sys.stdin.buffer.read(65537)
        if len(raw)>65536:
            raise ValueError("Oversized task")
        envelope=json.loads(raw)
        if set(envelope)!={"harness","task"}:
            raise ValueError("Invalid envelope")
        task=AgentTask.model_validate(envelope["task"])
        if task.autonomy_check or not task.assistance_allowed:
            raise ValueError("Assistance forbidden")
        module,name=sys.argv[1].split(":",1)
        factory=getattr(importlib.import_module(module),name)
        harness=factory()
        if harness.name!=envelope["harness"] or not task.required_capabilities<=harness.capabilities:
            raise ValueError("Unsupported harness or capability")
        circuit_path=os.environ.get("AGENTS_CIRCUIT_DB")
        if circuit_path:
            from .harnesses.circuit import CircuitBreaker
            from .harnesses.router import HarnessRouter
            router=HarnessRouter(breaker=CircuitBreaker(circuit_path))
            router.register(harness)
            result=router.run(harness.name,task)
        else:
            result=harness.run(task)
        if not isinstance(result,HarnessResult) or result.harness!=harness.name or result.finish_reason!="completed":
            raise ValueError("Incomplete result")
        output=asdict(result)
        # Even trusted adapters return drafts, never an official validation.
        output["verified"]=False
        envelope={"ok":True,"result":output}
        usage=getattr(harness,"usage",None)
        if usage is not None:
            envelope["usage"]=usage
        print(json.dumps(envelope,ensure_ascii=False),flush=True)
    except HarnessUnavailable:
        print(json.dumps({"ok":False,"error_code":"provider_unavailable"}),flush=True)
    except Exception:
        print(json.dumps({"ok":False,"error_code":"execution_failed"}),flush=True)

if __name__=="__main__":
    main()
