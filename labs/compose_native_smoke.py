"""Host-side reproducible smoke. Creates and removes only its own lab project."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

ENGINE_REV="b00eba1e04e8495a967f4653dec5e9380c59193c"
ROOT=Path(__file__).resolve().parents[1]

def main():
    engine=Path(os.environ["ANW_ENGINE_CHECKOUT"]).resolve()
    rev=subprocess.check_output(["git","-C",str(engine),"rev-parse","HEAD"],text=True).strip()
    if rev!=ENGINE_REV:
        raise RuntimeError("Unexpected Engine revision")
    if subprocess.check_output(["git","-C",str(engine),"status","--porcelain"],text=True).strip():
        raise RuntimeError("Engine checkout is not clean")
    env={**os.environ,"ANW_ENGINE_CHECKOUT":str(engine),
         "AGENTS_MISSION_TOKEN":secrets.token_hex(32)}
    project="anw-native-"+secrets.token_hex(5)
    base=["docker","compose","-p",project,"-f",str(ROOT/"compose.native-lab.yml")]
    def run(*args,timeout=90,capture=False,input=None):
        return subprocess.run([*base,*args],cwd=ROOT,env=env,check=True,
            text=True,timeout=timeout,input=input,capture_output=capture).stdout
    def api(path,body=None):
        code="""import os,json,sys,urllib.request
path,body=json.load(sys.stdin)
req=urllib.request.Request('http://127.0.0.1:8000'+path,
    data=None if body is None else json.dumps(body).encode(),
    headers={'X-Service-Token':os.environ['AGENTS_MISSION_TOKEN'],'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=3) as r: print(r.read().decode())"""
        return json.loads(run("exec","-T","api","python","-c",code,capture=True,
                              input=json.dumps([path,body]),timeout=10))
    def wait(fn,check,seconds=70):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            try:
                value=fn()
                if check(value):return value
            except subprocess.CalledProcessError:
                pass
            time.sleep(.3)
        raise RuntimeError("Laboratory condition not reached")
    def ready():
        return wait(lambda:api("/health/ready"),lambda x:x["status"]=="ready",30)
    task={"objective":"Vérification mathématique synthétique","learner_message":"Aide",
        "pedagogical_decision":"GIVE_HINT","assistance_allowed":True,
        "required_capabilities":["native_tools"],"max_tokens":128}
    try:
        run("config","--quiet")
        run("up","-d","--build",timeout=480)
        ready()
        # Assert actual container configuration and SDK separation. Do not dump
        # docker inspect: its environment includes the disposable API token.
        for service,expected in [("api",None),("coordinator",None),
            ("openai-worker","openai-agents"),("google-worker","google-adk"),
            ("deepseek-worker","deepseek-harness-sdk")]:
            cid=run("ps","-q",service,capture=True).strip()
            mode=subprocess.check_output(["docker","inspect","--format",
                "{{.HostConfig.NetworkMode}}|{{.HostConfig.ReadonlyRootfs}}|{{.Config.User}}",cid],text=True).strip()
            assert mode=="none|true|service",mode
            code="""import importlib.metadata as m,json
names={'openai-agents','google-adk','deepseek-harness-sdk'}
print(json.dumps(sorted(n for n in names if any(d.metadata['Name'].lower()==n for d in m.distributions()))))"""
            installed=json.loads(run("exec","-T",service,"python","-c",code,capture=True))
            assert installed==([expected] if expected else []),(service,installed)
            print("ISOLATED_ROLE",service,installed,flush=True)
        # Stop the second runtime before creating the workflow.
        run("stop","google-worker")
        plan={"steps":[{"name":route,"harness":route,"task":task,"use_previous_draft":i>0}
            for i,route in enumerate(("openai","google_adk","deepseek"))]}
        body={"idempotency_key":"native-compose-flow","plan":plan}
        wid=api("/v1/internal/workflows",body)["workflow_id"]
        path="/v1/internal/workflows/"+wid
        checkpoint=wait(lambda:api(path),lambda x:len(x["steps"])==2
            and x["steps"][0]["status"]=="succeeded" and x["steps"][1]["status"]=="queued")
        first=checkpoint["steps"][0]["mission_id"]
        # Another runtime can process independent work while Google is stopped.
        mid=api("/v1/internal/missions",{"idempotency_key":"independent",
            "harness":"deepseek","task":task})["mission_id"]
        wait(lambda:api("/v1/internal/missions/"+mid),lambda x:x["status"]=="succeeded")
        run("restart","openai-worker","coordinator","api")
        ready()
        still=api(path)
        assert still["steps"][0]["mission_id"]==first
        assert still["steps"][0]["status"]=="succeeded" and still["steps"][1]["status"]=="queued"
        assert api("/v1/internal/workflows",body)["workflow_id"]==wid
        run("start","google-worker")
        result=wait(lambda:api(path),lambda x:x["status"]!="running")
        assert result["status"]=="succeeded",result["status"]
        assert len(result["steps"])==3 and result["steps"][0]["mission_id"]==first
        assert all(s["result"]["verified"] is False for s in result["steps"])
        now=time.time()
        metrics=api(f"/v1/internal/metrics?start={now-600}&end={now+600}")["harnesses"]
        assert metrics["openai"]["synthetic_runs"]==1
        assert metrics["google_adk"]["synthetic_runs"]==1
        assert metrics["deepseek"]["synthetic_runs"]==2
        assert all(g["reported_input_tokens"] is None for g in metrics.values())
        print("NATIVE_COMPOSE_ISOLATION_PASS",flush=True)
    finally:
        run("down","-v","--remove-orphans",timeout=90)

if __name__=="__main__":
    main()
