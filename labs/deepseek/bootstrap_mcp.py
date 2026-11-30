"""Generate a disposable stdin payload from pinned public source checkouts.

Run on the lab host; generated output is passed to a network-disabled container.
Do not bundle private project directories or credentials.
"""
import base64
import io
from pathlib import Path
import subprocess
import sys
import tarfile

ENGINE_REV = "5d0303b6f3707f3f8eca7e3b9abc2047d768f07f"
AGENTS_REV = "07ca782776bdaf8889aab1d62fc8c13b3d348980"

def checked_source(path, revision, package):
    root = Path(path).resolve()
    actual = subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"], text=True).strip()
    if actual != revision:
        raise ValueError("Unexpected public source revision")
    # Archive only tracked package files at the pinned commit.
    archive = subprocess.check_output(["git","-C",str(root),"archive",revision,"src/"+package])
    return archive

def main():
    engine, agents = sys.argv[1:3]
    here = Path(__file__).resolve().parent
    output = io.BytesIO()
    with tarfile.open(fileobj=output,mode="w:gz") as dest:
        for path, revision, package, prefix in [
            (engine,ENGINE_REV,"anwkalan_engine","engine"),
            (agents,AGENTS_REV,"anwkalan_ai_agents","agents"),
        ]:
            with tarfile.open(fileobj=io.BytesIO(checked_source(path,revision,package))) as src:
                for info in src.getmembers():
                    if not info.isfile() or not info.name.startswith("src/"+package+"/"):
                        continue
                    info.name = prefix+"/"+info.name.removeprefix("src/")
                    dest.addfile(info,src.extractfile(info))
        for name in ("mcp_fixture.py","smoke_mcp.py"):
            dest.add(here/name,arcname=name)
    payload=repr(base64.b64encode(output.getvalue()).decode())
    print("import os,sys,tarfile,io,base64,tempfile,runpy")
    print("root=tempfile.mkdtemp()")
    print("tarfile.open(fileobj=io.BytesIO(base64.b64decode("+payload+")),mode='r:gz').extractall(root,filter='data')")
    print("os.environ['PYTHONPATH']=root+'/engine:'+root+'/agents'")
    print("sys.path[:0]=[root+'/engine',root+'/agents']")
    print("runpy.run_path(root+'/smoke_mcp.py',run_name='__main__')")

if __name__ == "__main__":
    main()
