import os
import pytest
from anwkalan_ai_agents.live_config import load_live_route
pytestmark=pytest.mark.skipif(os.name!="posix",reason="POSIX secret mount")

def config(path):
    return {"AGENTS_LIVE_ENABLED":"1","AGENTS_OPENAI_MODEL":"explicit-model",
            "AGENTS_OPENAI_KEY_FILE":str(path)}

def test_explicit_mode_and_no_secret_repr(tmp_path):
    p=tmp_path/"key";p.write_text("synthetic-key");p.chmod(0o400)
    route=load_live_route("openai",env=config(p))
    assert route.read_key()=="synthetic-key"
    assert "synthetic-key" not in repr(route) and str(p) not in repr(route)
    for mode in ("AGENTS_LAB_MODE","AGENTS_NATIVE_LAB"):
        with pytest.raises(ValueError):load_live_route("openai",env={**config(p),mode:"1"})
    with pytest.raises(ValueError):load_live_route("openai",env={})

def test_unsafe_files_rejected(tmp_path):
    p=tmp_path/"key";p.write_text("synthetic-key");p.chmod(0o644)
    with pytest.raises(ValueError):load_live_route("openai",env=config(p)).read_key()
    p.chmod(0o400)
    link=tmp_path/"link";link.symlink_to(p)
    with pytest.raises(OSError):load_live_route("openai",env=config(link)).read_key()
    with pytest.raises(ValueError):load_live_route("openai",env=config(tmp_path)).read_key()
