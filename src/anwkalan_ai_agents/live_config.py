"""Explicit operator-only live route settings; no real calls in this module."""
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path

ROUTES=frozenset({"openai","google_adk","deepseek"})

@dataclass(frozen=True)
class LiveRoute:
    provider: str
    model: str
    secret_path: Path=field(repr=False)

    def read_key(self):
        # Linux workers, no symlinks at the final component. Parent directory
        # must be a trusted secret mount, not writable by untrusted users.
        flags=os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC
        fd=os.open(self.secret_path,flags)
        try:
            info=os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
                raise ValueError("Unsafe credential file")
            if info.st_uid not in (0,os.geteuid()):
                raise ValueError("Untrusted credential owner")
            raw=os.read(fd,4097)
            if len(raw)>4096:
                raise ValueError("Invalid credential length")
            key=raw.decode("utf-8").strip()
            if not key or any(ord(c)<33 or ord(c)>126 for c in key):
                raise ValueError("Invalid credential format")
            return key
        finally:
            os.close(fd)

def load_live_route(provider,*,env=None):
    env=os.environ if env is None else env
    if env.get("AGENTS_LIVE_ENABLED")!="1" or env.get("AGENTS_LAB_MODE")=="1" or env.get("AGENTS_NATIVE_LAB")=="1":
        raise ValueError("Live route disabled")
    if provider not in ROUTES:
        raise ValueError("Unknown live route")
    prefix="AGENTS_"+provider.upper()
    model=env.get(prefix+"_MODEL","")
    secret=env.get(prefix+"_KEY_FILE","")
    if not re.fullmatch(r"[A-Za-z0-9._:/-]{1,128}",model) or not secret or not Path(secret).is_absolute():
        raise ValueError("Explicit model and absolute credential file required")
    return LiveRoute(provider,model,Path(secret))
