"""Run one kernel suite at a time and reject samples overlapping service traffic."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from engine import idle, STOCK
from summary import summarize

SUITES = {
    "activation": ("gpu.py","relu"),
    "matrix": ("gpu.py","mx","--full"),
    "route": ("routing.py",),
    "norm": ("norm.py",),
    "rotate": ("rotate.py",),
    "dedup": ("dedup.py",),
    "expert": ("expert.py",),
    "w2": ("w2.py",),
}


def activity():
    return idle(STOCK) if Path(STOCK).is_socket() else None


def run(output):
    if not __debug__ or os.environ.get("CHECK_ONLY") or os.environ.get("BF_PTX"):
        raise RuntimeError("timings require assertions, timings enabled and the built PTX")
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        staged = []
        for name,(script,*args) in SUITES.items():
            before = activity()
            path = Path(tmp,f"{name}.jsonl")
            with path.open("w") as log:
                subprocess.run([sys.executable,str(Path("tests")/script),*args],stdout=log,check=True)
            if activity()!=before:
                raise RuntimeError(f"service counters changed during {name}, discarding run")
            staged.append(path)
        summarize(staged)
        for path in staged:
            path.replace(output/path.name)


if __name__=="__main__":
    run(Path("results/local"))
