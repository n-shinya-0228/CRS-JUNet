"""Run the H.0c queue from repository root. Never promote smoke results to full."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys

here = Path(__file__).resolve().parent
groups = [[k] for k in ("E.1e", "E.1c", "E.1a", "8ch", "C.2", "E.1g", "E.1f", "E.1b", "E.1d")]
groups.append(["D2_Hard", "D2_Soft"])
routes = sum(groups, [])
parser = argparse.ArgumentParser()
parser.add_argument("phase", choices=["smoke", "full"])
args = parser.parse_args()
run = here / "runs" / "h0c_20261214"
run.mkdir(parents=True, exist_ok=True)
lock = (run / "queue.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
log = (run / (args.phase + ".log")).open("a", buffering=1)


def record(*fields):
    print(datetime.now().astimezone().isoformat(), *fields, file=log)


def execute(flags, verify_resume=False):
    cmd = [sys.executable, "-Bu", str(here / "evaluate.py"), "--device", "cuda", "--resume", *flags]
    record(shlex.join(cmd))
    child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    record("PID", child.pid)
    reused = set()
    for line in child.stdout:
        log.write(line)
        if line.startswith("Reused "):
            reused.add(Path(line.strip().split()[-1]).stem)
    code = child.wait()
    record("exit", code, "reused", sorted(reused))
    return code == 0 and (not verify_resume or reused == set(routes))


record("launcher", os.getpid(), shlex.join(sys.argv))
files = ["evaluate.py", "launch_h0c.py", "evaluation_config.json", "checkpoint_manifest.json",
         "evaluation_plan.json"]
signature = hashlib.sha256(b"".join((here / f).read_bytes() for f in files)).hexdigest()
marker = run / "smoke_pass.sha256"
if args.phase == "smoke":
    flags = ["--smoke", "--models", *routes]
    if not execute(flags) or not execute(flags, verify_resume=True):
        sys.exit("Smoke or resume failed; see smoke.log")
    marker.write_text(signature)
    record("smoke and resume PASS", signature)
else:
    if marker.read_text() != signature:
        sys.exit("Repeat smoke after code/config changes")
    failed = []
    for group in groups:
        if not execute(["--models", *group]):
            failed.extend(group)
            record("HOLD", group)
    record("finished; review required:", failed)
    sys.exit(int(bool(failed)))
