"""Run every example in its own process on one thread and report pass / fail / skip and wall time.

    python examples/run_all.py [--threads 1] [--max-seconds 60]

Exit code 1 if an example fails, or (with --max-seconds) takes longer than that. Skipped examples (their backend is
not installed) do not fail the run.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--threads", type=int, default=1)
p.add_argument("--max-seconds", type=float, default=None, help="fail an example that takes longer than this")
a = p.parse_args()
here = Path(__file__).resolve().parent
env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
           OPENBLAS_NUM_THREADS=str(a.threads))
bad = 0
for ex in sorted(here.glob("[0-9][0-9]_*.py")):
    t0 = time.time()
    r = subprocess.run([sys.executable, str(ex)], env=env, cwd=here, capture_output=True, text=True)
    dt = time.time() - t0
    status = {0: "PASS", 77: "SKIP"}.get(r.returncode, "FAIL")
    if status == "PASS" and a.max_seconds and dt > a.max_seconds:
        status = "SLOW"
    bad += status in ("FAIL", "SLOW")
    print(f"{status}  {ex.name:<32} {dt:6.1f} s")
    print("      " + "\n      ".join((r.stdout + r.stderr).strip().splitlines()[-12:]))
print(f"{'all examples passed' if not bad else f'{bad} example(s) failed'}")
sys.exit(1 if bad else 0)
