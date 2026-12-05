"""Where a suite run spends its time outside the engine's sweeps: cProfile around run.ground_state (with a result
file written and observables measured where the backend has them), then the time per suite stage.

  python benchmarks/profile_suite.py tri_yc4 tenpy-u1 --chis 64,128,256,512 --out profile.jsonl
Appends one JSON line: the stage times, the sweep time, and the 25 most expensive functions by own time and by
cumulative time.
"""
import argparse
import cProfile
import io
import os
import pstats
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _record import append, machine  # noqa: E402
from models import MODES, spec as make_spec  # noqa: E402

from dmrg_suite import model as M, provenance, run  # noqa: E402
from dmrg_suite.backends import Schedule, get_backend  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("mode", choices=sorted(MODES))
p.add_argument("--chis", default="64,128,256,512")
p.add_argument("--threads", type=int)
p.add_argument("--out", required=True)
a = p.parse_args()
backend, sym = MODES[a.mode]
chis = [int(c) for c in a.chis.split(",")]
sch = Schedule(chi=chis, mixer_sweeps=len(chis) - 1)
if backend == "tenpy":
    import tenpy.algorithms.dmrg  # noqa: F401
else:
    import pyblock2.driver.core  # noqa: F401
out = Path(tempfile.mkdtemp(prefix="prof_", dir=os.environ.get("DMRG_SUITE_SCRATCH"))) / "r.h5"
meas = ["Sz", "SzSz"] if backend == "tenpy" else []

stages = {}
t = time.time()
spec = make_spec(a.model)
stages["model_build_s"] = time.time() - t
t = time.time()
M.check_symmetry(spec, sym)
stages["symmetry_check_s"] = time.time() - t
t = time.time()
rec0 = provenance.start(spec, get_backend(backend), sch, allow_dirty=True)
stages["provenance_start_s"] = time.time() - t

prof = cProfile.Profile()
t = time.time()
prof.enable()
gs, obs, rec = run.ground_state(spec, backend, sch, symmetry=sym, measure=meas, out=out, allow_dirty=True,
                                threads=a.threads)
prof.disable()
total = time.time() - t
sweeps = sum(s["wall_s"] for s in gs.sweeps)


def top(key):
    buf = io.StringIO()
    st = pstats.Stats(prof, stream=buf)
    st.sort_stats(key)
    rows = []
    for (f, ln, fn), (cc, nc, tt, ct, _) in sorted(st.stats.items(), key=lambda kv: -kv[1][2 if key == "tottime" else 3])[:25]:
        rows.append({"function": f"{Path(f).name}:{ln}:{fn}", "calls": nc, "tottime_s": round(tt, 4),
                     "cumtime_s": round(ct, 4)})
    return rows


t = time.time()
provenance.write_result(out.with_name("again.h5"), rec, gs, obs, spec)
stages["write_result_s"] = time.time() - t
if meas:
    t = time.time()
    get_backend(backend).measure(gs, meas)
    stages["measure_s"] = time.time() - t
append(a.out, {"record": "profile", "model": a.model, "N": spec.N, "mode": a.mode, "chis": chis,
               "ground_state_total_s": total, "sweeps_s": sweeps, "outside_sweeps_s": total - sweeps,
               "outside_fraction": (total - sweeps) / total, "stages": stages,
               "top_tottime": top("tottime"), "top_cumtime": top("cumulative"),
               "suite_commit": rec["suite_commit_short"], **machine(gs.extra.get("threads") or a.threads)})
