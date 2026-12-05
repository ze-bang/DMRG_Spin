"""Time to solution: one ground-state run of a benchmark problem through the suite. Records every sweep (energy,
largest discarded weight, bond dimension, wall time, cumulative wall time), the process CPU time over the run (all
threads), CPU efficiency = CPU time / (wall time x threads), and peak memory; appends one JSON line to --out.
Time to a target accuracy is read off the sweep records afterwards (report.py).

  python benchmarks/tts.py chain100 block2-su2 --ramp 512 --out runs.jsonl
  python benchmarks/tts.py tri_yc6 tenpy-u1 --chis 256,512,1024,1024,2048,2048,4096,4096 --mixer-sweeps 6 \\
      --budget-min 80 --threads 16 --out runs.jsonl
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _record import append, machine, peak_rss_gb  # noqa: E402
from models import MODES, spec as make_spec  # noqa: E402

from dmrg_suite import run  # noqa: E402
from dmrg_suite.backends import Schedule, chi_ramp, get_backend  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("mode", choices=sorted(MODES))
p.add_argument("--ramp", type=int, help="chi_ramp(chi_max) schedule (with --chi0, --final-sweeps, ...)")
p.add_argument("--chi0", type=int, default=32)
p.add_argument("--final-sweeps", type=int, default=4)
p.add_argument("--sweeps-per-stage", type=int, default=1)
p.add_argument("--chis", help="explicit bond dimension per sweep, comma separated")
p.add_argument("--mixer-sweeps", type=int, help="with --chis: sweeps with the mixer on (default: all but the last 2)")
p.add_argument("--mixer", type=float, default=1e-5)
p.add_argument("--solver-tol", type=float, default=1e-10)
p.add_argument("--cutoff", type=float, default=1e-12)
p.add_argument("--budget-min", type=float)
p.add_argument("--threads", type=int)
p.add_argument("--label", default="")
p.add_argument("--out", required=True)
a = p.parse_args()

backend, sym = MODES[a.mode]
spec = make_spec(a.model)
kw = dict(mixer=a.mixer, solver_tol=a.solver_tol, cutoff=a.cutoff,
          stop_after_s=a.budget_min * 60 if a.budget_min else None)
if a.chis:
    chis = [int(c) for c in a.chis.split(",")]
    ms = a.mixer_sweeps if a.mixer_sweeps is not None else max(len(chis) - 2, 0)
    sch = Schedule(chi=chis, mixer_sweeps=ms, **kw)
else:
    sch = chi_ramp(a.ramp, chi0=a.chi0, final_sweeps=a.final_sweeps, sweeps_per_stage=a.sweeps_per_stage, **kw)
cpu0, t0 = time.process_time(), time.time()
gs, _, prov = run.ground_state(spec, backend, sch, symmetry=sym, threads=a.threads)
wall, cpu = time.time() - t0, time.process_time() - cpu0
threads = gs.extra.get("threads") or a.threads
cum = 0.0
for s in gs.sweeps:
    cum += s["wall_s"]
    s["cum_wall_s"] = cum
append(a.out, {"record": "tts", "label": a.label, "model": a.model, "N": spec.N, "mode": a.mode, "backend": backend,
               "symmetry": sym, "schedule": sch.to_dict(), "energy": gs.energy, "sweeps": gs.sweeps,
               "sweep_wall_s": cum, "run_wall_s": wall, "cpu_s": cpu,
               "cpu_efficiency": cpu / (wall * threads) if threads else None, "peak_rss_gb": peak_rss_gb(),
               "stopped_early": gs.extra.get("stopped_early"), "mpo_bond_dim": gs.extra.get("mpo_bond_dim"),
               "suite_commit": prov["suite_commit_short"], "suite_version": prov.get("suite_version"),
               "backend_version": gs.backend_version, **machine(threads)})
