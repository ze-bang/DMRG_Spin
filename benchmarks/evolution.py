"""Time and memory of a cooling run, a correlator in real time and an energy gap on TeNPy with U(1), at the settings a
request for thermodynamics, dynamics or a gap uses by default (bond dimension 256).

  cool_chain      thermal.cool of the open XX chain, 32 sites, to beta = 8 (TEBD order 4, steps of 0.025 in beta / 2)
  cool_cylinder   the same for the 24-site cylinder tri_yc4 (models.py), to beta = 0.5
  correlator      <A(t) A(0)> of that chain, A = sum_j c_j S^z_j a standing wave: the ground state, then two-site TDVP
                  with dt = 0.05, measured every 0.1 to t = 20
  gap             tri_yc4: the ground state, then the two lowest levels with S^z = 0, run again with twice the final
                  sweeps until the last two sweeps of both agree to 1e-10 (relative; at most three times)

One workload per call, since peak memory belongs to the process. Appends one JSON line to --out: ``seconds`` (without
imports), ``peak_rss_gb``, ``chi_max`` (the largest bond dimension reached) and numbers that show whether the result
moved; ``error`` is the largest difference from free fermions over the betas or times measured (chain only).

  python benchmarks/evolution.py cool_chain --threads 4 --out evolution.jsonl
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _record import append, machine, peak_rss_gb  # noqa: E402
from models import spec as make_spec  # noqa: E402

import dmrg_suite  # noqa: E402
from dmrg_suite import dynamics, exact, provenance, run, thermal  # noqa: E402
from dmrg_suite.backends import chi_ramp, get_backend  # noqa: E402
from dmrg_suite.backends._threads import blas_threads  # noqa: E402
from dmrg_suite.evolve import Evolution  # noqa: E402


def cool(spec, betas):
    th = thermal.cool(spec, betas, thermal.default_cooling(spec, chi=a.chi, dt=0.025), observables=("Sz", "C"))
    return th, {"energy": float(th.energy[-1]), "log_Z": float(th.logZ[-1]),
                "heat_capacity": float(th.heat_capacity[-1]), "chi_max": max(r["chi"] for r in th.records),
                "steps": th.records[-1]["steps"]}


def cool_chain():
    spec = exact.xx_chain(32)
    th, out = cool(spec, [1.0, 2.0, 4.0, 8.0])
    free = exact.Majorana.from_spec(spec)
    return {**out, "error": float(max(abs(E - free.energy(b)) for b, E in zip(th.beta, th.energy)))}


def cool_cylinder():
    return cool(make_spec("tri_yc4"), [0.25, 0.5])[1]


def correlator():
    spec = exact.xx_chain(32)
    gs, _, _ = run.ground_state(spec, "tenpy", chi_ramp(a.chi, final_sweeps=6), threads=a.threads)
    _, c = dynamics.sine_mode(32, 8)
    cor = dynamics.correlator(spec, gs, [0.1 * k for k in range(201)], Evolution(method="tdvp", dt=0.05, chi=a.chi),
                              coeffs=c, energy=gs.energy)
    G, free = cor.G[:, 0], exact.Majorana.from_spec(spec)
    return {"energy": gs.energy, "G_end": [float(G[-1].real), float(G[-1].imag)],
            "chi_max": max(r["chi"] for r in cor.records), "steps": cor.records[-1]["steps"],
            "error": float(max(abs(g - free.szsz_c_t(t, c)) for t, g in zip(cor.t, G)))}


def settled(gs):
    before, last = gs.sweeps[-2]["energy"], gs.sweeps[-1]["energy"]
    return abs(last - before) <= 1e-10 * max(1.0, abs(last))


def gap():
    spec = make_spec("tri_yc4")
    gs, _, _ = run.ground_state(spec, "tenpy", chi_ramp(a.chi, final_sweeps=6), threads=a.threads)
    for final_sweeps in (6, 12, 24):
        levels, _ = run.excited(spec, "tenpy", chi_ramp(a.chi, final_sweeps=final_sweeps), n_states=2,
                                threads=a.threads)
        if all(settled(g) for g in levels):
            break
    return {"energy": gs.energy, "levels": [g.energy for g in levels], "final_sweeps": final_sweeps,
            "settled": all(settled(g) for g in levels), "chi_max": max(s["chi"] for g in levels for s in g.sweeps)}


WORKLOADS = {f.__name__: f for f in (cool_chain, cool_cylinder, correlator, gap)}
p = argparse.ArgumentParser()
p.add_argument("workload", choices=sorted(WORKLOADS))
p.add_argument("--chi", type=int, default=256)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--out", required=True)
a = p.parse_args()

tenpy_version = get_backend("tenpy").version      # imports TeNPy before the timed span
t0 = time.time()
with blas_threads(a.threads):
    result = WORKLOADS[a.workload]()
seconds = time.time() - t0
sha, dirty = provenance.suite_commit()
append(a.out, {"record": "evolution", "workload": a.workload, "chi": a.chi, "seconds": seconds,
               "peak_rss_gb": peak_rss_gb(), **result, "suite_commit": sha[:7], "dirty": dirty,
               "suite_version": dmrg_suite.__version__, "backend_version": tenpy_version, "numpy": np.__version__,
               **machine(a.threads)})
