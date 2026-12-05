#!/usr/bin/env python3
r"""Benchmark the J1-J2 triangular antiferromagnet against exact diagonalisation.

Same architecture as the chain benchmark -- purify, cool, then one
correction-vector solve per frequency.  Two things differ because the lattice is
two-dimensional:

* mapped onto the MPS ordering the couplings are long-ranged, so no Trotter
  splitting exists and the *imaginary-time* step uses TDVP instead of TEBD.
  Nothing about the frequency axis changes: it is still one independent
  variational solve per omega, with no real time and no Fourier transform.
* the Liouvillian MPO is wide (D ~ 40-90), so L^2 -- which the variational
  functional needs -- would cost thousands.  The solver therefore falls back to
  the correction-vector route, which never forms L^2.

Exact diagonalisation is resolved into U(1) magnetisation sectors, which reaches
16 sites: the smallest triangular torus on which every site has all six nearest
*and* all six next-nearest neighbours is 4x4.

    python benchmarks/benchmark_triangular.py --Lx 4 --Ly 3 --bc cylinder
    python benchmarks/benchmark_triangular.py --Lx 4 --Ly 4 --bc periodic --n-jobs 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddmrg_ft import ThermalDDMRG
from ddmrg_ft.benchmark.ed_sectors import SectorEDReference
from ddmrg_ft.models.lattice_models import TriangularJ1J2, shell_coordination


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--Lx", type=int, default=4)
    p.add_argument("--Ly", type=int, default=3)
    p.add_argument("--J1", type=float, default=1.0)
    p.add_argument("--J2", type=float, default=0.125)
    p.add_argument("--bc", default="cylinder", choices=["cylinder", "periodic", "open"])
    p.add_argument("--betas", type=float, nargs="+", default=[0.5, 2.0])
    p.add_argument("--eta", type=float, default=0.35)
    p.add_argument("--wmin", type=float, default=-1.5)
    p.add_argument("--wmax", type=float, default=4.5)
    p.add_argument("--nw", type=int, default=13)
    p.add_argument("--momenta", type=int, nargs="+", default=None,
                   help="pairs m1 m2 selecting q = (m1/Lx) b1 + (m2/Ly) b2")
    p.add_argument("--dbeta", type=float, default=0.05)
    p.add_argument("--chi-thermal", type=int, default=200)
    p.add_argument("--chi-cv", type=int, default=96)
    p.add_argument("--cutoff", type=float, default=1e-10)
    p.add_argument("--sweeps", type=int, default=4)
    p.add_argument("--solver", default="auto")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--skip-spectra", action="store_true")
    p.add_argument("--out", default="")
    args = p.parse_args()

    model = TriangularJ1J2(args.Lx, args.Ly, J1=args.J1, J2=args.J2, bc=args.bc,
                           require_full_shells=False)
    lat = model.lattice
    print(f"# {model}")
    print(f"# NN coordination {shell_coordination(lat, 1)}, "
          f"NNN {shell_coordination(lat, 2)}"
          + ("" if shell_coordination(lat, 2) == [6] else
             "   <- shell degenerate on this cluster"))
    print(f"# MPS ordering: {lat.order}, longest term spans {model.max_term_range} "
          f"sites; nearest-neighbour = {model.is_nearest_neighbour}")

    if args.momenta:
        qs = [(args.momenta[i], args.momenta[i + 1])
              for i in range(0, len(args.momenta), 2)]
    else:
        qs = [(args.Lx // 2, 0), (0, args.Ly // 2)]
    omegas = np.linspace(args.wmin, args.wmax, args.nw)

    # ---- exact diagonalisation, one pass per momentum over all temperatures --
    ed = SectorEDReference(model, verbose=False)
    t0 = time.time()
    ed_ref = {}
    for (m1, m2) in qs:
        q = lat.momentum(m1, m2)
        co = lat.momentum_coeffs(q)
        ed_ref[(m1, m2)] = ed.run(args.betas, coeffs=None if args.skip_spectra else co,
                                  omegas=None if args.skip_spectra else omegas,
                                  eta=args.eta)
        print(f"# ED done for q = ({m1},{m2})  [{time.time() - t0:.0f}s]", flush=True)
        if args.skip_spectra:
            break
    ref0 = next(iter(ed_ref.values()))
    print(f"# ED: E0 = {ref0['E0']:.10f}")

    # ---- purification + correction vector -----------------------------------
    run = ThermalDDMRG(model, verbose=True)
    t0 = time.time()
    run.thermalize(args.betas, dbeta=args.dbeta, chi_max=args.chi_thermal,
                   cutoff=args.cutoff)
    t_therm = time.time() - t0
    print(f"# thermalize {t_therm:.0f}s")

    report = {"model": model.name, "Lx": args.Lx, "Ly": args.Ly, "bc": args.bc,
              "J1": args.J1, "J2": args.J2, "N": lat.N, "eta": args.eta,
              "dbeta": args.dbeta, "chi_thermal": args.chi_thermal,
              "chi_cv": args.chi_cv, "t_thermalize": t_therm,
              "nn_coord": shell_coordination(lat, 1),
              "nnn_coord": shell_coordination(lat, 2),
              "max_term_range": model.max_term_range, "thermo": [], "rows": []}

    print(f"\n{'beta':>6} {'quantity':>10} {'MPS':>18} {'ED':>18} {'|dev|':>10}")
    for i, beta in enumerate(args.betas):
        st = run.thermal_state(beta)
        for name, a, e in (("<H>_T", st.energy, float(ref0["energy"][i])),
                           ("log Z", st.logZ, float(ref0["logZ"][i]))):
            print(f"{beta:6.2f} {name:>10} {a:18.10f} {e:18.10f} {abs(a - e):10.2e}")
            report["thermo"].append({"beta": beta, "quantity": name,
                                     "mps": a, "ed": e, "dev": abs(a - e)})
    if args.skip_spectra:
        _write(report, args.out)
        return

    print(f"\n{'beta':>6} {'q (m1,m2)':>11} {'peak':>9} {'max|dI|':>10} "
          f"{'rel.peak':>10} {'chi':>5} {'time':>8}")
    for (m1, m2) in qs:
        co = lat.momentum_coeffs(lat.momentum(m1, m2))
        ref = ed_ref[(m1, m2)]
        for i, beta in enumerate(args.betas):
            t0 = time.time()
            res = run.spectrum(beta, omegas, args.eta, coeffs=co,
                               chi_max=args.chi_cv, cutoff=max(args.cutoff, 1e-10),
                               solver=args.solver, n_sweeps=args.sweeps,
                               n_jobs=args.n_jobs, chi_source=args.chi_thermal)
            dt = time.time() - t0
            I_ed = ref["I"][i]
            dev = float(np.max(np.abs(res.I - I_ed)))
            peak = float(np.max(I_ed))
            print(f"{beta:6.2f} {f'({m1},{m2})':>11} {peak:9.4f} {dev:10.2e} "
                  f"{dev / max(peak, 1e-12):10.2e} {int(np.max(res.chi)):5d} "
                  f"{dt:7.0f}s", flush=True)
            report["rows"].append({
                "beta": beta, "m1": m1, "m2": m2,
                "q": lat.momentum(m1, m2).tolist(),
                "max_abs_dev": dev, "rel_dev": dev / max(peak, 1e-12), "peak": peak,
                "m0_mps": float(res.meta["m0_exact"]), "m0_ed": float(ref["m0"][i]),
                "chi": int(np.max(res.chi)), "time_s": dt, "solver": res.meta["solver"],
                "omegas": omegas.tolist(), "I_mps": res.I.tolist(),
                "I_ed": I_ed.tolist()})
    worst = max((r["max_abs_dev"] for r in report["rows"]), default=0.0)
    print(f"\n# WORST deviation over all (beta, q): {worst:.3e}")
    _write(report, args.out)


def _write(report, out):
    if out:
        Path(out).write_text(json.dumps(report, indent=1))
        print(f"# wrote {out}")


if __name__ == "__main__":
    main()
