#!/usr/bin/env python3
r"""Benchmark ``ddmrg_ft`` against exact diagonalisation.

Compares the purification + DDMRG finite-temperature spectral function against
the exact Lehmann representation on clusters small enough to diagonalise fully.

Usage
-----
    python benchmarks/benchmark_vs_ed.py --L 10 --betas 0.5 2.0 --chi-cv 128
    python benchmarks/benchmark_vs_ed.py --model xx --L 12 --n-jobs 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddmrg_ft import (EDReference, HeisenbergChain, StaggeredFieldChain, ThermalDDMRG,
                      XXChain, XXZChain, momentum_operator_dense)


MODELS = {
    "heisenberg": lambda L, **kw: HeisenbergChain(L, boundary="open"),
    "xx": lambda L, **kw: XXChain(L, boundary="open"),
    "xxz": lambda L, **kw: XXZChain(L, Jxy=1.0, Jz=0.5, boundary="open"),
    "field": lambda L, **kw: HeisenbergChain(L, hz=0.5, boundary="open"),
    "staggered": lambda L, **kw: StaggeredFieldChain(L, hz=1.0, hx=0.3, boundary="open"),
}


def run(args):
    model = MODELS[args.model](args.L)
    print(f"# model = {model}  (d = {model.sites[0].dim}, "
          f"conserve = {getattr(model.sites[0], 'conserve', None)})")
    ed = EDReference(model)
    print(f"# ED: dim = {ed.dim}, E0 = {ed.E[0]:.10f}")

    run_ft = ThermalDDMRG(model, mode=args.mode, verbose=True)
    t0 = time.time()
    run_ft.thermalize(args.betas, dbeta=args.dbeta, chi_max=args.chi_thermal,
                      cutoff=args.cutoff, method=args.evolution, order=4)
    t_therm = time.time() - t0

    omegas = np.linspace(args.wmin, args.wmax, args.nw)
    ks = [np.pi * n / (args.L + 1) for n in args.k_indices]
    report = {"model": args.model, "L": args.L, "eta": args.eta,
              "chi_thermal": args.chi_thermal, "chi_cv": args.chi_cv,
              "solver": args.solver, "t_thermalize": t_therm, "rows": []}

    for beta in args.betas:
        st = run_ft.thermal_state(beta)
        E_ed = float(np.sum(ed.weights(beta) * ed.E))
        print(f"\n=== beta = {beta}  (T = {1 / beta:.4f}) ===")
        print(f"  <H>_T : mps {st.energy:+.10f}   ed {E_ed:+.10f}   "
              f"|d| = {abs(st.energy - E_ed):.2e}")
        print(f"  log Z : mps {st.logZ:.10f}   ed {ed.logZ(beta):.10f}   "
              f"|d| = {abs(st.logZ - ed.logZ(beta)):.2e}")
        for n, k in zip(args.k_indices, ks):
            t0 = time.time()
            res = run_ft.spectrum(beta, omegas, args.eta, opname=args.op, momentum=k,
                                  chi_max=args.chi_cv, cutoff=max(args.cutoff, 1e-11),
                                  solver=args.solver, n_sweeps=args.sweeps,
                                  n_jobs=args.n_jobs, chi_source=args.chi_thermal,
                                  verbose=False)
            dt = time.time() - t0
            A = momentum_operator_dense(model, args.op, k)
            I_ed = ed.spectral(A, beta, omegas, args.eta)
            sr_ed = ed.sum_rules(A, beta)
            absdev = np.max(np.abs(res.I - I_ed))
            scale = max(np.max(I_ed), 1e-12)
            print(f"  k = {n}pi/{args.L + 1}: max|I-I_ED| = {absdev:.3e} "
                  f"({absdev / scale:.2e} rel. to peak {scale:.4f}) | "
                  f"m0: {res.meta['m0_exact']:.8f} vs {sr_ed['m0']:.8f} | "
                  f"chi = {int(np.max(res.chi))} | {dt:.1f}s")
            report["rows"].append({
                "beta": beta, "k_index": n, "k": k,
                "max_abs_dev": float(absdev), "rel_dev": float(absdev / scale),
                "peak": float(scale),
                "m0_mps": float(res.meta["m0_exact"]), "m0_ed": float(sr_ed["m0"]),
                "m1_mps": float(res.meta["m1_exact"]), "m1_ed": float(sr_ed["m1"]),
                "var_direct_gap": float(np.max(res.error_estimate)),
                "chi": int(np.max(res.chi)), "time_s": dt,
                "omegas": omegas.tolist(), "I_mps": res.I.tolist(),
                "I_ed": I_ed.tolist(),
            })
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
        print(f"\n# wrote {args.out}")
    worst = max((r["max_abs_dev"] for r in report["rows"]), default=0.0)
    worst_rel = max((r["rel_dev"] for r in report["rows"]), default=0.0)
    print(f"\n# WORST deviation over all (beta, k): {worst:.3e} absolute, "
          f"{worst_rel:.3e} relative to peak height")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="heisenberg", choices=sorted(MODELS))
    p.add_argument("--L", type=int, default=10)
    p.add_argument("--betas", type=float, nargs="+", default=[0.5, 2.0])
    p.add_argument("--k-indices", type=int, nargs="+", default=None)
    p.add_argument("--eta", type=float, default=0.2)
    p.add_argument("--wmin", type=float, default=-2.0)
    p.add_argument("--wmax", type=float, default=4.0)
    p.add_argument("--nw", type=int, default=31)
    p.add_argument("--op", default="Sz")
    p.add_argument("--mode", default="diff", choices=["diff", "both"])
    p.add_argument("--evolution", default="tebd", choices=["tebd", "tdvp"])
    p.add_argument("--dbeta", type=float, default=0.02)
    p.add_argument("--chi-thermal", type=int, default=256)
    p.add_argument("--chi-cv", type=int, default=128)
    p.add_argument("--cutoff", type=float, default=1e-12)
    p.add_argument("--solver", default="ddmrg", choices=["ddmrg", "krylov"])
    p.add_argument("--sweeps", type=int, default=8)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--out", default="")
    args = p.parse_args()
    if args.k_indices is None:
        args.k_indices = [max(1, args.L // 4), args.L // 2, args.L]
    run(args)


if __name__ == "__main__":
    main()
