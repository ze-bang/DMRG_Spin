#!/usr/bin/env python3
r"""How the spectral function converges with the correction-vector bond dimension.

Truncation error is not observable from a single run (see
``SpectralResult.stationarity_residual``), so this script measures it directly:
it runs the same frequencies at several :math:`\chi` and compares to exact
diagonalisation, for both solvers.

The two solvers behave differently on purpose.  ``ddmrg`` minimises
Jeckelmann's functional, so it returns a *lower bound* that rises monotonically
with :math:`\chi`.  ``krylov`` solves for the complex correction vector and is
not variational, so it can sit closer at small :math:`\chi` -- and the pair
brackets the answer.

    python benchmarks/benchmark_chi_convergence.py --L 8 --chis 16 32 64 256
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddmrg_ft import EDReference, HeisenbergChain, ThermalDDMRG, momentum_operator_dense


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--L", type=int, default=8)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--eta", type=float, default=0.25)
    p.add_argument("--chis", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    p.add_argument("--nw", type=int, default=13)
    p.add_argument("--wmin", type=float, default=-1.0)
    p.add_argument("--wmax", type=float, default=3.5)
    p.add_argument("--n-jobs", type=int, default=6)
    p.add_argument("--out", default="")
    args = p.parse_args()

    model = HeisenbergChain(args.L, boundary="open")
    k = np.pi * (args.L // 2) / (args.L + 1)
    omegas = np.linspace(args.wmin, args.wmax, args.nw)

    ed = EDReference(model)
    I_ed = ed.spectral(momentum_operator_dense(model, "Sz", k), args.beta, omegas, args.eta)

    run = ThermalDDMRG(model, verbose=True)
    run.thermalize([args.beta], dbeta=0.02, chi_max=256, cutoff=1e-13)

    print(f"\n{'solver':>8} {'chi':>5} {'max|I-ED|':>12} {'signed peak dev':>16} "
          f"{'time/omega':>11}")
    rows = []

    def dump():
        """Write after every row, so a long run is usable even if interrupted."""
        if args.out:
            Path(args.out).write_text(json.dumps(
                {"L": args.L, "beta": args.beta, "eta": args.eta, "k": k,
                 "omegas": omegas.tolist(), "I_ed": I_ed.tolist(), "rows": rows},
                indent=1))

    for solver in ("ddmrg", "krylov"):
        for chi in args.chis:
            t0 = time.time()
            res = run.spectrum(args.beta, omegas, args.eta, momentum=k, chi_max=chi,
                               solver=solver, n_jobs=args.n_jobs, n_sweeps=6)
            dt = (time.time() - t0) / len(omegas)
            dev = np.max(np.abs(res.I - I_ed))
            j = int(np.argmax(I_ed))
            print(f"{solver:>8} {chi:5d} {dev:12.3e} {res.I[j] - I_ed[j]:16.3e} "
                  f"{dt:10.2f}s")
            rows.append({"solver": solver, "chi": chi, "max_dev": float(dev),
                         "peak_dev": float(res.I[j] - I_ed[j]), "time_per_omega": dt,
                         "I": res.I.tolist()})
            dump()
    print("\nA negative signed deviation for 'ddmrg' is expected: the variational "
          "estimate approaches the exact value from below.")
    dump()
    if args.out:
        print("wrote", args.out)


if __name__ == "__main__":
    main()
