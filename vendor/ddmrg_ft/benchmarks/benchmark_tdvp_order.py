#!/usr/bin/env python3
r"""Measure the convergence order of imaginary-time evolution, and the warm-up fix.

Two-site TDVP is exact per step once the variational manifold is complete, but
started from a product state it can only grow each bond by a factor :math:`d`
per sweep.  A nearest-neighbour Hamiltonian keeps up; a long-ranged one -- which
is what any 2D lattice becomes on the MPS path -- does not, and the weight it
cannot represent is :math:`O(\delta\tau)`.  That one-off error drags the whole
run from second order down to first, and neither ``chi_max`` nor ``cutoff``
repairs it.

This script measures all of that and writes it to JSON:

* local one-step error against dense ``expm``, for a nearest-neighbour chain, a
  long-range chain, and a *warm* start where the manifold is already complete;
* global error against ED as a function of the step size, with and without the
  Taylor warm-up;
* the same comparison on a triangular cylinder;
* MPO widths per cluster, which decide whether the variational solver is usable.

    python benchmarks/benchmark_tdvp_order.py --out tdvp_order.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddmrg_ft import EDReference, SpinHalfSite, ThermalDDMRG
from ddmrg_ft.algorithms.tebd import tdvp_imaginary_time
from ddmrg_ft.benchmark.ed_sectors import SectorEDReference
from ddmrg_ft.models.lattice_models import TriangularJ1J2, shell_coordination
from ddmrg_ft.models.spin_chain import SpinChain, _neighbour_terms


def j1j2_chain(L: int, J2: float) -> SpinChain:
    site = SpinHalfSite("Sz")
    terms = _neighbour_terms([(i, i + 1) for i in range(L - 1)], 1.0, 1.0)
    if J2:
        terms = terms + _neighbour_terms([(i, i + 2) for i in range(L - 2)], J2, J2)
    return SpinChain(L, [site] * L, terms, name=f"J1J2chain(J2={J2})")


def local_error_scan(dts, L=6, J2=0.0, warm=False):
    """One-step error against a dense matrix exponential, manifold complete."""
    m = j1j2_chain(L, J2)
    pm = m.purify("diff")
    HP = pm.H_P.to_dense().real
    chi = 4 ** (L // 2)                      # exact bond dimension: no truncation
    start = pm.infinite_temperature_state()
    if warm:
        start, _ = tdvp_imaginary_time(start, pm.H_P, tau=0.4, dtau=0.005,
                                       chi_max=chi, cutoff=0.0, normalize=False,
                                       warmup_steps=0)
    v0 = start.to_dense()
    out = []
    for dt in dts:
        psi = start.copy()
        psi, _ = tdvp_imaginary_time(psi, pm.H_P, tau=dt, dtau=dt, chi_max=chi,
                                     cutoff=0.0, normalize=False, warmup_steps=0)
        a, b = psi.to_dense(), expm(-dt * HP) @ v0
        out.append(float(np.linalg.norm(a - b) / np.linalg.norm(b)))
    return out


def global_error_scan(model, beta, dbetas, chi_max, warmup_steps, ed_energy):
    pm = model.purify("diff")
    out = []
    for db in dbetas:
        psi = pm.infinite_temperature_state()
        t0 = time.time()
        psi, _ = tdvp_imaginary_time(psi, pm.H_P, tau=beta / 2, dtau=db,
                                     chi_max=chi_max, cutoff=1e-13,
                                     warmup_steps=warmup_steps)
        psi.canonical_form(chi_max=chi_max, cutoff=1e-13)
        psi.norm = 1.0
        e = float(pm.H_P.expectation_value(psi).real)
        out.append({"dbeta": db, "energy": e, "dev": abs(e - ed_energy),
                    "chi": psi.max_chi, "time_s": time.time() - t0})
        print(f"    dbeta={db:.3f} dev={abs(e - ed_energy):.3e} "
              f"chi={psi.max_chi}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="tdvp_order.json")
    p.add_argument("--skip-2d", action="store_true")
    args = p.parse_args()

    rep = {}
    dts = [0.2, 0.1, 0.05, 0.025]
    rep["local"] = {"dts": dts}
    print("# local one-step error (manifold complete, no truncation)", flush=True)
    for tag, kw in (("nearest-neighbour", dict(J2=0.0)),
                    ("long-range (J2=0.5)", dict(J2=0.5)),
                    ("long-range, warm start", dict(J2=0.5, warm=True))):
        rep["local"][tag] = local_error_scan(dts, **kw)
        print(f"  {tag:24s} " + "  ".join(f"{e:.2e}" for e in rep["local"][tag]),
              flush=True)

    print("\n# global error vs step size, L=8 J1-J2 chain", flush=True)
    m = j1j2_chain(8, 0.5)
    ed = EDReference(m)
    E = float(np.sum(ed.weights(1.0) * ed.E))
    rep["chain"] = {"L": 8, "beta": 1.0, "J2": 0.5, "ed_energy": E}
    dbs = [0.08, 0.04, 0.02]
    for w in (0, 4):
        print(f"  warmup_steps={w}", flush=True)
        rep["chain"][f"warmup{w}"] = global_error_scan(m, 1.0, dbs, 256, w, E)

    print("\n# MPO widths per cluster", flush=True)
    rep["clusters"] = []
    for Lx, Ly, bc in [(3, 3, "periodic"), (3, 4, "periodic"), (4, 3, "cylinder"),
                       (4, 4, "cylinder"), (4, 4, "periodic")]:
        mm = TriangularJ1J2(Lx, Ly, J1=1.0, J2=0.125, bc=bc,
                            require_full_shells=False)
        pm = mm.purify("diff")
        row = {"Lx": Lx, "Ly": Ly, "bc": bc, "N": mm.L,
               "D_H": mm.H.max_bond, "D_L": pm.L_mpo.max_bond,
               "D_L2": pm.L_mpo.max_bond ** 2,
               "nn_coord": shell_coordination(mm.lattice, 1),
               "nnn_coord": shell_coordination(mm.lattice, 2),
               "max_range": mm.max_term_range}
        rep["clusters"].append(row)
        print(f"  {Lx}x{Ly} {bc:9s} N={mm.L:2d}  D(H)={row['D_H']:3d}  "
              f"D(L)={row['D_L']:3d}  NNN coord={row['nnn_coord']}", flush=True)

    if not args.skip_2d:
        print("\n# triangular 4x3 cylinder vs sector-resolved ED", flush=True)
        mm = TriangularJ1J2(4, 3, J1=1.0, J2=0.125, bc="cylinder",
                            require_full_shells=False)
        rep["triangular"] = {"Lx": 4, "Ly": 3, "bc": "cylinder", "J2": 0.125,
                             "rows": []}
        for beta in (0.5, 1.0):
            ref = SectorEDReference(mm).run([beta])
            E2 = float(ref["energy"][0])
            for w in (0, 4):
                r = global_error_scan(mm, beta, [0.05], 200, w, E2)[0]
                r.update({"beta": beta, "warmup": w, "ed_energy": E2})
                rep["triangular"]["rows"].append(r)
                print(f"  beta={beta} warmup={w}: dev={r['dev']:.2e}", flush=True)

    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(f"\n# wrote {args.out}")


if __name__ == "__main__":
    main()
