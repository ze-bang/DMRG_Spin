"""Tier 2: DMRG against exact diagonalization (ED) from QED_Spin (https://github.com/ze-bang/QED_Spin) on systems
too large for the built-in ED: the triangular J1-J2 XXZ model (J2 = 0.125) on the 24-site YC4 cylinder at
Delta = 0.5 and 1, and the open Heisenberg chain at L = 24. Quantities: E0 in S^z = 0, E0 in S^z = 1 (the S = 1 gap
at Delta = 1), and the ground state's <S^z_i S^z_j> (every S^zz(q) follows from it).

  python -m dmrg_suite.tier2 dmrg --out DIR      # DMRG side (TeNPy and block2), in this package's environment
  python -m dmrg_suite.tier2 ed --out DIR        # ED side: in an environment with QED_Spin (import name qed) and
                                                 # this source tree on PYTHONPATH
  python -m dmrg_suite.tier2 compare --dmrg DIR --ed DIR --out FILE
Bars: energies and gaps 1e-9 (absolute), correlations 1e-6. DMRG uses chi 2048 (U(1)) and 1024 multiplets (SU(2))
with solver_tol 1e-12; ED-sized smoke stand-ins (12 sites, same names) with DMRG_SUITE_TIER2_SMALL=1.
``--only NAME ...`` (each step) runs the named rows only; it may also name the optional row ``chain_24_J2`` (the open
J1-J2 chain, J2 = 0.25), which the default set leaves out.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from . import _removed
from . import lattice as L
from . import model as M


# Names removed in 2.0.0, refused with what to use instead (dmrg_suite/_removed.py).
_REMOVED = {"OPTIONAL": "the optional row's name, chain_24_J2, given with --only"}


def __getattr__(name):
    _removed.refuse_name(__name__, name, _REMOVED)


def specs(only=None):
    if os.environ.get("DMRG_SUITE_TIER2_SMALL"):    # smoke mode: 12-site stand-ins, same names
        out = {f"tri_yc4_24_D{D}": M.j_xxz(L.triangular(3, 4, "cylinder"), (1.0, 0.125), D) for D in (0.5, 1.0)}
        out["chain_24"] = M.j_xxz(L.chain(12), (1.0,), 1.0)
        nc = 12
    else:
        out = {f"tri_yc4_24_D{D}": M.j_xxz(L.triangular(6, 4, "cylinder"), (1.0, 0.125), D) for D in (0.5, 1.0)}
        out["chain_24"] = M.j_xxz(L.chain(24), (1.0,), 1.0)
        nc = 24
    if not only:
        return out
    out["chain_24_J2"] = M.j_xxz(L.chain(nc), (1.0, 0.25), 1.0)
    unknown = [n for n in only if n not in out]
    if unknown:
        raise ValueError(f"unknown tier-2 rows {unknown}; have {sorted(out)}")
    return {n: out[n] for n in only}


def run_dmrg(outdir, threads, only=None):
    from . import run
    from .backends import chi_ramp
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, spec in specs(only).items():
        rec = {"model": name, "model_hash": spec.hash(), "runs": []}
        # chi: on the 24-site YC4 at Delta = 1, TeNPy at chi 1024 sits 8.5e-10 above block2 U(1) at 2048, too close
        # to the 1e-9 bar; at 2048 both are within ~1e-11 of each other and of SU(2) at 1024.
        pairs = [("tenpy", "U1:Sz", 2048), ("block2", "U1:Sz", 2048)]
        if "SU2" in spec.symmetry:
            pairs.append(("block2", "SU2", 1024))
        for be, sym, chi in pairs:
            for sector in (0, 2):
                sch = chi_ramp(chi, chi0=64, final_sweeps=4, solver_tol=1e-12)
                meas = ["SzSz"] if (be == "tenpy" and sector == 0) else []
                t0 = time.time()
                gs, obs, prov = run.ground_state(spec, be, sch, symmetry=sym, sector=sector, measure=meas,
                                                 threads=threads, out=outdir / f"{name}_{be}_{sym}_s{sector}.h5")
                r = {"backend": be, "symmetry": sym, "sector": sector, "chi": chi, "E": gs.energy,
                     "last_dw": gs.sweeps[-1]["max_discarded_weight"],
                     "dE_last_two_sweeps": gs.sweeps[-1]["energy"] - gs.sweeps[-2]["energy"],
                     "wall_s": time.time() - t0, "suite_commit": prov["suite_commit_short"]}
                if meas:
                    r["SzSz"] = obs["SzSz"].tolist()
                rec["runs"].append(r)
                print(json.dumps({k: v for k, v in r.items() if k != "SzSz"}), flush=True)
        (outdir / f"{name}.dmrg.json").write_text(json.dumps(rec))


def run_ed(outdir, only=None):
    import qed
    from qed.input import HamiltonianBuilder, Op
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    opmap = {"Sz": Op.Sz, "Sp": Op.Sp, "Sm": Op.Sm}
    for name, spec in specs(only).items():
        terms, const = M.canonical_terms(spec)
        assert abs(const) == 0
        b = HamiltonianBuilder(spec.N)
        for c, ops in terms:
            assert len(ops) == 2
            (o1, s1), (o2, s2) = ops
            b.add_two_body(opmap[o1], s1, opmap[o2], s2, c)
        H = b.to_operator()
        t0 = time.time()
        r = qed.eigs(H, per_block=1)
        n0 = spec.N // 2
        E = {}
        for lev in r.levels:
            E.setdefault(int(lev.n_up), []).append(float(lev.energy))
        rg = qed.eigs(H, 1, vectors=True)
        g = rg.levels[0]
        v = np.asarray(rg.vectors()[0])
        p = np.abs(v) ** 2
        zz = np.zeros((spec.N, spec.N))
        chunk = 1 << 20
        for a in range(0, len(p), chunk):
            idx = np.arange(a, min(a + chunk, len(p)), dtype=np.int64)
            s = np.stack([((idx >> i) & 1) - 0.5 for i in range(spec.N)]).astype(np.float64)   # set bit = up
            zz += (s * p[a:a + len(idx)]) @ s.T
        rec = {"model": name, "model_hash": spec.hash(), "E_sz0": min(E[n0]), "E_sz1": min(E[n0 + 1]),
               "gs_energy": float(g.energy), "gs_n_up": int(g.n_up), "gs_multiplicity": int(g.multiplicity),
               "SzSz": zz.tolist(), "wall_s": time.time() - t0,
               "qed_version": qed.__version__, "qed_core": qed._core.__file__}
        (outdir / f"{name}.ed.json").write_text(json.dumps(rec))
        print(json.dumps({k: v for k, v in rec.items() if k != "SzSz"}), flush=True)


def compare(dmrg_dir, ed_dir, out, only=None):
    rows, ok = [], True
    sp = specs(only)
    for name in sp:
        d = json.loads((Path(dmrg_dir) / f"{name}.dmrg.json").read_text())
        e = json.loads((Path(ed_dir) / f"{name}.ed.json").read_text())
        assert d["model_hash"] == e["model_hash"], name
        Eref = {0: e["E_sz0"], 2: e["E_sz1"]}
        for r in d["runs"]:
            dE = r["E"] - Eref[r["sector"]]
            row = {"model": name, "backend": r["backend"], "symmetry": r["symmetry"], "sector": r["sector"],
                   "chi": r["chi"], "E": r["E"], "E_ed": Eref[r["sector"]], "dE": dE, "pass_E": abs(dE) < 1e-9}
            if "SzSz" in r:
                if e["gs_multiplicity"] == 1 and e["gs_n_up"] == sp[name].N // 2:
                    dz = float(np.max(np.abs(np.array(r["SzSz"]) - np.array(e["SzSz"]))))
                    row.update(max_dSzSz=dz, pass_SzSz=dz < 1e-6)
                else:
                    row.update(max_dSzSz=None, pass_SzSz=None, note="ED ground level degenerate or not S^z = 0")
            ok &= row["pass_E"] and row.get("pass_SzSz", True) in (True, None)
            rows.append(row)
        gaps = {(r["backend"], r["symmetry"]): None for r in d["runs"]}
        for key in gaps:
            Es = {r["sector"]: r["E"] for r in d["runs"] if (r["backend"], r["symmetry"]) == key}
            dg = (Es[2] - Es[0]) - (e["E_sz1"] - e["E_sz0"])
            rows.append({"model": name, "backend": key[0], "symmetry": key[1], "gap": Es[2] - Es[0],
                         "gap_ed": e["E_sz1"] - e["E_sz0"], "dgap": dg, "pass_gap": abs(dg) < 2e-9})
            ok &= abs(dg) < 2e-9
    Path(out).write_text(json.dumps({"pass": bool(ok), "rows": rows}, indent=1))
    print(json.dumps({"pass": bool(ok)}))
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["dmrg", "ed", "compare"])
    p.add_argument("--out", required=True)
    p.add_argument("--dmrg")
    p.add_argument("--ed")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    if a.what == "dmrg":
        run_dmrg(a.out, a.threads, a.only)
    elif a.what == "ed":
        run_ed(a.out, a.only)
    else:
        raise SystemExit(0 if compare(a.dmrg, a.ed, a.out, a.only) else 1)
