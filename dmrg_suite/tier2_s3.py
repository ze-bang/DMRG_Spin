"""Tier 2, excited states, structure factors and truncation analysis, against exact diagonalization (ED) from
QED_Spin (https://github.com/ze-bang/QED_Spin):

- triangular J1-J2 XXZ (J2 = 0.125) on the 24-site YC4 cylinder at Delta = 0.5 and 1: the lowest three levels of
  S^z = 0 and the lowest two of S^z = 1 by the excited-state path (TeNPy and block2 U(1)), the lowest three S = 0
  and two S = 1 levels at Delta = 1 (block2 SU(2)), the gaps between them, and S^zz(q) on the cluster momenta;
- BFG kagome (pair form, J = 1) on the 18-site (2 x 3 cells) and the 24-site (2 x 4 cells) open cylinder at
  Delta = 1.5 and 4: the lowest two levels of S^z = 0 and of S^z = 1 (TeNPy and block2 U(1)), at the chi that makes
  the state exact (2^(N/2): 512 and 4096; at 2048 the 24-site middle bond truncates, 1e-7 on both engines), with two sweeps per ramp stage and the mixer on for the first 4 final sweeps; 32 final sweeps
  on 18 sites, 8 on 24 (with one mixer sweep at the final chi TeNPy stayed 1.5e-5 above ED at 18 sites, Delta = 4,
  S^z = 1, still moving by that much per sweep; with 8 final sweeps 2.3e-7 above, moving 2.7e-7 per sweep; the in-sector gap there is 1.8e-3. The 24-site rows had settled to 5e-12 per sweep
  at 8, and each of their sweeps costs about a minute, so they keep 8);
- truncation analysis on cases with a known answer: the same cylinders at low chi, where the extrapolated energy's
  error bar must cover the ED value unless the analysis flags the run unsettled (``truncation``: a stage still moving
  between sweeps); the BFG rows also with 10 sweeps per stage ("trunc10"), to see whether they settle.

  python -m dmrg_suite.tier2_s3 dmrg --out FILE.jsonl [--only NAME ...]   # DMRG side, one JSON line per row
  python -m dmrg_suite.tier2_s3 ed --out FILE.jsonl                        # ED side, with QED_Spin installed
  python -m dmrg_suite.tier2_s3 compare --dmrg FILE.jsonl [...] --ed FILE.jsonl --out FILE.json
Bars (set before the runs): energies 1e-9, gaps 2e-9 (absolute); S^zz(q) 1e-6; truncation: |E0 - E_ed| <= error
(a row whose analysis says ``settled`` False passes as "flagged": the tool did not vouch for that bar).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from . import lattice as L
from . import model as M

N_ED = 16          # levels per S^z sector from ED (enough to separate the S = 0 and S = 1 levels below the third)


def lattices():
    return {"tri_yc4_24": L.triangular(6, 4, "cylinder"), "bfg_kag_18": L.kagome(2, 3, "cylinder"),
            "bfg_kag_24": L.kagome(2, 4, "cylinder")}


def specs():
    lat = lattices()
    out = {f"tri_yc4_24_D{D}": M.j_xxz(lat["tri_yc4_24"], (1.0, 0.125), D) for D in (0.5, 1.0)}
    for n in (18, 24):
        for D in (1.5, 4.0):
            out[f"bfg_kag_{n}_D{D}"] = M.bfg_kagome(lat[f"bfg_kag_{n}"], J=1.0, Delta=D)
    return out


def lattice_of(name):
    return lattices()["tri_yc4_24" if name.startswith("tri") else name.rsplit("_D", 1)[0]]


# (row, model, backend, symmetry, sector, n_states, chi); "exc" rows run the excited-state path at converged chi
def rows():
    out = []
    for D in (0.5, 1.0):
        m = f"tri_yc4_24_D{D}"
        for be in ("tenpy", "block2"):
            out += [("exc", m, be, "U1:Sz", 0, 3, 2048), ("exc", m, be, "U1:Sz", 2, 2, 2048)]
        if D == 1.0:
            out += [("exc", m, "block2", "SU2", 0, 3, 1024), ("exc", m, "block2", "SU2", 2, 2, 1024)]
    for n, chi in ((18, 512), (24, 4096)):
        for D in (1.5, 4.0):
            m = f"bfg_kag_{n}_D{D}"
            for be in ("tenpy", "block2"):
                out += [("exc", m, be, "U1:Sz", 0, 2, chi), ("exc", m, be, "U1:Sz", 2, 2, chi)]
    # truncation analysis at low chi (known answer: ED)
    tri = [64, 96, 128, 192, 256, 384]
    for D in (0.5, 1.0):
        out += [("trunc", f"tri_yc4_24_D{D}", be, "U1:Sz", 0, tri) for be in ("tenpy", "block2")]
    out += [("trunc", "tri_yc4_24_D1.0", "block2", "SU2", 0, [32, 48, 64, 96, 128, 192])]
    out += [(kind, f"bfg_kag_24_D{D}", be, "U1:Sz", 0, [64, 96, 128, 192, 256, 384])
            for kind in ("trunc", "trunc10") for D in (1.5, 4.0) for be in ("tenpy", "block2")]
    return out


BFG_FINAL_SWEEPS = {"bfg_kag_18": 32, "bfg_kag_24": 8}


def exc_schedule(model, chi):
    """The excited-state rows' schedule. BFG: two sweeps per ramp stage (mixer on), then ``BFG_FINAL_SWEEPS`` at
    ``chi`` with the mixer on for the first 4 (glassy at Delta = 4: TeNPy's S^z = 1 ground level on 18 sites still
    moved by 2.7e-7 per sweep after 8 final sweeps)."""
    import dataclasses
    from .backends import chi_ramp
    if not model.startswith("bfg_"):
        return chi_ramp(chi, chi0=64, final_sweeps=4, solver_tol=1e-12, seed=1)
    final = BFG_FINAL_SWEEPS[model.rsplit("_D", 1)[0]]
    sch = chi_ramp(chi, chi0=64, final_sweeps=final, sweeps_per_stage=2, solver_tol=1e-12, seed=1)
    return dataclasses.replace(sch, mixer_sweeps=len(sch.chi) - final + 4)


def row_name(r):
    kind, m, be, sym, sec = r[:5]
    return f"{kind}:{m}:{be}:{sym}:s{sec}"


def run_dmrg(out, threads, only=None):
    from . import run
    from . import observables as O
    from . import truncation as T
    from .backends import get_backend
    sp = specs()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for r in rows():
        name = row_name(r)
        if only and not any(re.search(o, name) for o in only):
            continue
        kind, m, be, sym, sec = r[:5]
        spec = sp[m]
        t0 = time.time()
        rec = {"row": name, "kind": kind, "model": m, "model_hash": spec.hash(), "backend": be, "symmetry": sym,
               "sector": sec}
        try:
            if kind == "exc":
                n, chi = r[5], r[6]
                sch = exc_schedule(m, chi)
                states, prov = run.excited(spec, be, sch, symmetry=sym, sector=sec, n_states=n, threads=threads)
                rec.update(chi=chi, E=[g.energy for g in states], overlaps=[g.extra.get("overlaps") for g in states],
                           last_dw=[g.sweeps[-1]["max_discarded_weight"] for g in states],
                           dE_last_sweep=[g.sweeps[-1]["energy"] - g.sweeps[-2]["energy"] for g in states],
                           E_last_sweeps=[[w["energy"] for w in g.sweeps[-6:]] for g in states],
                           n_sweeps=len(sch.chi), mixer_sweeps=sch.mixer_sweeps,
                           ortho_dropped=[g.extra.get("ortho_dropped") for g in states],
                           suite_commit=prov["suite_commit_short"])
                if be == "tenpy" and sec == 0 and m.startswith("tri"):
                    zz = np.asarray(get_backend("tenpy").measure(states[0], ["SzSz"])["SzSz"])
                    lat = lattice_of(m)
                    qs = L.cluster_momenta(lat)
                    rec["SzSz"] = zz.tolist()
                    rec["Sq"] = {"labels": [list(k) for k, _ in qs],
                                 "values": O.structure_factor(lat.positions, zz, [q for _, q in qs]).tolist()}
            else:
                chis = r[5]
                sch = T.trunc_ramp(chis, sweeps_per_stage=10 if kind == "trunc10" else 4, mixer_stages=1,
                                   solver_tol=1e-12, seed=1)
                gs, _, prov = run.ground_state(spec, be, sch, symmetry=sym, sector=sec, threads=threads,
                                               truncation={})
                tr = gs.extra["truncation"]
                rec.update(chis=chis, E_best=gs.energy, E0=tr["E0"], error=tr["error"], spread=tr["spread"],
                           distance=tr["distance"], monotone=tr["monotone"], n_used=tr["n_used"],
                           dropped=tr.get("dropped"), settled=tr["settled"], unsettled=tr["unsettled"],
                           settle_ratios=tr["settle_ratios"], sweeps_per_stage=sch.chi.count(chis[0]),
                           stages=[(p["chi"], p["w"], p["E"], p["dE_last"]) for p in tr["stages"]],
                           suite_commit=prov["suite_commit_short"])
        except Exception as err:      # one failed row must not lose the others
            rec["error_raised"] = repr(err)
        rec["wall_s"] = time.time() - t0
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k not in ("SzSz", "Sq", "stages")}), flush=True)


def run_ed(out, only=None):
    import qed
    from qed.input import HamiltonianBuilder, Op
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    opmap = {"Sz": Op.Sz, "Sp": Op.Sp, "Sm": Op.Sm}
    for name, spec in specs().items():
        if only and not any(re.search(o, name) for o in only):
            continue
        terms, const = M.canonical_terms(spec)
        assert abs(const) == 0
        b = HamiltonianBuilder(spec.N)
        for c, ops in terms:
            assert len(ops) == 2 and abs(np.imag(c)) == 0
            (o1, s1), (o2, s2) = ops
            b.add_two_body(opmap[o1], s1, opmap[o2], s2, float(np.real(c)))
        H = b.to_operator()
        t0 = time.time()
        n0 = spec.N // 2
        levels = {}
        for dn in (0, 1, 2):          # 2 S^z = 0, 2, 4: each sector alone (no flip, no time-reversal folding)
            sym = qed.Symmetry(sz=n0 + dn, spin_flip="off", time_reversal="off")
            r = qed.eigs(H, N_ED, sym=sym)
            assert all(int(lv.mirror) == 1 for lv in r.levels)
            levels[str(2 * dn)] = [float(e) for e in r.energies[:N_ED]]
        rec = {"model": name, "model_hash": spec.hash(), "N": spec.N, "levels": levels,
               "qed_version": qed.__version__, "qed_core": qed._core.__file__}
        if name.startswith("tri"):
            rg = qed.eigs(H, 1, vectors=True, sym=qed.Symmetry(sz=n0, spin_flip="off", time_reversal="off"))
            g = rg.levels[0]
            rec["gs_multiplicity"] = int(g.multiplicity)
            v = np.asarray(rg.vectors()[0])
            p = np.abs(v) ** 2
            zz = np.zeros((spec.N, spec.N))
            chunk = 1 << 20
            for a in range(0, len(p), chunk):
                idx = np.arange(a, min(a + chunk, len(p)), dtype=np.int64)
                s = np.stack([((idx >> i) & 1) - 0.5 for i in range(spec.N)]).astype(np.float64)   # set bit = up
                zz += (s * p[a:a + len(idx)]) @ s.T
            rec["SzSz"] = zz.tolist()
            rec["SzSz_norm"] = float(p.sum())
        rec["wall_s"] = time.time() - t0
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k != "SzSz"}), flush=True)


def multiset_minus(a, b, tol=1e-8):
    """Levels of a not matched (within tol) by a level of b, each match used once; and the largest b (levels of a
    above it cannot be told apart)."""
    b = list(b)
    out = []
    for e in a:
        j = next((k for k, f in enumerate(b) if abs(f - e) < tol), None)
        if j is None:
            out.append(e)
        else:
            b.pop(j)
    return out


def ed_reference(e, symmetry, sector, n):
    lv = e["levels"]
    if symmetry == "U1:Sz":
        ref = lv[str(sector)][:n]
        ok = len(ref) == n
    else:      # SU(2): the S = sector/2 levels are those of 2S^z = sector not repeated in 2S^z = sector + 2
        upper = lv[str(sector + 2)]
        cand = [x for x in multiset_minus(lv[str(sector)], upper) if x < max(upper)]
        ref = cand[:n]
        ok = len(ref) == n
    return ref, ok


def compare(dmrg_files, ed_file, out, partial=False):
    ed = {}
    for line in open(ed_file):
        d = json.loads(line)
        ed[d["model"]] = d
    sp = specs()
    res, ok = [], True
    recs = [json.loads(line) for f in dmrg_files for line in open(f)]
    for r in recs:
        e = ed[r["model"]]
        row = {"row": r["row"]}
        if "error_raised" in r:
            row.update(pass_=False, note=r["error_raised"])
            ok = False
            res.append(row)
            continue
        assert r["model_hash"] == e["model_hash"] == sp[r["model"]].hash(), r["row"]
        if r["kind"] == "exc":
            n = len(r["E"])
            ref, have = ed_reference(e, r["symmetry"], r["sector"], n)
            if not have:
                row.update(pass_=False, note="ED did not resolve enough levels of this sector")
                ok = False
                res.append(row)
                continue
            dE = [a - b for a, b in zip(r["E"], ref)]
            row.update(E=r["E"], E_ed=ref, dE=dE, max_dE=max(abs(x) for x in dE), pass_E=max(abs(x) for x in dE) < 1e-9,
                       max_overlap=max([max(o or [0.0]) for o in r["overlaps"]]))
            gaps = [a - r["E"][0] for a in r["E"][1:]]
            gref = [a - ref[0] for a in ref[1:]]
            row.update(gaps=gaps, gaps_ed=gref, max_dgap=max([abs(a - b) for a, b in zip(gaps, gref)], default=0.0))
            row["pass_gap"] = row["max_dgap"] < 2e-9
            good = row["pass_E"] and row["pass_gap"]
            if "Sq" in r:
                if e.get("gs_multiplicity") == 1:
                    lat = lattice_of(r["model"])
                    from . import observables as O
                    qs = [q for _, q in L.cluster_momenta(lat)]
                    Sq_ed = O.structure_factor(lat.positions, np.array(e["SzSz"]), qs)
                    dz = float(np.max(np.abs(np.array(r["Sq"]["values"]) - Sq_ed)))
                    row.update(max_dSq=dz, pass_Sq=dz < 1e-6, Sq=r["Sq"]["values"], Sq_ed=Sq_ed.tolist(),
                               Sq_labels=r["Sq"]["labels"])
                    good &= dz < 1e-6
                else:
                    row.update(max_dSq=None, note="ED ground level degenerate: S(q) not compared")
            row["pass_"] = bool(good)
        else:
            Eed = e["levels"][str(r["sector"])][0] if r["symmetry"] == "U1:Sz" else \
                ed_reference(e, "SU2", r["sector"], 1)[0][0]
            miss = abs(r["E0"] - Eed)
            covers, settled = bool(miss <= r["error"]), bool(r.get("settled", True))
            row.update(E_ed=Eed, E_best=r["E_best"], E0=r["E0"], error=r["error"], miss=miss,
                       best_minus_ed=r["E_best"] - Eed, monotone=r["monotone"], n_used=r["n_used"],
                       covers=covers, settled=settled, unsettled=r.get("unsettled"),
                       verdict="covered" if covers else ("flagged unsettled" if not settled else "MISSED (settled)"),
                       pass_=covers or not settled)
        ok &= row["pass_"]
        res.append(row)
    # gaps between sectors from the ground levels (S = 1 gap: E0(S^z = 1) - E0(S^z = 0)) per backend and symmetry
    by = {}
    for r in recs:
        if r.get("kind") == "exc" and "E" in r:
            by.setdefault((r["model"], r["backend"], r["symmetry"]), {})[r["sector"]] = r["E"][0]
    for (m, be, sym), Es in sorted(by.items()):
        if 0 in Es and 2 in Es:
            e = ed[m]
            r0 = ed_reference(e, sym, 0, 1)[0][0]
            r2 = ed_reference(e, sym, 2, 1)[0][0]
            dg = (Es[2] - Es[0]) - (r2 - r0)
            res.append({"row": f"sector_gap:{m}:{be}:{sym}", "gap": Es[2] - Es[0], "gap_ed": r2 - r0, "dgap": dg,
                        "pass_": abs(dg) < 2e-9})
            ok &= abs(dg) < 2e-9
    present = {r["row"] for r in recs}
    missing = [row_name(r) for r in rows() if row_name(r) not in present]
    if missing and not partial:
        res += [{"row": m, "pass_": False, "note": "no record (the job did not reach this row)"} for m in missing]
        ok = False
    Path(out).write_text(json.dumps({"pass": bool(ok), "n_rows": len(res),
                                     "n_failed": sum(not r["pass_"] for r in res), "rows": res}, indent=1))
    print(json.dumps({"pass": bool(ok), "n_rows": len(res), "failed": [r["row"] for r in res if not r["pass_"]]}))
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["dmrg", "ed", "compare", "list"])
    p.add_argument("--out")
    p.add_argument("--dmrg", nargs="*")
    p.add_argument("--ed")
    p.add_argument("--only", nargs="*")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--partial", action="store_true", help="compare: do not fail rows without a record")
    a = p.parse_args()
    if a.what == "list":
        print("\n".join(row_name(r) for r in rows()))
    elif a.what == "dmrg":
        run_dmrg(a.out, a.threads, a.only)
    elif a.what == "ed":
        run_ed(a.out, a.only)
    else:
        raise SystemExit(0 if compare(a.dmrg, a.ed, a.out, a.partial) else 1)
