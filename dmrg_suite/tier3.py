"""Tier 3: published DMRG benchmarks, reproduced the way the papers made them (values, sources and
parameters in docs/literature_values.md):

- kagome Heisenberg (J = 1) on YC8 cylinders (circumference 8 bond lengths = 4 unit cells, 12 sites per column):
  the energy per site of the infinitely long cylinder, -0.43836(2) (Yan, Huse, White 2011, Table I) and
  -0.43838(5) (Depenbrock, McCulloch, Schollwoeck 2012, Table 1). Both from finite cylinders: energies extrapolated
  in the truncation error, the bulk energy per site by subtracting two lengths.
- triangular J1-J2 Heisenberg, J2 = 0.1, YC6, the lower-energy "odd" topological sector (a YC6 cylinder with one
  site taken off each end): -0.52096(1) per site (Zhu, White 2015), extrapolated in the truncation error and the
  length.

The suite runs block2 SU(2) on two or more lengths of each, extrapolates each length's energy in the discarded
weight (``truncation.extrapolate``), and takes e = (E(L2) - E(L1)) / (N2 - N1) with the error (err1 + err2) / (N2 - N1)
from the two longest lengths; every pair of consecutive lengths is reported too (``pairs``), so end effects that
survive the subtraction show as a drift with length. Pass: |e - e_pub| <= error + published error.
Kagome lengths: Lx = 5 and 10 columns gave e = -0.43807(2), 3e-4 above both published values, although the chi
dependence of that difference had flattened: the 5-column cylinder is too short for the
two ends not to feel each other, so Lx = 20 was added and the pass uses Lx = 10 and 20.

  python -m dmrg_suite.tier3 run --case NAME --out FILE.jsonl [--threads 16] [--hours 5]
  python -m dmrg_suite.tier3 compare --files FILE.jsonl ... --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import lattice as L
from . import model as M

PUBLISHED = {"kagome_yc8": [{"E": -0.43836, "err": 2e-5, "source": "Yan, Huse, White, arXiv:1011.6114, Table I"},
                            {"E": -0.43838, "err": 5e-5, "source": "Depenbrock, McCulloch, Schollwoeck, "
                                                                   "arXiv:1205.4858, Table 1"}],
             "tri_yc6_j2_0.1_odd": [{"E": -0.52096, "err": 1e-5, "source": "Zhu, White, arXiv:1502.04831, text "
                                                                              "after Fig. 2"}]}
CHIS = [256, 512, 768, 1024, 1536, 2048]         # SU(2) multiplets
MIXER_STAGES = 2
CASES = ("kag_yc8_L5", "kag_yc8_L10", "kag_yc8_L20", "tri_yc6_L8", "tri_yc6_L16")


def _settled(r):
    """The record's settle check; for records written before it existed, recomputed from the
    stored stages (chi, w, E, dE_last) without the mixer stages, after checking that the stored E0 is reproduced."""
    from . import truncation as T
    if r.get("settled") is not None:
        return r["settled"], r.get("unsettled"), False
    st = [{"chi": c, "w": w, "E": E, "dE_last": d} for c, w, E, d in r["stages"]][r.get("mixer_stages", MIXER_STAGES):]
    x = T.extrapolate(st)
    if x is None or abs(x["E0"] - r["E0"]) > 1e-9 * max(1.0, abs(r["E0"])):
        return None, None, True
    return x["settled"], x["unsettled"], True


def _pair(a, b):
    dN = b["N"] - a["N"]
    return {"cases": [a["case"], b["case"]], "N": [a["N"], b["N"]], "e_bulk": (b["E0"] - a["E0"]) / dN,
            "e_bulk_error": (a["error"] + b["error"]) / dN,
            "e_bulk_from_best_variational": (b["E_best"] - a["E_best"]) / dN}


def case_spec(name):
    """kag_yc8_L<Lx> or tri_yc6_L<Lx>: (benchmark, spec)."""
    kind, _, lx = name.rpartition("_L")
    Lx = int(lx)
    if kind == "kag_yc8":
        return "kagome_yc8", M.j_xxz(L.kagome(Lx, 4, "cylinder"), (1.0,), 1.0, name=f"kagome_heis_yc8_L{Lx}")
    if kind == "tri_yc6":
        full = M.j_xxz(L.triangular(Lx, 6, "cylinder"), (1.0, 0.1), 1.0, name=f"tri_j1j2_yc6_L{Lx}")
        return "tri_yc6_j2_0.1_odd", M.remove_sites(full, [0, full.N - 1], name=f"tri_j1j2_0.1_yc6_L{Lx}_odd")
    raise ValueError(f"unknown case {name!r}")


def run_case(name, out, threads, hours, chis=None):
    from . import run
    from . import truncation as T
    bench, spec = case_spec(name)
    chis = chis or CHIS
    sch = T.trunc_ramp(chis, sweeps_per_stage=4, mixer_stages=MIXER_STAGES, solver_tol=1e-9, seed=1,
                       stop_after_s=hours * 3600 if hours else None)
    t0 = time.time()
    gs, _, prov = run.ground_state(spec, "block2", sch, symmetry="SU2", sector=0, threads=threads, truncation={})
    tr = gs.extra["truncation"]
    rec = {"case": name, "benchmark": bench, "N": spec.N, "model_hash": spec.hash(), "E_best": gs.energy,
           "E0": tr.get("E0"), "error": tr.get("error"), "spread": tr.get("spread"), "distance": tr.get("distance"),
           "monotone": tr.get("monotone"), "n_used": tr.get("n_used"), "dropped": tr.get("dropped"),
           "settled": tr.get("settled"), "unsettled": tr.get("unsettled"), "settle_ratios": tr.get("settle_ratios"),
           "mixer_stages": MIXER_STAGES,
           "stages": [(p["chi"], p["w"], p["E"], p["dE_last"]) for p in tr["stages"]],
           "stopped_early": gs.extra.get("stopped_early"), "sweeps": gs.sweeps, "wall_s": time.time() - t0,
           "suite_commit": prov["suite_commit_short"], "backend_version": gs.backend_version, "chis": chis}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "sweeps"}), flush=True)


def compare(files, out):
    recs = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            recs[r["case"]] = r
    rows, ok = [], True
    for bench in PUBLISHED:
        cs = sorted((r for r in recs.values() if r["benchmark"] == bench), key=lambda r: r["N"])
        if len(cs) < 2 or any(r["E0"] is None for r in cs[-2:]):
            rows.append({"benchmark": bench, "pass": False, "note": "fewer than two lengths with an extrapolation"})
            ok = False
            continue
        a, b = cs[-2], cs[-1]
        main = _pair(a, b)
        e, err, e_var = main["e_bulk"], main["e_bulk_error"], main["e_bulk_from_best_variational"]
        pairs = [_pair(x, y) for x, y in zip(cs, cs[1:]) if x["E0"] is not None and y["E0"] is not None]
        settle = {r["case"]: dict(zip(("settled", "unsettled", "recomputed"), _settled(r))) for r in cs}
        cmp = []
        for p in PUBLISHED[bench]:
            d = e - p["E"]
            cmp.append({"source": p["source"], "E_pub": p["E"], "err_pub": p["err"], "diff": d,
                        "allowed": err + p["err"], "pass": abs(d) <= err + p["err"]})
        good = all(c["pass"] for c in cmp)
        ok &= good
        rows.append({"benchmark": bench, "cases": [a["case"], b["case"]], "N": [a["N"], b["N"]],
                     "E0": [a["E0"], b["E0"]], "error": [a["error"], b["error"]], "e_bulk": e, "e_bulk_error": err,
                     "e_bulk_from_best_variational": e_var, "comparisons": cmp, "pass": good, "pairs": pairs,
                     "settle": settle, "suite_commit": sorted({r["suite_commit"] for r in cs})})
    Path(out).write_text(json.dumps({"pass": bool(ok), "rows": rows}, indent=1))
    print(json.dumps({"pass": bool(ok), "rows": [{k: r.get(k) for k in ("benchmark", "e_bulk", "e_bulk_error",
                                                                          "pass")} for r in rows]}))
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["run", "compare", "list"])
    p.add_argument("--case")
    p.add_argument("--out")
    p.add_argument("--files", nargs="*")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--hours", type=float, default=None, help="wall budget for the sweeps (block2 stops before a "
                                                              "sweep predicted to overrun it)")
    p.add_argument("--chis", type=lambda s: [int(x) for x in s.split(",")], default=None)
    a = p.parse_args()
    if a.what == "list":
        for c in CASES:
            print(c, case_spec(c)[1].N)
    elif a.what == "run":
        run_case(a.case, a.out, a.threads, a.hours, a.chis)
    else:
        raise SystemExit(0 if compare(a.files, a.out) else 1)
