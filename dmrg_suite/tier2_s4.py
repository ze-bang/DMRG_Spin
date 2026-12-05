"""Tier 2 on the ITensors backend: the rows of ``tier2`` (``tier2.specs()``: triangular J1-J2 XXZ with J2 = 0.125 on
the 24-site YC4 cylinder at Delta = 0.5 and 1, the open Heisenberg chain at L = 24) through ``itensors-gpu`` (U(1)
block-sparse and dense tensors) and ``itensors`` (CPU, U(1)), against the ED records of ``tier2`` (QED_Spin), which are
reused: the comparison checks row by row that the specs and their hashes are the ones the records were made for.

  python -m dmrg_suite.tier2_s4 dmrg --rows gpu|cpu --out DIR
  python -m dmrg_suite.tier2_s4 compare --dmrg DIR [DIR ...] --ed <tier2 ED directory> --out FILE

Bars as in ``tier2``: energies 1e-9 and gaps 2e-9 (absolute), <SzSz> 1e-6. Dense (no symmetry) runs give the ground state only
(sector 0, no gap row).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .tier2 import specs

ROWS = {"gpu": [("itensors-gpu", "U1:Sz", 2048, (0, 2)), ("itensors-gpu", "none", 2048, (0,))],
        "cpu": [("itensors", "U1:Sz", 2048, (0, 2))]}


def run_dmrg(outdir, rows, threads):
    from . import run
    from .backends import chi_ramp
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, spec in specs().items():
        rec = {"model": name, "model_hash": spec.hash(), "runs": []}
        for be, sym, chi, sectors in ROWS[rows]:
            for sector in sectors:
                sch = chi_ramp(chi, chi0=64, final_sweeps=4, solver_tol=1e-12)
                meas = ["SzSz"] if sector == 0 else []
                t0 = time.time()
                gs, obs, prov = run.ground_state(spec, be, sch, symmetry=sym, sector=sector, measure=meas,
                                                 threads=threads, out=outdir / f"{name}_{be}_{sym}_s{sector}.h5")
                r = {"backend": be, "symmetry": sym, "sector": sector, "chi": chi, "E": gs.energy,
                     "E_last_sweep": gs.sweeps[-1]["energy"], "last_dw": gs.sweeps[-1]["max_discarded_weight"],
                     "dE_last_two_sweeps": gs.sweeps[-1]["energy"] - gs.sweeps[-2]["energy"],
                     "wall_s": time.time() - t0, "dmrg_wall_s": gs.wall_s,
                     "peak_device_mem_bytes": gs.extra.get("peak_device_mem_bytes"),
                     "storage": gs.extra.get("storage"), "suite_commit": prov["suite_commit_short"],
                     "backend_version": prov["backend_version"], "sweeps": gs.sweeps}
                if meas:
                    r["SzSz"] = obs["SzSz"].tolist()
                rec["runs"].append(r)
                print(json.dumps({k: v for k, v in r.items() if k not in ("SzSz", "sweeps")}), flush=True)
                (outdir / f"{name}.{rows}.dmrg.json").write_text(json.dumps(rec))


def compare(dmrg_dirs, ed_dir, out):
    rows, ok = [], True
    for name, spec in specs().items():
        e = json.loads((Path(ed_dir) / f"{name}.ed.json").read_text())
        assert e["model_hash"] == spec.hash(), name
        Eref = {0: e["E_sz0"], 2: e["E_sz1"]}
        runs = []
        for d in dmrg_dirs:
            for f in sorted(Path(d).glob(f"{name}.*.dmrg.json")):
                dd = json.loads(f.read_text())
                assert dd["model_hash"] == e["model_hash"], (name, f)
                runs += dd["runs"]
        for r in runs:
            dE = r["E"] - Eref[r["sector"]]
            row = {"model": name, "backend": r["backend"], "symmetry": r["symmetry"], "sector": r["sector"],
                   "chi": r["chi"], "E": r["E"], "E_ed": Eref[r["sector"]], "dE": dE, "pass_E": abs(dE) < 1e-9,
                   "dmrg_wall_s": r.get("dmrg_wall_s"), "peak_device_mem_bytes": r.get("peak_device_mem_bytes")}
            if "SzSz" in r:
                if e["gs_multiplicity"] == 1 and e["gs_n_up"] == spec.N // 2:
                    dz = float(np.max(np.abs(np.array(r["SzSz"]) - np.array(e["SzSz"]))))
                    row.update(max_dSzSz=dz, pass_SzSz=dz < 1e-6)
                else:
                    row.update(max_dSzSz=None, pass_SzSz=None, note="ED ground level degenerate or not S^z = 0")
            ok &= row["pass_E"] and row.get("pass_SzSz", True) in (True, None)
            rows.append(row)
        for key in sorted({(r["backend"], r["symmetry"]) for r in runs}):
            Es = {r["sector"]: r["E"] for r in runs if (r["backend"], r["symmetry"]) == key}
            if not {0, 2} <= set(Es):
                continue
            dg = (Es[2] - Es[0]) - (e["E_sz1"] - e["E_sz0"])
            rows.append({"model": name, "backend": key[0], "symmetry": key[1], "gap": Es[2] - Es[0],
                         "gap_ed": e["E_sz1"] - e["E_sz0"], "dgap": dg, "pass_gap": abs(dg) < 2e-9})
            ok &= abs(dg) < 2e-9
    Path(out).write_text(json.dumps({"pass": bool(ok), "rows": rows}, indent=1))
    print(json.dumps({"pass": bool(ok), "rows": len(rows)}))
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["dmrg", "compare"])
    p.add_argument("--out", required=True)
    p.add_argument("--rows", choices=sorted(ROWS))
    p.add_argument("--dmrg", nargs="+")
    p.add_argument("--ed")
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    if a.what == "dmrg":
        run_dmrg(a.out, a.rows, a.threads)
    else:
        raise SystemExit(0 if compare(a.dmrg, a.ed, a.out) else 1)
