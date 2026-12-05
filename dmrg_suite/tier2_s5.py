"""Tier 2, finite temperature and spectra: against exact diagonalization (ED) from QED_Spin
(https://github.com/ze-bang/QED_Spin).

Rows (all S = 1/2, Delta = 1):
- ``thermo_chain14``: open J1-J2 chain, 14 sites, J2 = 0.25: energy and log Z by purification (TEBD order 4 with swap
  gates, dtau 0.0125, chi 256) at beta = 0.5, 1, 2, 4, against QED_Spin's ``qed.thermal`` exact (bar 1e-6 per site) and FTLM
  (4 seeds of 100 samples per block; bar 4 standard errors of the seed mean, at least 1e-6 per site).
- ``thermo_tri12``: triangular J1-J2 (J2 = 0.125) on the 12-site YC4 cylinder (3 x 4): the same by two-site TDVP with
  DDMRG_FT_Spin's warm-up (terms reach beyond nearest neighbours in MPS order); bar 1e-5 per site against exact (the
  tier-0 TDVP J1-J2 bar), FTLM as above.
- ``spec_T0_chain14``: S^zz of three standing waves (n = 2, 7, 12) of the 14-site chain at T = 0, eta = 0.1, 17
  frequencies, by the correction vector (``ddmrg.ground_state_spectrum``, chi 128) against ``qed.dynamics`` (continued
  fraction, Krylov depth 200). Bar 1e-4 of the peak.
- ``spec_T2_heis12``: the nearest-neighbour Heisenberg chain of 12 sites (open) at beta = 2 (T = 0.5), modes n = 2,
  6, 10, by ``ddmrg.thermal_spectrum`` (DDMRG_FT_Spin's TEBD cooling and correction vector, chi 256 / 128, dbeta 0.02,
  grand canonical) against the exact spectrum (dense ED of all 4096 states, computed in
  the compare step; bar 2e-3 of the peak: DDMRG_FT_Spin's README reaches 2.2e-4 (chain) and 4e-4 (triangle) at beta = 2
  at exact chi, and here the purified state is truncated) and against ``qed.dynamics`` at T = 0.5 (FTLM, 400
  samples per sector: reported with the gap to the exact spectrum, which is FTLM's own sampling error).

``thermo_tri12`` by convergence in chi (added after a first validation run, where chi 256 missed the 1e-5 bar from
beta = 1 on: 2.1e-4 per site at beta 1, 1.4e-3 at beta 2, with the discarded weight growing from 7e-8 to 1e-4; the
purified 12-site cylinder needs up to 4^6 = 4096). Variants ``--chi C --dt D --tag _chiC[_dtD]`` write
``thermo_tri12<tag>.dmrg.json``; the compare step reads every variant and judges ``thermo_tri12_convergence``, stated
before the variants ran:
  (i) at every beta >= 1 that chi 128, 256 and 512 (dt 0.0125) all reach, |dE| per site falls strictly with chi;
  (ii) at chi 512, beta = 0.5: |dE| and |d log Z| per site below 1e-5 (the row's first bar);
  (iii) the step is not the limit: at chi 256 and beta = 1, halving dt changes E per site by less than a tenth of
        chi 256's |dE| per site there.
The fixed-bar verdict of the chi-256 run stays in ``thermo_tri12``; ``all_pass`` uses the convergence verdict when
the variants exist.

Added after a later validation run, where ``spec_T2_heis12`` (chi_cv 128, 6 sweeps) was 4-9% of the peak off the
exact spectrum with every correction vector flagged unconverged:
- ``spec_T2t_heis12`` (suite side and compare only; no QED_Spin file): the same chain, beta and modes by the suite's own
  time-domain route: purification by TEBD (order 4, dtau 0.0125, chi 256), then ``dynamics.thermal_correlator``
  (TEBD order 4 on the Liouvillian, dt 0.05, chi 256 (``--chi``), records every 0.1 to t = 16) and
  ``dynamics.spectrum_from_time`` (Gaussian window sigma_t = 4, i.e. a Gaussian broadening of width 0.25). Reference:
  G(t) = sum_mn p_m |<n|A|m>|^2 e^{-i (E_n - E_m) t} by dense ED of all 4096 states, put through the same transform.
  Bar (stated before the run): 2e-3 of the peak, as ``spec_T2_heis12``; max |G - G_exact| / G(0) is reported too.
- ``spec_T2_heis12`` probes: ``--chi-cv C --sweeps S --modes n --omega-index i ... --tag T`` write
  ``spec_T2_heis12<T>.dmrg.json`` on a subset of the grid; the compare step reports each probe against the exact
  spectrum (``spec_T2_heis12_probes``, a diagnosis: it does not enter ``all_pass``).

  python -m dmrg_suite.tier2_s5 ed --out DIR                       # QED_Spin side: its environment, this tree on PYTHONPATH
  python -m dmrg_suite.tier2_s5 dmrg --out DIR --only ROW ...      # suite side
  python -m dmrg_suite.tier2_s5 dmrg --out DIR --only thermo_tri12 --chi 512 --betas 0.5 1 2 --tag _chi512
  python -m dmrg_suite.tier2_s5 compare --dmrg DIR --ed DIR --out FILE
``DMRG_SUITE_TIER2_SMALL=1``: 8- and 6-site stand-ins with the same row names (smoke checks).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import lattice as L
from . import model as M

BETAS = [0.5, 1.0, 2.0, 4.0]
ETA = 0.1
SEEDS = (11, 12, 13, 14)


def _small():
    return bool(os.environ.get("DMRG_SUITE_TIER2_SMALL"))


def specs():
    n14, n12 = (8, 6) if _small() else (14, 12)
    tri = L.triangular(3, 2, "open") if _small() else L.triangular(3, 4, "cylinder")
    return {"chain14": M.j_xxz(L.chain(n14), (1.0, 0.25), 1.0), "heis12": M.j_xxz(L.chain(n12), (1.0,), 1.0),
            "tri12": M.j_xxz(tri, (1.0, 0.125), 1.0)}


def omegas():
    return np.linspace(-0.5, 3.5, 17)


def modes(N):
    """{n: (k, c)}: the open chain's standing waves k = pi n / (N + 1), c_j = sqrt(2 / (N + 1)) sin(k (j + 1)), as
    dynamics.sine_mode (not imported: the QED_Spin side runs in QED_Spin's environment, without TeNPy)."""
    out = {}
    for n in (2, N // 2, N - 2):
        k = math.pi * n / (N + 1)
        out[n] = (k, math.sqrt(2.0 / (N + 1)) * np.sin(k * (np.arange(N) + 1)))
    return out


ROWS = {"thermo_chain14": "chain14", "thermo_tri12": "tri12", "spec_T0_chain14": "chain14",
        "spec_T2_heis12": "heis12"}
TIME_ROWS = {"spec_T2t_heis12": "heis12"}           # suite side and compare only (dense-ED reference)
T_TMAX, T_DT, T_DREC = 16.0, 0.05, 0.1               # spec_T2t_heis12: last time, TEBD step, record interval


def time_grid(tmax=None):
    tmax = T_TMAX if tmax is None else tmax
    return np.round(np.arange(0.0, tmax + 1e-9, T_DREC), 10)


# ---- QED_Spin side ------------------------------------------------------------------------------------------------------
def _qed_op(N, terms):
    from qed.input import HamiltonianBuilder, Op
    opmap = {"Sz": Op.Sz, "Sp": Op.Sp, "Sm": Op.Sm}
    b = HamiltonianBuilder(N)
    for c, ops in terms:
        if len(ops) == 1:
            (o, s), = ops
            b.add_one_body(opmap[o], s, c)
        elif len(ops) == 2:
            (o1, s1), (o2, s2) = ops
            b.add_two_body(opmap[o1], s1, opmap[o2], s2, c)
        else:
            raise ValueError("tier2_s5: one- and two-site terms only")
    return b.to_operator()


def run_ed(outdir):
    import qed
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sp = specs()
    Ts = [1.0 / b for b in BETAS]
    for row, name in ROWS.items():
        spec = sp[name]
        terms, const = M.canonical_terms(spec)
        assert abs(const) == 0
        H = _qed_op(spec.N, terms)
        t0 = time.time()
        rec = {"row": row, "model": name, "model_hash": spec.hash(), "N": spec.N, "qed_version": qed.__version__,
               "qed_core": qed._core.__file__}
        if row.startswith("thermo"):
            ex = qed.thermal(H, Ts, method="exact")
            rec.update(beta=BETAS, E_exact=np.asarray(ex.E).tolist(), lnZ_exact=np.asarray(ex.lnZ).tolist())
            fE, fZ = [], []
            for s in SEEDS:
                ft = qed.thermal(H, Ts, method="ftlm", samples=100, seed=s)
                fE.append(np.asarray(ft.E).tolist())
                fZ.append(np.asarray(ft.lnZ).tolist())
            rec.update(E_ftlm=fE, lnZ_ftlm=fZ, ftlm_seeds=list(SEEDS), ftlm_samples=100)
        else:
            T = None if row == "spec_T0_chain14" else [0.5]
            out = {}
            for n, (k, c) in modes(spec.N).items():
                O = _qed_op(spec.N, [(complex(cj), (("Sz", j),)) for j, cj in enumerate(c)])
                kw = {"T": T, "samples": 400, "seed": 7} if T else {}
                r = qed.dynamics(H, O, omegas().tolist(), eta=ETA, krylov=200, **kw)
                out[str(n)] = {"k": k, "S": np.asarray(r.S)[0].tolist(), "e0": float(r.e0)}
            rec.update(omega=omegas().tolist(), eta=ETA, T=T, spectra=out)
        rec["wall_s"] = time.time() - t0
        (outdir / f"{row}.ed.json").write_text(json.dumps(rec))
        print(json.dumps({k: v for k, v in rec.items() if k not in ("spectra",)})[:600], flush=True)


# ---- suite side -------------------------------------------------------------------------------------------------------
def run_dmrg(outdir, only=None, n_jobs=1, chi=None, dt=None, betas=None, tag="", chi_cv=None, sweeps=None,
             sel_modes=None, omega_index=None, tmax=None):
    """The suite side. ``chi``, ``dt``, ``betas``: overrides for the thermo rows (default 256, 0.0125, BETAS; ``chi``
    also sets spec_T2t_heis12's evolution bond dimension); ``tag``: appended to the row's file name
    (``<row><tag>.dmrg.json``). ``chi_cv``, ``sweeps``, ``sel_modes``, ``omega_index``: spec_T2_heis12 probes (default
    128, 6, all modes, all of ``omegas()``). ``tmax``: spec_T2t_heis12's last time (default T_TMAX; smoke checks)."""
    from . import ddmrg, evolve as EV, thermal as TH
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sp = specs()
    rows = dict(ROWS)
    if only:
        rows.update({r: m for r, m in TIME_ROWS.items() if r in only})
    for row, name in rows.items():
        if only and row not in only:
            continue
        spec = sp[name]
        t0 = time.time()
        rec = {"row": row, "model": name, "model_hash": spec.hash(), "N": spec.N, "tag": tag}
        if row.startswith("thermo"):
            meth = "tebd" if row == "thermo_chain14" else "tdvp"
            cfg = EV.Evolution(method=meth, order=4, nsite=2, dt=float(dt or 0.0125), chi=int(chi or 256),
                               cutoff=1e-12)
            th = TH.cool(spec, list(betas or BETAS), cfg, symmetry="U1:Sz", observables=())
            rec.update(beta=list(map(float, th.beta)), E=list(map(float, th.energy)),
                       lnZ=list(map(float, th.logZ)), method=meth, warmup=th.extra["warmup"],
                       chi=[r["chi"] for r in th.records], trunc=[r["trunc_err"] for r in th.records],
                       chi_max=cfg.chi, dt=cfg.dt)
        elif row == "spec_T0_chain14":
            out = {}
            for n, (k, c) in modes(spec.N).items():
                r = ddmrg.ground_state_spectrum(spec, omegas(), ETA, c, chi_gs=128, chi_cv=128)
                out[str(n)] = {"k": k, "I": r["I"].tolist(), "converged": r["converged"].tolist(),
                               "chi": r["chi"].tolist(), "E0": r["E0"], "solver": r["solver"]}
            rec.update(omega=omegas().tolist(), eta=ETA, spectra=out)
        elif row == "spec_T2t_heis12":
            from . import dynamics as DY
            ccfg = EV.Evolution(method="tebd", order=4, nsite=2, dt=0.0125, chi=256, cutoff=1e-12)
            th = TH.cool(spec, [0.0, 2.0], ccfg, symmetry="U1:Sz", observables=())
            cfg = EV.Evolution(method="tebd", order=4, nsite=2, dt=T_DT, chi=int(chi or 256), cutoff=1e-12)
            ts = time_grid(tmax)
            sig = float(ts[-1]) / 4.0
            out = {}
            for n, (k, c) in modes(spec.N).items():
                cor = DY.thermal_correlator(spec, 2.0, ts, cfg, A="Sz", B="Sz", coeffs=c, thermal=th)
                G = np.asarray(cor.G)[:, 0]
                S = DY.spectrum_from_time(cor.t, G, omegas(), sigma_t=sig)
                out[str(n)] = {"k": k, "G_re": G.real.tolist(), "G_im": G.imag.tolist(), "S": S.tolist(),
                               "chi": [int(r["chi"]) for r in cor.records],
                               "trunc": [float(r["trunc_err"]) for r in cor.records]}
            rec.update(omega=omegas().tolist(), t=ts.tolist(), sigma_t=sig, beta=2.0, spectra=out,
                       evolution=cfg.to_dict(), cooling=ccfg.to_dict(), energy=float(th.energy[-1]),
                       logZ=float(th.logZ[-1]), cool_trunc=float(th.records[-1]["trunc_err"]))
        else:
            out = {}
            ws = omegas() if not omega_index else omegas()[list(omega_index)]
            for n, (k, c) in modes(spec.N).items():
                if sel_modes and n not in sel_modes:
                    continue
                r = ddmrg.thermal_spectrum(spec, 2.0, ws, ETA, coeffs=c, chi_thermal=256, chi_cv=int(chi_cv or 128),
                                           dbeta=0.02, n_jobs=n_jobs, n_sweeps=int(sweeps or 6))
                out[str(n)] = {"k": k, "I": np.asarray(r["I"]).tolist(), "converged": np.asarray(r["converged"]).tolist(),
                               "chi": np.asarray(r["chi"]).tolist(), "energy": r["energy"], "logZ": r["logZ"],
                               "sum_rule": {a: float(b) for a, b in r["sum_rule"].items()
                                            if np.isscalar(b) and np.isreal(b)}}
            rec.update(omega=np.asarray(ws).tolist(), eta=ETA, beta=2.0, spectra=out, chi_cv=int(chi_cv or 128),
                       n_sweeps=int(sweeps or 6), omega_index=list(omega_index) if omega_index else None)
        rec["wall_s"] = time.time() - t0
        (outdir / f"{row}{tag}.dmrg.json").write_text(json.dumps(rec))
        print(json.dumps({k: v for k, v in rec.items() if k != "spectra"})[:600], flush=True)


# ---- compare ----------------------------------------------------------------------------------------------------------
_EIG = {}


def exact_weights(spec, c, beta):
    """(w, d): the weights p_m |<n|A|m>|^2 and frequencies E_n - E_m of the transitions m -> n, A = sum_j c_j S^z_j,
    by dense ED of the whole space (the eigensystem is kept per spec)."""
    from . import ed
    N = spec.N
    key = spec.hash()
    if key not in _EIG:
        _EIG[key] = np.linalg.eigh(ed.hamiltonian(spec)[0].toarray())
    E, V = _EIG[key]
    A = np.zeros(2 ** N)                              # diagonal of A, from ed itself (its own basis convention)
    for j, cj in enumerate(c):
        sz = M.ModelSpec(N=N, terms=[(1.0 + 0j, (("Sz", j),))], sites=dict(spec.sites))
        A += cj * np.real(ed.hamiltonian(sz)[0].diagonal())
    p = np.exp(-beta * (E - E[0]))
    p /= p.sum()
    Aw = V.T @ (A[:, None] * V)                      # <n|A|m>
    W = (np.abs(Aw) ** 2) * p[None, :]                # weight of m -> n
    dE = E[:, None] - E[None, :]
    keep = W > 1e-16
    return W[keep], dE[keep]


def exact_spectrum(spec, c, beta, omegas_, eta):
    """sum_mn p_m |<n|A|m>|^2 L_eta(omega - E_n + E_m), A = sum_j c_j S^z_j, by dense ED of the whole space."""
    w, d = exact_weights(spec, c, beta)
    return np.array([np.sum(w * eta / np.pi / ((x - d) ** 2 + eta ** 2)) for x in omegas_])


def exact_correlator(spec, c, beta, t):
    """G(t) = Tr[rho A(t) A] = sum_mn p_m |<n|A|m>|^2 e^{-i (E_n - E_m) t} by dense ED. One time at a time: the
    12-site chain has ~2.7e6 transitions, so the (t, transition) matrix of 161 times took 7 GB (campaign
    t5-s5-validate4's compare job was killed for memory at 8 GB)."""
    w, d = exact_weights(spec, c, beta)
    return np.array([np.dot(np.exp(-1j * tt * d), w) for tt in np.asarray(t, dtype=float)])


def compare_time_row(d, spec):
    """spec_T2t_heis12 against dense ED: the exact G(t) through the same windowed transform (bar 2e-3 of the
    peak), max |G - G_exact| / G(0), and the gap to the exact Gaussian-broadened spectrum (the window's own effect:
    information only)."""
    from .dynamics import gaussian, spectrum_from_time
    t, w = np.array(d["t"]), np.array(d["omega"])
    rows, worst = {}, 0.0
    for n, sd in d["spectra"].items():
        k, c = modes(spec.N)[int(n)]
        G = np.array(sd["G_re"]) + 1j * np.array(sd["G_im"])
        Gx = exact_correlator(spec, c, d["beta"], t)
        S, Sx = np.array(sd["S"]), spectrum_from_time(t, Gx, w, sigma_t=d["sigma_t"])
        ww, dd = exact_weights(spec, c, d["beta"])
        Sg = np.array([np.sum(ww * gaussian(x - dd, 1.0 / d["sigma_t"])) for x in w])
        err = float(np.max(np.abs(S - Sx)) / np.max(Sx))
        rows[n] = {"k": sd["k"], "rel_err": err, "peak": float(np.max(Sx)),
                   "max_dG_rel": float(np.max(np.abs(G - Gx)) / abs(Gx[0])), "G0_exact": float(Gx[0].real),
                   "window_vs_gaussian": float(np.max(np.abs(Sx - Sg)) / np.max(Sx)),
                   "chi_max": int(max(sd["chi"])), "trunc_max": float(max(sd["trunc"]))}
        worst = max(worst, err)
    return {"modes": rows, "worst": worst, "bar": 2e-3, "pass": bool(worst < 2e-3), "sigma_t": d["sigma_t"],
            "tmax": float(t[-1])}


def heis12_probes(dmrg_dir, spec):
    """Each spec_T2_heis12 probe (``spec_T2_heis12_*.dmrg.json``) against the exact spectrum on its own frequencies;
    the error is relative to the exact peak of the mode on the full grid."""
    out = []
    for f in sorted(Path(dmrg_dir).glob("spec_T2_heis12_*.dmrg.json")):
        d = json.loads(f.read_text())
        w = np.array(d["omega"])
        modes_out = {}
        for n, sd in d["spectra"].items():
            k, c = modes(spec.N)[int(n)]
            ref = exact_spectrum(spec, c, d["beta"], w, d["eta"])
            peak = float(np.max(exact_spectrum(spec, c, d["beta"], omegas(), d["eta"])))
            I = np.array(sd["I"])
            modes_out[n] = {"omega": w.tolist(), "rel_err": (np.abs(I - ref) / peak).tolist(),
                            "worst": float(np.max(np.abs(I - ref)) / peak), "converged": sd["converged"],
                            "chi": sd["chi"]}
        out.append({"file": f.name, "chi_cv": d.get("chi_cv"), "n_sweeps": d.get("n_sweeps"),
                    "wall_s": d.get("wall_s"), "modes": modes_out,
                    "meets_bar_converged": all(m["worst"] < 2e-3 and all(m["converged"])
                                               for m in modes_out.values())})
    return out


def tri12_convergence(dmrg_dir, ed_dir):
    """The chi-convergence verdict of thermo_tri12 (criteria (i)-(iii) in the module docstring), or None without
    variants. Every ``thermo_tri12*.dmrg.json`` counts; a file without ``chi_max``/``dt`` is the chi-256, dt-0.0125
    run of campaign t5-s5-validate2."""
    fe = Path(ed_dir) / "thermo_tri12.ed.json"
    files = sorted(Path(dmrg_dir).glob("thermo_tri12*.dmrg.json"))
    if not fe.exists() or len(files) < 2:
        return None
    e = json.loads(fe.read_text())
    N, eb = e["N"], np.array(e["beta"], dtype=float)
    runs = []
    for f in files:
        d = json.loads(f.read_text())
        assert d["model_hash"] == e["model_hash"], f
        pts = {}
        for b, En, Z, tr in zip(d["beta"], d["E"], d["lnZ"], d["trunc"]):
            k = np.nonzero(np.isclose(eb, b))[0]
            if len(k):
                k = int(k[0])
                pts[f"{eb[k]:g}"] = {"dE": abs(En - e["E_exact"][k]) / N, "dlnZ": abs(Z - e["lnZ_exact"][k]) / N,
                                     "trunc": tr, "E_per_site": En / N}
        runs.append({"file": f.name, "chi": int(d.get("chi_max", 256)), "dt": float(d.get("dt", 0.0125)),
                     "points": pts, "wall_s": d.get("wall_s")})
    base = {r["chi"]: r for r in runs if abs(r["dt"] - 0.0125) < 1e-12}
    out = {"runs": runs}
    if all(c in base for c in (128, 256, 512)):
        bs = [b for b in base[128]["points"] if float(b) >= 1 and all(b in base[c]["points"] for c in (256, 512))]
        mono = {b: [base[c]["points"][b]["dE"] for c in (128, 256, 512)] for b in bs}
        out["i_monotone"] = {"betas": bs, "dE_chi128_256_512": mono,
                             "pass": bool(bs) and all(v[0] > v[1] > v[2] for v in mono.values())}
    else:
        out["i_monotone"] = {"pass": False, "missing_chi": [c for c in (128, 256, 512) if c not in base]}
    p = base.get(512, {}).get("points", {}).get("0.5")
    out["ii_chi512_beta05"] = {"point": p, "pass": bool(p and p["dE"] < 1e-5 and p["dlnZ"] < 1e-5)}
    half = [r for r in runs if r["chi"] == 256 and abs(r["dt"] - 0.00625) < 1e-12]
    a, h = base.get(256, {}).get("points", {}).get("1"), (half[0]["points"].get("1") if half else None)
    if a and h:
        step = abs(a["E_per_site"] - h["E_per_site"])
        out["iii_step"] = {"dE_per_site_dt_half": step, "dE_chi256": a["dE"], "pass": bool(step < 0.1 * a["dE"])}
    else:
        out["iii_step"] = {"pass": False, "missing": "chi 256 at dt 0.0125 and 0.00625, beta 1"}
    out["pass"] = bool(out["i_monotone"]["pass"] and out["ii_chi512_beta05"]["pass"] and out["iii_step"]["pass"])
    return out


def compare(dmrg_dir, ed_dir, out):
    dmrg_dir, ed_dir = Path(dmrg_dir), Path(ed_dir)
    sp = specs()
    res, ok_all = {}, True
    for row, name in ROWS.items():
        fd, fe = dmrg_dir / f"{row}.dmrg.json", ed_dir / f"{row}.ed.json"
        if not (fd.exists() and fe.exists()):
            res[row] = {"missing": [str(f) for f in (fd, fe) if not f.exists()]}
            ok_all = False
            continue
        d, e = json.loads(fd.read_text()), json.loads(fe.read_text())
        assert d["model_hash"] == e["model_hash"], row
        N = d["N"]
        if row.startswith("thermo"):
            bd = np.array(d["beta"])
            sel = [int(np.argmin(abs(bd - b))) for b in e["beta"]]
            E, Z = np.array(d["E"])[sel], np.array(d["lnZ"])[sel]
            dE = np.abs(E - e["E_exact"]) / N
            dZ = np.abs(Z - e["lnZ_exact"]) / N
            fE, fZ = np.array(e["E_ftlm"]), np.array(e["lnZ_ftlm"])
            sE = fE.std(axis=0, ddof=1) / math.sqrt(len(fE)) / N
            sZ = fZ.std(axis=0, ddof=1) / math.sqrt(len(fZ)) / N
            gE, gZ = np.abs(E - fE.mean(0)) / N, np.abs(Z - fZ.mean(0)) / N
            bar = 1e-6 if row == "thermo_chain14" else 1e-5
            barE, barZ = np.maximum(4 * sE, 1e-6), np.maximum(4 * sZ, 1e-6)
            ok = bool(dE.max() < bar and dZ.max() < bar and np.all(gE < barE + bar) and np.all(gZ < barZ + bar))
            res[row] = {"beta": e["beta"], "dE_exact_per_site": dE.tolist(), "dlnZ_exact_per_site": dZ.tolist(),
                        "bar_exact": bar, "dE_ftlm_per_site": gE.tolist(), "dlnZ_ftlm_per_site": gZ.tolist(),
                        "ftlm_stderr_E_per_site": sE.tolist(), "ftlm_stderr_lnZ_per_site": sZ.tolist(),
                        "method": d["method"], "warmup": d.get("warmup"), "chi": d["chi"], "pass": ok}
        else:
            w = np.array(d["omega"])
            rows, worst, worst_ftlm = {}, 0.0, 0.0
            for n, sd in d["spectra"].items():
                I = np.array(sd["I"])
                S2 = np.array(e["spectra"][n]["S"])
                if row == "spec_T0_chain14":
                    ref = S2
                    err = float(np.max(np.abs(I - ref)) / np.max(ref))
                    rows[n] = {"k": sd["k"], "rel_err_qed": err, "peak": float(np.max(ref)),
                               "converged": bool(all(sd["converged"])), "E0_dmrg": sd["E0"],
                               "e0_qed": e["spectra"][n]["e0"]}
                else:
                    k, c = modes(N)[int(n)]
                    ref = exact_spectrum(sp[name], c, 2.0, w, d["eta"])
                    err = float(np.max(np.abs(I - ref)) / np.max(ref))
                    ef = float(np.max(np.abs(I - S2)) / np.max(ref))
                    ftlm_noise = float(np.max(np.abs(S2 - ref)) / np.max(ref))
                    worst_ftlm = max(worst_ftlm, ef)
                    rows[n] = {"k": sd["k"], "rel_err_exact": err, "rel_err_qed_ftlm": ef,
                               "qed_ftlm_vs_exact": ftlm_noise, "peak": float(np.max(ref)),
                               "converged": bool(all(sd["converged"]))}
                worst = max(worst, err)
            bar = 1e-4 if row == "spec_T0_chain14" else 2e-3
            res[row] = {"modes": rows, "worst": worst, "bar": bar, "pass": bool(worst < bar)}
            if row != "spec_T0_chain14":
                res[row]["worst_vs_qed_ftlm"] = worst_ftlm
        ok_all = ok_all and res[row].get("pass", False)
    for row, name in TIME_ROWS.items():
        fd = dmrg_dir / f"{row}.dmrg.json"
        if fd.exists():
            d = json.loads(fd.read_text())
            assert d["model_hash"] == sp[name].hash(), row
            res[row] = compare_time_row(d, sp[name])
    probes = heis12_probes(dmrg_dir, sp["heis12"])
    conv = tri12_convergence(dmrg_dir, ed_dir)
    if conv is not None:
        res["thermo_tri12_convergence"] = conv
    ok_all = all(v.get("pass", False) for k, v in res.items() if not (k == "thermo_tri12" and conv is not None))
    if probes:
        res["spec_T2_heis12_probes"] = probes             # a diagnosis, outside all_pass
    res["all_pass"] = bool(ok_all)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])
    return ok_all


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m dmrg_suite.tier2_s5")
    ap.add_argument("step", choices=["ed", "dmrg", "compare"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dmrg")
    ap.add_argument("--ed")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--chi", type=int, help="thermo rows: largest bond dimension (default 256)")
    ap.add_argument("--dt", type=float, help="thermo rows: imaginary-time step (default 0.0125)")
    ap.add_argument("--betas", type=float, nargs="*", help="thermo rows: inverse temperatures (default 0.5 1 2 4)")
    ap.add_argument("--tag", default="", help="suffix of the output file name, e.g. _chi512")
    ap.add_argument("--chi-cv", type=int, help="spec_T2_heis12: correction-vector bond dimension (default 128)")
    ap.add_argument("--sweeps", type=int, help="spec_T2_heis12: correction-vector sweeps (default 6)")
    ap.add_argument("--modes", type=int, nargs="*", help="spec_T2_heis12: standing waves n to run (default all)")
    ap.add_argument("--omega-index", type=int, nargs="*", help="spec_T2_heis12: indices into the 17 frequencies")
    ap.add_argument("--tmax", type=float, help="spec_T2t_heis12: last time (default 16)")
    a = ap.parse_args(argv)
    if a.step == "ed":
        run_ed(a.out)
    elif a.step == "dmrg":
        run_dmrg(a.out, a.only, a.n_jobs, a.chi, a.dt, a.betas, a.tag, a.chi_cv, a.sweeps, a.modes, a.omega_index,
                 a.tmax)
    else:
        sys.exit(0 if compare(a.dmrg, a.ed, a.out) else 1)


if __name__ == "__main__":
    main()
