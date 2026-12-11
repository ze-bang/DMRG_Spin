"""Stage S5: finite temperature by purification (epic §7.5 "Finite temperature").

The doubled chain: physical site i of the spec sits at MPS site 2i, its ancilla at 2i + 1 (``doubled``). An operator O
of the physical chain is the state |O>> = sum_ab O_ab |a>_p (F|b>)_q with F = exp(-i pi S^y) on each ancilla, so the
infinite-temperature state |1>> (the identity) is a product of one pair state per site, sum_a |a> F|a>, of bond
dimension one between pairs: it carries the conjugate charge on the ancilla (total S^z = 0 on each pair), as in
DDMRG_FT_Spin. On this ancilla basis F O^T F^-1 flips every spin component, S^a -> -S^a, so

    (A x 1)|1>> = (1 x A~)|1>>,   A~ = F A^T F^-1 = A with each factor S^a -> -S^a and the factors on a site reversed,

and the Liouvillian L = H_P - H~_Q annihilates |1>>. ``doubled(spec, p, q)`` is the spec p H_P + q H~_Q on 2N sites:
(1, 0) cools (imaginary time exp(-beta H_P / 2)|1>> purifies exp(-beta H)), (1, -1) is the Liouvillian of real-time
correlations at T > 0 (``dynamics.thermal_correlator``). Every evolution method of ``evolve`` runs on it unchanged.

``cool`` returns per beta: the energy <H>, log Z (from the norm the evolution keeps, ``log_norm``:
Z = (prod_i d_i) exp(2 log_norm - beta const)), the entropy log Z + beta E, the heat capacity beta^2 var(H), S^z of
the physical sites, and a consistency check of log Z against -int E dbeta on the measured grid (trapezoid; informative
on a fine grid only). Cooling methods: TEBD (one- and two-site terms; the doubled chain needs swaps across the
ancillas, done by the TEBD layer schedule) or two-site TDVP with DDMRG_FT_Spin's warm-up (steps of dtau/5 by MPO
application first) when the spec's terms reach beyond nearest neighbours in MPS order (``warmup="auto"``).

``metts``: minimally entangled typical thermal states (White 2009; Stoudenmire and White 2010): from a product state
|i>, |phi_i> = exp(-beta H / 2)|i> / norm by ``evolve``, measure, then collapse |phi_i> onto a product state drawn with probability |<i'|phi_i>|^2 (site by site on the canonical MPS),
alternating the z and x bases (``basis="zx"``, grand canonical: needs symmetry "none") or in z only (``basis="z"``:
the canonical ensemble of the start's S^z sector, U1:Sz allowed). Averages after ``burn_in`` samples, error bars
from bins. Trap: z-only collapses mix slowly (consecutive samples stay near the start's classical pattern): on an
8-site chain at beta = 1, 150 samples sat 2-3 error bars below the exact canonical energy for two seeds, so their bins
understate the error. Validated mode: "zx"."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .backends import Schedule, Unsupported
from .evolve import Evolution, evolve, support, tenpy_model
from .model import ModelSpec, canonical_terms, merged_site_ops


def ancilla_term(c, ops, q_index=lambda s: 2 * s + 1):
    """(c', ops') of F O^T F^-1 for the term c * ops (canonical Sp/Sm/Sz factors), placed on the ancillas."""
    out = []
    for s, fac in merged_site_ops(ops):
        out += [(o, q_index(s)) for o in reversed(fac)]
    return complex(c) * (-1) ** len(ops), tuple(out)


def doubled(spec: ModelSpec, p: float = 1.0, q: float = 0.0, name: str | None = None) -> ModelSpec:
    """The spec p H_P + q H~_Q on the doubled chain (physical site i at 2i, its ancilla at 2i + 1). The constant of H
    enters as (p + q) const."""
    if spec.infinite:
        raise Unsupported("purification: finite specs only")
    terms, const = canonical_terms(spec)
    new = []
    for c, ops in terms:
        if p:
            new.append((complex(p) * c, tuple((o, 2 * s) for o, s in ops)))
        if q:
            cq, oq = ancilla_term(c, ops)
            new.append((complex(q) * cq, oq))
    if (p + q) * const != 0:
        new.append(((p + q) * const, (("Id", 0),)))
    S = spec.sites.get("S", 0.5)
    S2 = [x for x in S for _ in (0, 1)] if isinstance(S, (list, tuple)) else S
    return ModelSpec(N=2 * spec.N, terms=new, sites={"type": "spin", "S": S2}, symmetry=list(spec.symmetry),
                     lattice={"kind": "doubled", "physical": "even sites 2i", "ancilla": "odd sites 2i + 1",
                              "of": spec.lattice},
                     params={"doubled_of": spec.hash(), "p": float(p), "q": float(q), "of_name": spec.name},
                     name=name or f"{spec.name or 'spec'}_doubled_p{p:g}_q{q:g}")


def pair_matrix(site):
    """F = exp(-i pi S^y) in the TeNPy site's basis (real; exact zeros cleaned)."""
    import scipy.linalg
    Sp, Sm = site.get_op("Sp").to_ndarray(), site.get_op("Sm").to_ndarray()
    Sy = (Sp - Sm) / 2j
    F = scipy.linalg.expm(-1j * np.pi * Sy)
    if np.max(np.abs(F.imag)) > 1e-10:
        raise RuntimeError("exp(-i pi S^y) is not real")
    F = F.real
    F[np.abs(F) < 1e-12] = 0.0
    return F


def infinite_temperature_state(spec2: ModelSpec, symmetry="U1:Sz"):
    """|1>> / sqrt(prod d_i) on the doubled chain ``spec2`` (from ``doubled``) as a canonical TeNPy MPS: per pair
    B_p[a, k] = delta_ak / sqrt(d), B_q[b, k] = F[b, k]; bond dimension d inside a pair, 1 between pairs."""
    from tenpy.networks.mps import MPS
    from .backends.tenpy_backend import _sites
    if spec2.lattice.get("kind") != "doubled":
        raise ValueError("give the doubled spec (thermal.doubled)")
    conserve = "Sz" if symmetry == "U1:Sz" else None
    sites = _sites(spec2, conserve)
    Bs, SVs = [], [np.ones(1)]
    for i in range(spec2.N // 2):
        s = sites[2 * i]
        d = s.dim
        F = pair_matrix(s)
        Bp = np.zeros((d, 1, d))
        for a in range(d):
            Bp[a, 0, a] = 1.0 / math.sqrt(d)
        Bq = F.reshape(d, d, 1)                       # [b, k, 0] = F[b, k]
        Bs += [Bp, Bq]
        SVs += [np.full(d, 1.0 / math.sqrt(d)), np.ones(1)]
    return MPS.from_Bflat(sites, Bs, SVs=SVs, bc="finite", permute=False, form="B")


def nearest_neighbour(spec: ModelSpec) -> bool:
    """True when every term spans at most two adjacent sites in MPS order."""
    terms, _ = canonical_terms(spec)
    for _, ops in terms:
        ss = sorted({s for _, s in ops})
        if len(ss) > 2 or (len(ss) == 2 and ss[1] - ss[0] != 1):
            return False
    return True


@dataclass
class Thermal:
    """Purification results at each beta (arrays over ``beta``). ``logZ_trapezoid``: log(prod d) - int_0^beta E,
    trapezoid over the measured betas (a consistency check of log Z, only as good as the grid)."""
    beta: np.ndarray
    energy: np.ndarray
    logZ: np.ndarray
    entropy: np.ndarray
    heat_capacity: np.ndarray | None
    Sz: np.ndarray | None
    logZ_trapezoid: np.ndarray
    records: list
    config: dict
    psi: Any = field(default=None, repr=False)
    extra: dict = field(default_factory=dict)


def default_cooling(spec: ModelSpec, chi=256, dt=0.025) -> Evolution:
    """TEBD order 4 when every term is one- or two-site, else two-site TDVP (with the warm-up, see ``cool``)."""
    ok, _ = support(spec, "tebd")
    return Evolution(method="tebd", order=4, dt=dt, chi=chi) if ok else Evolution(method="tdvp", nsite=2, dt=dt,
                                                                                   chi=chi)


def default_metts(spec: ModelSpec) -> Evolution:
    """The imaginary-time evolution ``metts`` takes when given none: TEBD order 2 at dt 0.05 when every term is one-
    or two-site, else two-site TDVP; chi 128."""
    ok, _ = support(spec, "tebd")
    return Evolution(method="tebd", order=2, dt=0.05, chi=128) if ok else Evolution(method="tdvp", nsite=2, dt=0.05,
                                                                                     chi=128)


ENGINES = ("purification", "metts")


def engine_support(spec: ModelSpec, engine: str = "purification", cfg: Evolution | None = None) -> tuple:
    """(True, "") when ``cool`` (engine "purification") or ``metts`` ("metts") runs this spec with the evolution
    ``cfg`` (default: the one each takes, ``default_cooling`` / ``default_metts``), else (False, the reason). These are
    the checks each makes before it evolves (both call this function), so ``spinmodel.support_answer``, which asks it
    too, agrees with the runs: purification needs the doubled chain (``doubled``: finite specs) and an imaginary-time
    evolution of it on TeNPy (``evolve.support``); METTS an imaginary-time evolution of the spec itself."""
    if engine == "purification":
        try:
            spec2 = doubled(spec, 1.0, 0.0)
        except Unsupported as e:
            return False, str(e)
        c = cfg or default_cooling(spec)
        return support(spec2, c.method, "tenpy", True, c.nsite)
    if engine == "metts":
        c = cfg or default_metts(spec)
        return support(spec, c.method, "tenpy", True, c.nsite)
    raise ValueError(f"engine {engine!r}: have {ENGINES}")


def cool(spec: ModelSpec, betas, cfg: Evolution | None = None, symmetry="U1:Sz", observables=("Sz",),
         warmup="auto", measure=None) -> Thermal:
    """Purified thermal states exp(-beta H / 2)|1>> at each beta of ``betas`` (ascending, >= 0). ``cfg.dt`` is the
    step in tau = beta / 2. ``observables``: "Sz" (physical sites), "C" (heat capacity beta^2 var H). ``warmup``
    (TDVP only): "auto" = DDMRG_FT_Spin's rule (4 steps of dtau/5 by MPO application when a term reaches beyond nearest
    neighbours in MPS order), True, False. ``measure(psi, tau) -> dict`` adds numbers per beta (psi normalized to the
    thermal state's norm 1 is NOT applied: psi.norm = exp(log_norm))."""
    cfg = cfg or default_cooling(spec)
    betas = [float(b) for b in betas]
    if any(b < 0 for b in betas) or any(b2 < b1 for b1, b2 in zip(betas, betas[1:])):
        raise ValueError("betas must ascend from >= 0")
    ok, why = engine_support(spec, "purification", cfg)
    if not ok:
        raise Unsupported(why)
    spec2 = doubled(spec, 1.0, 0.0)
    M2, const2 = tenpy_model(spec2, symmetry)
    psi0 = infinite_temperature_state(spec2, symmetry)
    use_warm = cfg.method == "tdvp" and (warmup is True or (warmup == "auto" and not nearest_neighbour(spec)))
    cfg_run = Evolution(**{**cfg.to_dict(), "warmup": ({"steps": 4, "frac": 0.2} if use_warm else None)})
    logD = float(sum(math.log(2 * S + 1) for S in spec.S_list))

    def fn(psi, tau):
        n = psi.norm
        psi.norm = 1.0
        row = {"E_mpo": float(np.real(M2.H_MPO.expectation_value(psi)))}
        if "C" in observables:
            row["var"] = float(np.real(M2.H_MPO.variance(psi)))
        if "Sz" in observables:
            row["Sz_phys"] = np.real(psi.expectation_value("Sz", sites=list(range(0, psi.L, 2)))).tolist()
        if measure is not None:
            row.update(measure(psi, tau))
        psi.norm = n
        return row

    taus = [b / 2 for b in betas]
    rows0 = []
    if use_warm and taus and taus[0] == 0:          # beta = 0 before the warm-up moves tau off zero
        r = fn(psi0.copy(), 0.0)
        r.update(t=0.0, steps=0, chi=1, trunc_err=0.0, log_norm=0.0, wall_s=0.0)
        rows0 = [r]
        taus = taus[1:]
    traj = evolve(spec2, psi0, taus, cfg_run, symmetry=symmetry, imaginary=True, observables=(), measure=fn,
                  model=(M2, const2)) if taus else None
    recs = rows0 + (traj.records if traj else [])
    b = np.array([2 * r["t"] for r in recs])
    E = np.array([r["E_mpo"] for r in recs]) + const2
    logZ = logD + 2 * np.array([r["log_norm"] for r in recs]) - b * const2
    C = np.array([r["var"] for r in recs]) * b ** 2 if "C" in observables else None
    Sz = np.array([r["Sz_phys"] for r in recs]) if "Sz" in observables else None
    trap = np.array([logD] + list(logD - np.cumsum(0.5 * (E[1:] + E[:-1]) * np.diff(b)))) if len(b) else b
    if len(b) and b[0] > 0:
        trap = np.full(len(b), np.nan)
    return Thermal(beta=b, energy=E, logZ=logZ, entropy=logZ + b * E, heat_capacity=C, Sz=Sz,
                   logZ_trapezoid=trap, records=recs, config=cfg_run.to_dict(), psi=traj.psi if traj else psi0,
                   extra={"method": cfg_run.method, "warmup": traj.extra.get("warmup") if traj else None,
                          "logD": logD, "const": const2, "doubled_hash": spec2.hash()})


# ---- METTS ----------------------------------------------------------------------------------------------------------
def _collapse(psi, bases, rng):
    """Draw a product state from |<i|psi>|^2 site by site (psi canonical, right-canonical B form): returns the
    outcome index k_i and the basis vector bases[i][:, k_i] (in the site's basis) per site, and the probability."""
    left = np.ones(1, dtype=complex)
    ks, vecs, prob = [], [], 1.0
    for i in range(psi.L):
        B = psi.get_B(i, "B").to_ndarray()                     # vL p vR
        if i == 0:
            B = B * psi.get_SL(0)[:, None, None]
        phi = np.tensordot(left, B, axes=(0, 0))               # p vR
        U = bases[i]
        phik = U.conj().T @ phi                                # k vR
        p = np.real(np.sum(np.abs(phik) ** 2, axis=1))
        p = p / p.sum()
        k = int(rng.choice(len(p), p=p))
        ks.append(k)
        vecs.append(U[:, k])
        prob *= p[k]
        left = phik[k] / np.linalg.norm(phik[k])
    return ks, vecs, prob


def metts(spec: ModelSpec, beta: float, n_samples: int, cfg: Evolution | None = None, symmetry="none",
          basis="zx", start="neel", burn_in=4, seed=0, observables=("energy", "Sz"), measure=None, bin_size=None):
    """METTS estimates at inverse temperature ``beta``: {"mean": {key: value}, "err": {key: standard error from bins},
    "series": {key: per-sample values}, "n": samples used, ...}. ``cfg``: the imaginary-time evolution (default TEBD
    order 2 at dt 0.05 when the spec allows, else two-site TDVP). ``basis`` "zx" alternates the collapse basis (needs
    symmetry "none": the x basis breaks S^z conservation); "z" keeps the start's S^z sector (canonical ensemble)."""
    from tenpy.networks.mps import MPS
    from .backends.tenpy_backend import TenpyBackend
    if basis not in ("z", "zx"):
        raise Unsupported(f"metts: basis {basis!r} (z or zx)")
    if basis == "zx" and symmetry == "U1:Sz":
        raise Unsupported("metts: basis 'zx' collapses in the x basis, which breaks S^z conservation; use symmetry "
                          "'none' (grand canonical) or basis 'z' (the canonical ensemble of one S^z sector)")
    cfg = cfg or default_metts(spec)
    ok, why = engine_support(spec, "metts", cfg)
    if not ok:
        raise Unsupported(why)
    model = tenpy_model(spec, symmetry)
    M, const = model
    be = TenpyBackend()
    psi = be._product_state(spec, M, Schedule(chi=[1], init=start), 0)
    sites = list(psi.sites)
    zb = [np.eye(s.dim, dtype=complex) for s in sites]
    xb = []
    for s in sites:
        Sx = 0.5 * (s.get_op("Sp").to_ndarray() + s.get_op("Sm").to_ndarray())
        xb.append(np.linalg.eigh(Sx)[1].astype(complex))
    rng = np.random.default_rng(seed)
    series = {}
    probs = []

    def fn(st, t):
        n = st.norm
        st.norm = 1.0
        row = {}
        if "energy" in observables:
            row["energy"] = float(np.real(M.H_MPO.expectation_value(st))) + const
        if "Sz" in observables:
            row["Sz"] = np.real(st.expectation_value("Sz")).tolist()
        if measure is not None:
            row.update(measure(st, t))
        st.norm = n
        return row

    for it in range(burn_in + n_samples):
        tr = evolve(spec, psi, [beta / 2], cfg, symmetry=symmetry, imaginary=True, observables=(), measure=fn,
                    model=model)
        if it >= burn_in:
            for k, v in tr.records[-1].items():
                if k in ("t", "steps", "chi", "trunc_err", "log_norm", "wall_s"):
                    continue
                series.setdefault(k, []).append(v)
            series.setdefault("chi", []).append(tr.records[-1]["chi"])
        bases = zb if (basis == "z" or it % 2 == 0) else xb
        phi = tr.psi
        phi.norm = 1.0
        ks, vecs, p = _collapse(phi, bases, rng)
        probs.append(p)
        if basis == "z":
            psi = MPS.from_product_state(sites, ks, bc="finite", permute=False)
        else:
            psi = MPS.from_product_state(sites, [v for v in vecs], bc="finite", permute=False,
                                         dtype=np.complex128)
    out = {"beta": float(beta), "n": n_samples, "burn_in": burn_in, "basis": basis, "seed": seed, "mean": {},
           "err": {}, "series": series, "config": cfg.to_dict()}
    b = bin_size or max(1, n_samples // 10)
    for k, v in series.items():
        a = np.asarray(v, dtype=float)
        out["mean"][k] = a.mean(axis=0).tolist() if a.ndim > 1 else float(a.mean())
        nb = len(a) // b
        if nb >= 2:
            bins = a[: nb * b].reshape(nb, b, *a.shape[1:]).mean(axis=1)
            e = bins.std(axis=0, ddof=1) / math.sqrt(nb)
            out["err"][k] = e.tolist() if np.ndim(e) else float(e)
    return out

