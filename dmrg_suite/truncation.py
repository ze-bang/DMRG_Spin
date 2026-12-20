"""Truncation analysis: the energy extrapolated to zero discarded weight, with an error bar from the spread of fits.

A finite DMRG run on a chi ramp gives, for each chi stage, the energy E and the discarded weight w (the largest
over the bonds) of the stage's last sweep. ``extrapolate`` uses the last ``n_fit`` stages of the *monotone tail*
(the longest run of stages, ending at the largest chi, over which w decreases strictly and E does not increase;
earlier stages are not in the asymptotic regime) and fits E(w) over them:

- linear fits a + b w through the last k points, k = 2 ... n;
- quadratic fits a + b w + c w^2 through the last k points, k = 3 ... n.

The estimate is the linear fit through the last two points (the two largest chi). The error bar is the larger of
(a) the spread of the fits, max |a_fit - estimate| over the family, and (b) half the extrapolation distance
|E(largest chi) - estimate| (the whole distance when only two points are usable: then there is no spread). Every
fit is returned, so a reader can apply another rule. The rule was set on measured ramps (24-site triangular YC4
against exact energies, TeNPy and block2, U(1) and SU(2): there the energy error falls like w^1.3, so fits over a
long window overshoot below the exact energy, and the line through the last two points is the best of the family;
the bar covered the exact value in 27 of 29 windows, the two misses on a 16-site cluster too small to be
asymptotic). The variational energy at the largest chi, ``E_best``, is an upper bound on the exact energy of a
converged run and is returned too.

Only stages whose last sweep ran with the mixer off are used: the mixer (subspace expansion, block2's noise)
inflates the discarded weight. Each stage also records ``dE_last``, its energy change over its last two sweeps.

Settled stages. The fits assume every stage's energy is converged at its chi; a stage that is still moving between
sweeps sits above its converged energy by an unknown amount, and the line through such stages has no reliable bar.
A used stage is *unsettled* when |dE_last| > ``settle_frac`` x |E(previous stage) - E(stage)| (default 1 %: the
stage still moves, per sweep, by more than 1 % of the step that its chi gained). The record then has ``settled``
False and lists the stages in ``unsettled``; E0 and the bar are still returned, but they are not to be trusted
(the scan protocol flags such points). Measured: on the 24-site triangular YC4, the
kagome YC8 and the triangular YC6 ramps every used stage has a ratio below 1e-3, and the bar covered the exact value
where one is known; on the 24-site BFG kagome cylinder at Delta = 4 (a glassy model: TeNPy and block2 still moving
by 1e-5 to 2e-4 per sweep) the ratios reach 0.04-0.12 and the bar missed ED by up to 1.7 bars: the flag catches it.
"""
from __future__ import annotations

import numpy as np

from .backends import Schedule


def trunc_ramp(chis, sweeps_per_stage=4, mixer=1e-5, mixer_stages=1, **kw) -> Schedule:
    """A finite-DMRG schedule for truncation analysis: ``sweeps_per_stage`` sweeps at each chi of ``chis``, the
    mixer on for every sweep of the first ``mixer_stages`` stages and off afterwards (so the later stages give clean
    discarded weights)."""
    chis = [int(c) for c in chis]
    if sorted(chis) != chis or len(set(chis)) != len(chis):
        raise ValueError("trunc_ramp: chis must increase strictly")
    if sweeps_per_stage < 2:
        raise ValueError("trunc_ramp: at least 2 sweeps per stage (the last two give the stage's convergence)")
    chi = [c for c in chis for _ in range(sweeps_per_stage)]
    return Schedule(chi=chi, mixer=mixer, mixer_sweeps=sweeps_per_stage * max(0, int(mixer_stages)), **kw)


def stages(sweeps, mixer_sweeps=0):
    """One point per chi stage (a run of consecutive sweeps at the same chi): the last sweep's energy and discarded
    weight, the energy change over the stage's last two sweeps, and whether that last sweep ran with the mixer
    (the sweep record's ``mixer`` when it has one, as runs with chi-stage options do; else sweep index <=
    ``mixer_sweeps``)."""
    out = []
    k = 0
    while k < len(sweeps):
        j = k
        while j + 1 < len(sweeps) and sweeps[j + 1]["chi_target"] == sweeps[k]["chi_target"]:
            j += 1
        last = sweeps[j]
        out.append({"chi": int(last["chi_target"]), "E": float(last["energy"]),
                    "w": float(last["max_discarded_weight"]), "n_sweeps": j - k + 1,
                    "dE_last": float(last["energy"] - sweeps[j - 1]["energy"]) if j > k else None,
                    "mixer": bool(last["mixer"]) if "mixer" in last else j + 1 <= mixer_sweeps})
        k = j + 1
    return out


def _fit(w, E, deg):
    A = np.vander(np.asarray(w, float), deg + 1, increasing=True)
    coef, *_ = np.linalg.lstsq(A, np.asarray(E, float), rcond=None)
    return [float(c) for c in coef]


def monotone_tail(points):
    """The longest run of points (ordered by chi) ending at the largest chi over which w decreases strictly and E
    does not increase."""
    pts = sorted(points, key=lambda p: p["chi"])
    k = len(pts) - 1
    while k > 0 and pts[k - 1]["w"] > pts[k]["w"] and pts[k - 1]["E"] >= pts[k]["E"]:
        k -= 1
    return pts[k:]


def settle_ratios(points, used):
    """For each point of ``used`` that has a predecessor in ``points`` (both ordered by chi, dicts with "chi", "E" and
    optionally "dE_last"): |dE_last| / |E(previous) - E|, None where dE_last is unknown or the step is zero."""
    allp = sorted(points, key=lambda p: p["chi"])
    out = []
    for p in used:
        k = next(i for i, q in enumerate(allp) if q is p)
        if k == 0:
            continue
        d, step = p.get("dE_last"), abs(allp[k - 1]["E"] - p["E"])
        out.append({"chi": p["chi"], "ratio": abs(d) / step if d is not None and step > 0 else None})
    return out


def extrapolate(points, n_fit=4, distance_fraction=0.5, settle_frac=0.01):
    """Extrapolate E to w = 0 over the last ``n_fit`` points of the monotone tail of ``points`` (dicts with "E", "w",
    "chi", optionally "dE_last"). Returns {"E0", "error", "spread", "distance", "E_best", "fits", "points",
    "n_used", "dropped", "monotone", "settled", "unsettled", "settle_ratios"}; None when fewer than 2 points are
    usable. ``monotone``: every given point is in the tail. ``settled``: no used stage is still moving by more than
    ``settle_frac`` of its step from the previous stage (module docstring); ``unsettled`` lists the chi of those
    that are."""
    allp = sorted(points, key=lambda p: p["chi"])
    tailp = monotone_tail(allp)
    pts = tailp[-int(n_fit):]
    if len(pts) < 2:
        return None
    w = [p["w"] for p in pts]
    E = [p["E"] for p in pts]
    n = len(pts)
    fits = []
    for k in range(2, n + 1):
        c = _fit(w[-k:], E[-k:], 1)
        fits.append({"kind": "linear", "k": k, "E0": c[0], "coef": c})
    for k in range(3, n + 1):
        c = _fit(w[-k:], E[-k:], 2)
        fits.append({"kind": "quadratic", "k": k, "E0": c[0], "coef": c})
    est = fits[0]["E0"]
    spread = max(abs(f["E0"] - est) for f in fits)
    E_best = E[-1]
    distance = abs(E_best - est)
    error = max(spread, (distance_fraction if n > 2 else 1.0) * distance)
    ratios = settle_ratios(allp, pts)
    unsettled = [r["chi"] for r in ratios if r["ratio"] is not None and r["ratio"] > settle_frac]
    return {"E0": est, "error": error, "spread": spread, "distance": distance,
            "distance_fraction": distance_fraction, "E_best": E_best, "fits": fits, "points": pts, "n_used": n,
            "dropped": [p["chi"] for p in allp if p not in tailp], "monotone": len(tailp) == len(allp),
            "settled": not unsettled, "unsettled": unsettled, "settle_ratios": ratios, "settle_frac": settle_frac}


def analyse(gs, n_fit=4, distance_fraction=0.5, settle_frac=0.01):
    """Truncation analysis of a finite GroundState run on a ramp (``gs.extra["schedule"]`` gives the chi targets and
    the mixer window). Uses the stages whose last sweep ran without the mixer. Returns the ``extrapolate`` record
    plus "stages" (all of them) and "unused" (why a stage was left out); None if fewer than 2 stages are usable."""
    sch = gs.extra.get("schedule") or {}
    targets = sch.get("chi") or []
    def target(s):       # the schedule entry of a sweep: "entry" when a stage may have stopped early, else its number
        k = int(s.get("entry", s["sweep"])) - 1
        return int(targets[k]) if k < len(targets) else int(s["chi"])
    sw = [dict(s, chi_target=target(s)) for s in gs.sweeps]
    st = stages(sw, mixer_sweeps=int(sch.get("mixer_sweeps") or 0))
    usable = [p for p in st if not p["mixer"] and p["n_sweeps"] >= 2]
    res = extrapolate(usable, n_fit=n_fit, distance_fraction=distance_fraction, settle_frac=settle_frac)
    if res is None:
        return {"E0": None, "error": None, "stages": st, "note": "fewer than 2 stages without the mixer"}
    res["stages"] = st
    res["unused"] = [{"chi": p["chi"], "why": "mixer on" if p["mixer"] else "one sweep"} for p in st
                     if p not in usable]
    return res
