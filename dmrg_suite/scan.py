"""Scan protocol: every parameter point of a scan run from several starts on the same chi ramp, with a hysteresis flag.

For an ordered list of specs (the scan parameter increasing), each point gets

- ``cold`` starts: the schedule as given, with each entry of ``cold`` overriding its ``init`` and ``seed``;
- a forward warm start: from the forward state of the previous point (the first point's forward state is its
  lowest-energy cold start), so a state can be carried across a transition;
- a backward warm start: likewise from the next point, walking the scan backwards.

Every start runs the same schedule (the warm start's MPS is truncated to the schedule's first chi, then ramped like the
others), and gets a truncation analysis (``truncation.analyse``) when the schedule allows it. A point is flagged
(``hysteresis``) when two starts disagree beyond their truncation error bars:
|E0_a - E0_b| > err_a + err_b + floor, with E0 the extrapolated energy (the last sweep's energy and err = 0 when
no extrapolation is possible) and ``floor = floor_rel * max(1, |E|)`` (solver tolerance). The flag means: at least one
start is not the ground state at its chi (a metastable or unconverged state); the lowest energy is reported as
``best``. A point also lists in ``unsettled`` the starts whose truncation analysis found a chi stage still moving
between sweeps (``truncation`` module: their bars are not to be trusted, so an absent hysteresis flag proves
nothing for them).

Reproducible starts: block2's cold starts are random MPS seeded by the ``seed`` of each ``cold`` entry (give each
entry its own seed; every seed, 0 included, repeats exactly). TeNPy's cold starts are product states (``init`` "neel",
"random" with a seed, or a list of S^z values).
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

from . import provenance
from . import run as _run

DEFAULT_COLD = {"tenpy": ({"init": "neel", "seed": 1},), "block2": ({"init": "random", "seed": 1},)}


def _summary(gs, kind, **kw):
    tr = gs.extra.get("truncation") or {}
    E0, err = tr.get("E0"), tr.get("error")
    return {"kind": kind, **kw, "E": gs.energy, "E0": E0 if E0 is not None else gs.energy,
            "error": err if err is not None else 0.0, "extrapolated": E0 is not None,
            "last_w": gs.sweeps[-1]["max_discarded_weight"], "wall_s": gs.wall_s,
            "truncation": {k: tr.get(k) for k in ("E0", "error", "spread", "distance", "monotone", "n_used",
                                                  "settled", "unsettled")}
            if tr else None,
            "settled": tr.get("settled", True) if tr else True,
            "dE_last_sweep": gs.sweeps[-1]["energy"] - gs.sweeps[-2]["energy"] if len(gs.sweeps) > 1 else None}


def flag(starts, floor_rel=1e-10):
    """(hysteresis, worst pair): whether any two starts disagree beyond their error bars plus the floor."""
    worst, bad = None, False
    for a in range(len(starts)):
        for b in range(a + 1, len(starts)):
            sa, sb = starts[a], starts[b]
            d = abs(sa["E0"] - sb["E0"])
            allowed = sa["error"] + sb["error"] + floor_rel * max(1.0, abs(sa["E0"]))
            r = {"pair": [sa["kind"], sb["kind"]], "dE0": d, "allowed": allowed, "ratio": d / allowed}
            if worst is None or r["ratio"] > worst["ratio"]:
                worst = r
            bad |= d > allowed
    return bad, worst


def scan(specs, values, backend="tenpy", schedule=None, symmetry="U1:Sz", sector=0, cold=None, warm=True,
         truncation=None, threads=None, floor_rel=1e-10, out=None, allow_dirty=False, config=None):
    """Run the protocol over ``specs`` (ordered along the scan parameter, whose values ``values`` label the points).
    Returns {"points": [...], "provenance": ...}; with ``out`` (a file) also writes it as JSON. ``truncation``: the
    options of ``truncation.analyse`` ({} for the defaults; None skips the analysis, every error bar is then 0)."""
    if schedule is None:
        raise ValueError("scan: give the schedule (every start runs it; e.g. truncation.trunc_ramp)")
    if len(specs) != len(values) or not specs:
        raise ValueError("scan: one value per spec, at least one point")
    if len({s.N for s in specs}) != 1:
        raise ValueError("scan: every point must have the same number of sites")
    cold = list(cold if cold is not None else DEFAULT_COLD.get(backend, ({"seed": 1},)))
    if not cold:
        raise ValueError("scan: at least one cold start")
    rec = provenance.start(specs[0], _run.get_backend(backend), schedule, allow_dirty=allow_dirty,
                           config=dict(config or {}, scan_values=list(values), cold=cold, warm=warm),
                           check_dirty=out is not None)
    rec["model_hashes"] = [s.hash() for s in specs]
    n = len(specs)
    points = [{"value": values[i], "model_hash": specs[i].hash(), "starts": []} for i in range(n)]
    keep_ends = warm and n > 1
    ends = {}

    def one(i, sch, psi0=None, keep=False):
        gs, _, _ = _run.ground_state(specs[i], backend, sch, symmetry=symmetry, sector=sector, threads=threads,
                                     psi0=psi0, keep_state=keep, truncation=truncation)
        return gs

    t0 = time.time()
    for i in range(n):
        at_end = keep_ends and i in (0, n - 1)
        for c, ov in enumerate(cold):
            sch = dataclasses.replace(schedule, **ov)
            gs = one(i, sch, keep=at_end)
            points[i]["starts"].append(_summary(gs, "cold", **ov))
            if at_end:      # a warm chain starts from the lowest cold start at its end
                if i not in ends or gs.energy < ends[i][0]:
                    if i in ends:
                        _discard(ends[i][1])
                    ends[i] = (gs.energy, gs.psi, c)
                else:
                    _discard(gs.psi)
    if keep_ends:
        for direction, order in (("warm_fwd", range(1, n)), ("warm_bwd", range(n - 2, -1, -1))):
            end = 0 if direction == "warm_fwd" else n - 1
            prev = ends[end][1]
            for i in order:
                last = i == order[-1]
                gs = one(i, schedule, psi0=prev, keep=not last)
                points[i]["starts"].append(_summary(gs, direction, origin=i - 1 if direction == "warm_fwd" else i + 1,
                                                    chain_start=ends[end][2]))
                if prev is not ends[end][1]:
                    _discard(prev)
                prev = gs.psi if not last else None
        for _, psi, _ in ends.values():
            _discard(psi)
    for p in points:
        p["hysteresis"], p["worst_pair"] = flag(p["starts"], floor_rel)
        p["unsettled"] = [s["kind"] for s in p["starts"] if not s["settled"]]
        best = min(p["starts"], key=lambda s: s["E"])
        p["best"] = {"kind": best["kind"], "E": best["E"], "E0": best["E0"], "error": best["error"]}
    provenance.finish(rec)
    res = {"schema": "dmrg_suite.scan/1", "backend": backend, "symmetry": symmetry, "sector": sector,
           "schedule": schedule.to_dict(), "truncation": truncation, "floor_rel": floor_rel, "wall_s": time.time() - t0,
           "points": points, "provenance": rec}
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(res, indent=1, default=str))
        tmp.replace(out)
    return res


def _discard(psi):
    if psi is not None and hasattr(psi, "discard"):
        psi.discard()
