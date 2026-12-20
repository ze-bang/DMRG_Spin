"""Anyon data of a gapped 2D phase from iDMRG ground states on infinite cylinders: one state per anyon flux, the
topological entanglement entropy gamma, and the modular T and S matrices.

Sectors. On an infinite cylinder a topologically ordered phase has one minimally entangled ground state per anyon type
(the anyon flux a threading the cylinder), and iDMRG from a product state tends to one of them. ``sectors`` reaches
them in two ways: by the start state (``starts``: the loop values of a toric code, the winding parity W of the kagome
models) and by inserting one flux quantum through the cylinder (``flux_ramp``; in a Z2 liquid whose spinons carry half
a unit of S^z this adds a vison). A label is a tuple of signs, one per Z2 choice; labels fuse by multiplying entrywise,
and the all-plus label is called the vacuum (which boson is *the* vacuum is a convention of the labelling).

Topological entanglement entropy. S(Ly) = alpha Ly - gamma_a + (terms that vanish exponentially in Ly), gamma_a =
ln(D / d_a) (d_a: quantum dimension of a, D^2 = sum d_a^2; ln 2 for every anyon of the toric code), for the von Neumann
entropy S1 = -sum p ln p and the Renyi-2 entropy S2 = -ln sum p^2 alike, p the squared Schmidt values of the cut
between two columns (``entropies``; the same cut at every Ly). Each entropy is extrapolated in chi with an error bar
(``extrapolate_entropy``), then ``tee`` fits the circumferences, per sector.

A superposition of sectors has S larger by up to ln(number of sectors), which fakes a smaller gamma. Such a state is
non-injective: its transfer matrix has a second eigenvalue of modulus 1 (``purity``). ``tee`` and ``modular`` refuse
it, and a state whose loop operators (``loops``) no longer match its label, at the end or at any chi stage the
extrapolation uses: iDMRG can leave the sector it started in, even where H conserves the loops (the toric code from a
product state at Ly = 3 in a one-column cell, or at Ly = 6 in fields; a model whose loops are not conserved). The
remedy: solve the first chi on the model with the sector pinned (``pinned``, which ``sectors`` uses by itself), then
continue under the full Hamiltonian (``solve(prepare=...)``), with a first chi large enough to hold the state (about
2^(Ly+1) for a toric code: released at a smaller chi, the state left its sector).

Modular matrices. T_aa = e^{2 pi i (h_a - h_vacuum)} from the momentum polarization of each sector
(``infinite.momentum_polarization``). S is *inferred* from the spins and the (abelian) fusion rules of the labels, or
*measured* from the overlaps of the sector states closed on an Ly x Ly torus with their rotated copies
(``rotation_overlaps``; Zhang, Grover, Turner, Oshikawa, Vishwanath 2012; Cincio, Vidal 2013). Every S carries its label.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from . import infinite as I
from . import lattice as L
from . import model as M
from . import provenance, run, truncation
from .backends import Schedule

TWO_PI = 2 * np.pi
log = logging.getLogger(__name__)      # progress lines (flux_ramp; dmrg_suite._log)


class SuperpositionError(ValueError):
    """The state is a superposition of flux sectors: its entropy is not that of a minimally entangled state."""


# ---- one state: entropies at the column cut, purity ---------------------------------------------------------------
def entropies(psi, sites_per_column: int) -> dict:
    """von Neumann (``vn``) and Renyi-2 (``renyi2``) entropy of the cuts between columns, averaged over the unit cell's
    column boundaries; ``spread`` is the largest difference between them (0 for a state invariant under translation
    along the cylinder)."""
    vn, r2 = [], []
    for i in range(0, psi.L, sites_per_column):
        p = np.asarray(psi.get_SL(i), dtype=float) ** 2
        p = p[p > 0] / p.sum()
        vn.append(float(-np.sum(p * np.log(p))))
        r2.append(float(-np.log(np.sum(p ** 2))))
    return {"vn": float(np.mean(vn)), "renyi2": float(np.mean(r2)),
            "spread": float(max(max(vn) - min(vn), max(r2) - min(r2)))}


def purity(psi, ncol: int = 1, tol: float = 1e-4) -> dict:
    """Is this a single sector? The second eigenvalue eta2 of the transfer matrix of one unit cell: |eta2| > 1 - tol
    flags a superposition (also any other cat state). ``xi``: the correlation length in columns."""
    try:
        sp = I.transfer_spectrum(psi, dsz=(0,), n=2, cell_length=ncol)[0]
    except ValueError as err:        # canonical form fails on a non-injective state
        return {"superposition": True, "eta2": None, "xi": None, "error": repr(err)}
    if sp.get("error") or not sp["abs_eta"]:
        return {"superposition": False, "eta2": 0.0, "xi": 0.0, "error": sp.get("error")}
    eta2 = sp["abs_eta"][0] / abs(complex(*sp["leading"]))
    return {"superposition": bool(eta2 > 1 - tol), "eta2": float(eta2), "xi": float(sp["xi"][0])}


def left_sz(psi, sites_per_column: int) -> float:
    """<S^z left of a column boundary>, averaged over the unit cell's column boundaries, in the MPS's charge convention
    (a constant offset is arbitrary; its changes are the S^z pumped along the cylinder)."""
    out = []
    for i in range(0, psi.L, sites_per_column):
        q = psi.get_B(i, form=None).get_leg("vL").to_qflat()
        p = np.asarray(psi.get_SL(i), dtype=float) ** 2
        out.append(float(np.sum(p * q[:, 0]) / p.sum() / 2) if q.shape[1] else 0.0)
    return float(np.mean(out))


# ---- sectors ------------------------------------------------------------------------------------------------------
@dataclass
class Sector:
    """One flux sector's ground state with what was measured on it. ``stages``: one record per chi."""
    label: tuple
    spec: Any
    stages: list
    psi: Any = field(default=None, repr=False)
    psi_first: Any = field(default=None, repr=False)   # the state after the first chi (where a flux ramp starts)
    purity: dict = field(default_factory=dict)
    mp: dict = field(default_factory=dict)
    flux: dict = field(default_factory=dict)        # how a flux quantum was inserted, if one was
    entropy: dict = field(default_factory=dict)     # {"vn": {"S", "error", ...}, "renyi2": ...}, extrapolated in chi
    commit: tuple = ()

    @property
    def Ly(self) -> int:
        return int(self.spec.lattice["Ly"])

    def to_dict(self) -> dict:
        return {"label": list(self.label), "Ly": self.Ly, "model": self.spec.name, "model_hash": self.spec.hash(),
                "params": self.spec.params, "stages": self.stages, "purity": self.purity, "mp": self.mp,
                "flux": self.flux, "entropy": self.entropy, "suite_commit": list(self.commit)}


def starts(spec) -> dict:
    """{label: (spec, start product state)} for the sectors a start state can pick."""
    lat, p = spec.lattice, spec.params
    if spec.name.startswith(("toric_code_", "kagome_toric_code_")):
        kag = lat["kind"] == "kagome"
        build = M.kagome_toric_code_cylinder if kag else M.toric_code_cylinder
        start = M.kagome_toric_code_start if kag else M.toric_code_start
        kw = {k: p[k] for k in ("Je", "Jm", "hz", "hx", "mu")}
        return {s: (build(lat["Ly"], lat["ncol"], sectors=s, **kw), start(lat["Ly"], lat["ncol"], s))
                for s in product((1, -1), repeat=2)}
    if p.get("builder") in ("bfg_cylinder", "bfg_ring_cylinder"):
        return {(W,): (spec, M.hexagon_rule_start(lat["Ly"], lat["ncol"], W)) for W in (1, -1)}
    raise ValueError(f"starts: no start states known for {spec.name!r}; pass your own {{label: (spec, start)}}")


def pinned(spec, label, mu=1.0):
    """The model ``spec`` with its flux sector ``label`` pinned, or None when it has no exact pin. The toric codes
    (square and kagome) conserve their loops, and the pin -mu sum_x [s_z W_z(x) + s_x W_x(x)] commutes with H: the
    lowest state in the sector is then the ground state, with the same entanglement as without the pin. ``sectors``
    solves the first chi on it and releases the pin for the stages it records: from a product state an unpinned iDMRG
    leaves the sector in its first (cold) stage although H conserves the loops (toric code with fields 0.2 at Ly = 6,
    the start (+1, -1) read <W_x> = 1e-5 after the first chi, then relaxed to the vacuum). For a spec with terms added to a toric code (a field that breaks the loops), this is the
    builder's model without them, pinned: a preparation, from which ``solve(spec, ..., prepare=...)`` continues under
    the full H."""
    if not spec.name.startswith(("toric_code_", "kagome_toric_code_")) or spec.params.get("mu"):
        return None
    lat, p = spec.lattice, spec.params
    build = M.kagome_toric_code_cylinder if lat["kind"] == "kagome" else M.toric_code_cylinder
    return build(lat["Ly"], lat["ncol"], sectors=tuple(label), mu=mu, **{k: p[k] for k in ("Je", "Jm", "hz", "hx")})


def _symmetry(spec):
    return "U1:Sz" if "U1:Sz" in spec.symmetry else None


def solve(spec, label, chi, start="neel", psi0=None, sweeps=40, mixer=1e-5, measure=True, prepare=None,
          engine="tenpy", engine_options=None, **schedule) -> Sector:
    """One sector: iDMRG at each bond dimension of ``chi`` in turn (increasing; each continues the previous state), the
    column-cut entropies and the loops (``loops``) at each, then (``measure``) purity and momentum polarization of the
    last state. ``sweeps``: sweeps per chi, the mixer on for the first half of them at the first chi and for a quarter
    afterwards (TeNPy checks every 10 sweeps). ``schedule``: other ``backends.Schedule`` fields (``E_tol``, ``cutoff``,
    ...).

    ``prepare``: a spec solved first, cold from ``start`` at chi[0] (e.g. ``pinned``: the model with its sector pinned);
    every recorded stage then continues its state under ``spec`` (the preparation is in ``stages[0]["prepared"]``).
    The first chi must already hold the state: released at a chi below what the bonds inside a column need, iDMRG left
    the sector (toric code with a field 0.1 on every edge at Ly = 5 in a 2-column cell: <W_x> fell from -1 to 1e-5 at
    chi 32, with or without the mixer, then took either sign at chi 64; a toric code needs about 2^(Ly+1)).

    ``engine``: "tenpy" (TeNPy's iDMRG on the CPU, the default) or "itensors-gpu" / "itensors" (``infinite_gpu``: the
    same iDMRG on a GPU / on the CPU through ITensors; the states are TeNPy iMPS either way); ``engine_options``:
    keywords of ``infinite_gpu.ground_state`` (``options``, ``checkpoint``, ``threads``, ...). On the ITensors engines
    a stage's run records one row per sweep (``infinite_gpu``)."""
    lat = spec.lattice
    cs = lat["sites_per_column"]
    lp = loops(spec)
    prep = None
    if prepare is not None:
        if psi0 is not None:
            raise ValueError("solve: prepare and psi0 exclude each other")
        p = solve(prepare, label, list(chi)[:1], start=start, sweeps=sweeps, mixer=mixer, measure=False, engine=engine,
                  engine_options=engine_options, **schedule)
        psi0 = p.psi
        prep = {"model": prepare.name, "model_hash": prepare.hash(), "chi": int(chi[0]), "E": p.stages[0]["E"],
                "loops": p.stages[0].get("loops"), "vn": p.stages[0]["vn"]}
    psi, stages, first = psi0, [], None
    for k, c in enumerate(chi):
        cold = k == 0 and psi0 is None
        kw = {"cutoff": 1e-10, "degeneracy_tol": 1e-8, **schedule}
        sch = Schedule(chi=[int(c)] * sweeps, mixer=mixer, mixer_sweeps=sweeps // (2 if cold else 4), init=start, **kw)
        t0 = time.time()
        retry = None
        if engine != "tenpy":
            gs = _ground_other(engine, engine_options, spec, sch, psi)
        else:
            try:
                gs, _, _ = run.ground_state(spec, "tenpy", sch, symmetry=_symmetry(spec), psi0=psi)
            except ValueError as err:
                # TeNPy's Lanczos stops when the two-site guess has zero norm, which a cold iDMRG start can produce
                # (toric code at odd Ly): retry once with a 100 x stronger mixer (it can move the state to another
                # sector, which the loop check then reports)
                if "Norm of self.psi0 too small" not in str(err):
                    raise
                retry = {"error": str(err), "mixer": 100 * mixer}
                sch = Schedule(**{**sch.to_dict(), "mixer": 100 * mixer})
                gs, _, _ = run.ground_state(spec, "tenpy", sch, symmetry=_symmetry(spec), psi0=psi)
        psi = gs.psi
        first = psi if k == 0 else first
        last, prev = gs.sweeps[-1], gs.sweeps[-2] if len(gs.sweeps) > 1 else None
        stages.append({"chi": int(c), "chi_used": int(max(psi.chi)), "E": gs.energy, "w": last["max_discarded_weight"],
                       "dE_last": last["energy"] - prev["energy"] if prev else None,
                       "dS_last": last["entropy"] - prev["entropy"] if prev else None,
                       "n_sweeps": gs.extra["n_sweeps"], "wall_s": time.time() - t0, **entropies(psi, cs)})
        if lp:
            stages[-1]["loops"] = [float(np.real(I.string_expectation(psi.copy(), op))) for op in lp]
        if retry:
            stages[-1]["retried"] = retry
    if prep:
        stages[0]["prepared"] = prep
    sec = Sector(tuple(label), spec, stages, psi, first, commit=provenance.suite_commit())
    sec.entropy = {kind: extrapolate_entropy(stages, kind) for kind in ("vn", "renyi2")}
    if measure:
        _measure(sec)
    return sec


def _ground_other(engine, engine_options, spec, sch, psi):
    """One chi stage on an ITensors engine (``infinite_gpu``)."""
    if engine not in ("itensors-gpu", "itensors"):
        raise ValueError(f"engine must be 'tenpy', 'itensors-gpu' or 'itensors', not {engine!r}")
    from . import infinite_gpu
    return infinite_gpu.ground_state(spec, sch, symmetry=_symmetry(spec), psi0=psi,
                                     device="gpu" if engine == "itensors-gpu" else "cpu", **(engine_options or {}))


def loops(spec) -> list:
    """The loop operators around the cylinder whose signs the sector labels of ``starts`` name, one per label entry, as
    [(op, site), ...] in column 0 (Pauli matrices): (W_z, W_x) of the toric codes, the winding parity of the kagome
    models (prod 2 S^z over ``spec.lattice["cut"]``). [] for other specs."""
    lat = spec.lattice
    if spec.name.startswith("toric_code_"):
        return list(M.toric_code_loops(lat["Ly"]))
    if spec.name.startswith("kagome_toric_code_"):
        cs = lat["sites_per_column"]
        return [[("Sigmaz", i) for i in range(cs) if i % 3 == 1], [("Sigmaz", i) for i in range(cs) if i % 3 != 1]]
    if "cut" in lat:
        return [[("Sigmaz", i) for i in lat["cut"]]]
    return []


def _loops_ok(vals, label):
    """Do the loop values have the label's signs? None when one is too small to tell (|<W>| < 0.1)."""
    n = min(len(vals), len(label))
    ok = [None if abs(v) < 0.1 else bool(np.sign(v) == label[k]) for k, v in enumerate(vals[:n])]
    return None if None in ok else all(ok)


def _measure(sec: Sector):
    sec.purity = purity(sec.psi, sec.spec.lattice["ncol"])
    lp = loops(sec.spec)
    if lp and not sec.purity["superposition"]:
        vals = [float(np.real(I.string_expectation(sec.psi.copy(), op))) for op in lp]
        sec.purity["loops"] = vals
        sec.purity["label_ok"] = _loops_ok(vals, sec.label)
    # the chi stages the entropy extrapolation uses (the last three) must all be in the sector: a ladder that passes
    # through another sector (or a superposition) on its way has entropy steps that are not truncation
    used = [_loops_ok(st["loops"], sec.label) for st in sec.stages[-3:] if st.get("loops")]
    if used:
        sec.purity["stages_ok"] = False if False in used else (None if None in used else True)
    if sec.purity["superposition"]:
        sec.mp = {"error": "superposition of sectors"}
        return
    mp = I.momentum_polarization(sec.psi.copy(), sec.spec.lattice["Ty"], sec.Ly)
    sec.mp = {k: v for k, v in mp.items() if k != "legacy"}


def sectors(spec, chi, flux=False, nphi=8, only=None, out=None, pin=True, **kw) -> dict:
    """Every flux sector of ``spec`` that start states (``starts``; or pass such a dict as ``spec``) and, with
    ``flux``, one inserted flux quantum can reach: {label: Sector}. With ``flux`` every label gains a last entry: +1
    without, -1 with the flux quantum. It is inserted exactly (an on-site rotation) where the model conserves the S^z
    dipole around the cylinder (``bfg_ring_cylinder``), else by ``flux_ramp`` in ``nphi`` steps at the smallest chi,
    after which the state runs through the same ``chi``. ``only``: a list of start labels. ``out``: a JSON file,
    rewritten after every sector (everything but the states). ``pin``: where the model has an exact pin (``pinned``:
    the toric codes without one), the first chi is solved on the pinned model and the recorded stages on ``spec``.
    ``chi`` should start where the state is held: about 2^(Ly+1) for a toric code (``solve``). Other keywords go to
    ``solve``."""
    table = spec if isinstance(spec, dict) else starts(spec)
    secs = {}

    def keep(s):
        secs[s.label] = s
        if out is not None:
            p = Path(out)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + f".tmp{os.getpid()}")
            tmp.write_text(json.dumps([x.to_dict() for x in secs.values()], indent=1, default=float))
            os.replace(tmp, p)
    for label, (sp, start) in table.items():
        if only is not None and tuple(label) not in {tuple(x) for x in only}:
            continue
        prep = pinned(sp, label) if pin and "prepare" not in kw else None
        pkw = {"prepare": prep} if prep is not None else {}
        if not flux:
            keep(solve(sp, label, chi, start=start, **pkw, **kw))
            continue
        base = solve(sp, tuple(label) + (1,), chi, start=start, **pkw, **kw)
        keep(base)
        if sp.params.get("builder") == "bfg_ring_cylinder":
            keep(insert_flux_quantum(base))
        else:
            rmp = flux_ramp(sp, base.psi_first, nphi=nphi, chi=chi[0],
                            **{k: v for k, v in kw.items() if k not in ("measure", "prepare")})
            s = solve(sp, tuple(label) + (-1,), chi, psi0=rmp.pop("psi"), **{k: v for k, v in kw.items() if k != "prepare"})
            s.flux = {"method": "ramp", **rmp}
            _distinct(s, base)
            keep(s)
    return secs


def insert_flux_quantum(sec: Sector) -> Sector:
    """2 pi flux through a model that conserves the S^z dipole around the cylinder: the on-site rotation
    ``model.flux_gauge`` maps the ground state to another one of the same H, with the same energy and Schmidt values."""
    psi = apply_phases(sec.psi, M.flux_gauge(sec.spec, TWO_PI))
    new = Sector(sec.label[:-1] + (-sec.label[-1],), sec.spec, [dict(s) for s in sec.stages], psi,
                 entropy=sec.entropy, commit=sec.commit)
    new.flux = {"method": "gauge"}
    _measure(new)
    _distinct(new, sec)
    return new


def _distinct(new: Sector, base: Sector, tol=1e-6):
    """Record how far the flux state is from the state it came from: |<base|new>| per unit cell, and ``distinct``
    False when it is 1 within ``tol`` (the flux quantum gave back the same state, or one no local measurement tells
    apart: then it is not a new sector, and ``modular`` refuses it)."""
    ov = float(abs(new.psi.overlap(base.psi, understood_infinite=True)))
    new.flux.update(overlap_per_cell=ov, distinct=bool(ov < 1 - tol))


def apply_phases(psi, angles):
    """prod_j exp(-i angle_j S^z_j) |psi> (``angles``: one per site of the unit cell); Schmidt values unchanged."""
    import tenpy.linalg.np_conserved as npc
    psi = _complex(psi)
    for i, a in enumerate(angles):
        site = psi.sites[i]
        sz = np.real(np.diag(site.get_op("Sz").to_ndarray()))
        U = npc.Array.from_ndarray(np.diag(np.exp(-1j * a * sz)), [site.leg, site.leg.conj()], labels=["p", "p*"])
        form = psi.form[i]
        B = npc.tensordot(U, psi.get_B(i, form=None), axes=["p*", "p"])
        psi.set_B(i, B, form=form)
    return psi


def _complex(psi):
    psi = psi.copy()
    for i in range(psi.L):
        psi.set_B(i, psi.get_B(i, form=None).astype(np.complex128), form=psi.form[i])
    return psi


def flux_ramp(spec, psi, nphi=8, chi=256, phi_end=TWO_PI, sweeps=30, mixer=1e-5, engine="tenpy", engine_options=None,
              **schedule) -> dict:
    """Adiabatic flux insertion: from the ground state ``psi`` at flux 0, iDMRG at phi = phi_end k / nphi, k = 0 ...
    nphi, each started from the state before. ``spec``: an infinite cylinder that ``model.with_flux`` knows, or a
    function phi -> spec. The flux sits on the bonds that cross a seam, so H(2 pi) = H(0) and the overlap with the start
    state means something at phi = 0 mod 2 pi only (in between the state also carries the seam's gauge). Returns
    {"rows": [...], "psi": last state}; a row: ``phi``, ``E`` (per site), ``vn``, ``renyi2`` (column cut),
    ``sz_pumped`` (S^z moved across the cut since phi = 0: the Hall response, 0 in a time-reversal-invariant state),
    ``overlap`` (modulus per unit cell with the state at phi = 0), and the run's ``dE_last`` and ``w``. Each step writes
    an INFO line on the ``dmrg_suite`` logger when it is done (its iDMRG run writes one per sweep; ``dmrg_suite._log``
    says how to show them). ``engine``, ``engine_options``: as in ``solve`` (the steps on a GPU: "itensors-gpu")."""
    build = spec if callable(spec) else (lambda phi: M.with_flux(spec, phi))
    psi, start, rows = _complex(psi), None, []
    for k in range(nphi + 1):
        phi = phi_end * k / nphi
        sp = build(phi)
        kw = {"cutoff": 1e-10, "degeneracy_tol": 1e-8, **schedule}
        sch = Schedule(chi=[int(chi)] * sweeps, mixer=mixer, mixer_sweeps=sweeps // 3, **kw)
        if engine != "tenpy":
            gs = _ground_other(engine, engine_options, sp, sch, psi)
        else:
            gs, _, _ = run.ground_state(sp, "tenpy", sch, symmetry=_symmetry(sp), psi0=psi)
        psi = gs.psi
        if start is None:
            start = psi.copy()
        last, prev = gs.sweeps[-1], gs.sweeps[-2] if len(gs.sweeps) > 1 else None
        rows.append({"phi": float(phi), "E": gs.energy, **entropies(psi, sp.lattice["sites_per_column"]),
                     "sz_left": left_sz(psi, sp.lattice["sites_per_column"]), "overlap": float(abs(psi.overlap(start, understood_infinite=True))),
                     "chi": int(max(psi.chi)), "w": last["max_discarded_weight"],
                     "dE_last": last["energy"] - prev["energy"] if prev else None, "n_sweeps": gs.extra["n_sweeps"]})
        rows[-1]["sz_pumped"] = rows[-1]["sz_left"] - rows[0]["sz_left"]
        log.info("flux ramp step %d/%d: phi %.6f, E/site %.12f, chi %d, max discarded weight %.3e, %d sweeps, %.1f s",
                 k, nphi, phi, gs.energy, rows[-1]["chi"], rows[-1]["w"], rows[-1]["n_sweeps"], gs.wall_s)
    return {"rows": rows, "psi": psi}


# ---- topological entanglement entropy -----------------------------------------------------------------------------
def extrapolate_entropy(stages, kind="vn", noise_factor=10.0) -> dict:
    """The column-cut entropy at infinite chi, with an error bar, from the chi stages of a run (each stage at a larger
    chi than the one before, ideally doubling): the value at the largest chi, with the bar = the larger of the last two
    changes from one chi to the next, plus ``noise_factor`` x the largest sweep-to-sweep change of the last two stages.
    The rule was set on measured ramps (gapped XXZ chains at Delta = 1.5 and 2, spin ladders at J_rung = 0.4 and 1, the
    toric code in a field on every edge at Ly = 3 and 4; chi 8 to 384): its bar covered the value at the largest chi
    in 66 of 66 windows of three stages (median bar / miss 20), where extrapolating linearly in the discarded weight
    covered 47 and one chi step alone 57. An entropy need not grow
    monotonically with chi (the Renyi-2 entropy often does not), so no direction is assumed. With one stage there is
    no bar (None)."""
    S = [s[kind] for s in stages]
    noise = noise_factor * max((abs(s.get("dS_last") or 0.0) for s in stages[-2:]), default=0.0)
    steps = [abs(a - b) for a, b in zip(S[-3:], S[-2:])][-2:] if len(S) > 1 else []
    return {"S": S[-1], "error": max(steps) + noise if steps else None, "steps": steps, "noise": noise,
            "n_used": min(len(S), 3), "chi": [s["chi"] for s in stages[-3:]]}


def _line(p, q):
    """(alpha, gamma, error of gamma) of S = alpha Ly - gamma through two points (Ly, S, error)."""
    (x1, s1, e1), (x2, s2, e2) = p, q
    d = x2 - x1
    return (s2 - s1) / d, (x1 * s2 - x2 * s1) / d, float(np.hypot(x1 * e2, x2 * e1)) / d


def tee(data, min_error=0.0) -> dict:
    """Topological entanglement entropy from sectors at several circumferences: ``data`` = {Ly: {label: Sector}} (as
    ``sectors`` returns), or {label: {Ly: (S, error)}} for one entropy. Per sector and entropy:

    gamma and alpha of the line through the two largest Ly; ``error`` = the chi-extrapolation errors propagated, plus
    the finite-size error: the change of gamma when the line goes through the pair of circumferences before (the
    corrections fall exponentially in Ly, so that change bounds what is left). With only two circumferences there is no
    finite-size check: ``finite_size`` is None and the error is a lower bound. Raises SuperpositionError if a state is a
    superposition of sectors, and ValueError if an entropy has no error bar (run two or more chi)."""
    if not all(isinstance(k, (int, np.integer)) for k in data):
        return {lab: _tee_fit([(Ly, s, e) for Ly, (s, e) in sorted(d.items())], min_error) for lab, d in data.items()}
    out = {}
    for lab in sorted({x for d in data.values() for x in d}, reverse=True):
        secs = {Ly: d[lab] for Ly, d in sorted(data.items()) if lab in d}
        bad = [Ly for Ly, s in secs.items() if s.purity.get("superposition", True)]
        if bad:
            raise SuperpositionError(f"sector {lab}: the state at Ly = {bad} is a superposition of flux sectors (or was "
                                     "not measured); its entropy does not give gamma")
        moved = [Ly for Ly, s in secs.items() if s.purity.get("label_ok") is False]
        if moved:
            raise ValueError(f"sector {lab}: at Ly = {moved} the state's loops do not match its label (it left the sector "
                             "it started in): {" + "; ".join(f"{Ly}: {secs[Ly].purity['loops']}" for Ly in moved) + "}")
        passed = [Ly for Ly, s in secs.items() if s.purity.get("stages_ok") is False]
        if passed:
            raise ValueError(f"sector {lab}: at Ly = {passed} a chi stage that the entropy extrapolation uses was in "
                             "another sector (start the chi ladder higher): {" + "; ".join(
                                 f"{Ly}: {[(st['chi'], st.get('loops')) for st in secs[Ly].stages[-3:]]}"
                                 for Ly in passed) + "}")
        out[lab] = {}
        for kind in ("vn", "renyi2"):
            none = [Ly for Ly, s in secs.items() if s.entropy[kind]["error"] is None]
            if none:
                raise ValueError(f"sector {lab}: one chi only at Ly = {none}, so the entropy has no error bar")
            out[lab][kind] = _tee_fit([(Ly, s.entropy[kind]["S"], s.entropy[kind]["error"]) for Ly, s in secs.items()],
                                      min_error)
    return out


def _tee_fit(pts, min_error=0.0):
    if len(pts) < 2:
        raise ValueError("tee: at least two circumferences")
    alpha, gamma, err = _line(pts[-2], pts[-1])
    fs = None
    if len(pts) > 2:
        fs = abs(gamma - _line(pts[-3], pts[-2])[1])
    return {"gamma": float(gamma), "error": float(max(err + (fs or 0.0), min_error)), "alpha": float(alpha),
            "chi_error": float(err), "finite_size": None if fs is None else float(fs),
            "points": [[int(x), float(s), float(e)] for x, s, e in pts]}


# ---- modular matrices ---------------------------------------------------------------------------------------------
def fuse(a, b):
    return tuple(x * y for x, y in zip(a, b))


def mp_error(sec: Sector) -> float:
    """Error estimate of h - c/24 from one momentum polarization: (dev + Ly (eps + w) + Ly 1e-13) / (2 pi |z|), with z =
    sum_j w_j e^{i k_j} (``abs_rho_U``: the Schmidt-weighted mean of the phases of the translation around the cylinder),
    dev = ``ULy_dev_weighted`` (how far the phases Ly k_j are from one common value: >= Ly x the weighted mean error of
    a k_j), eps the truncation of the translated state (``trunc_err``) and w the discarded weight of the run's last
    sweep (errors of the weights w_j). An exact fixed point can have z = 0 (no phase: infinite error); far from one,
    |z| ~ e^{-alpha Ly} is small at large Ly yet its phase stays well defined, which is why the bound is relative."""
    mp = sec.mp
    if "h_minus_c24_mod1" not in mp:
        return float("inf")
    z = float(mp["abs_rho_U"])
    w = float(sec.stages[-1].get("w") or 0.0) if sec.stages else 0.0
    num = float(mp["ULy_dev_weighted"]) + sec.Ly * (float(mp.get("trunc_err") or 0.0) + w + 1e-13)
    return float(num / (TWO_PI * z)) if z > 0 else float("inf")


def spins(secs, snap_tol=0.06, h_tol=0.02) -> dict:
    """Topological spins h_a - h_vacuum (mod 1) from momentum polarization, with ``error`` = the two sectors'
    ``mp_error`` added. Labels are signs, so every anyon fuses with itself to the vacuum and h is a multiple of 1/4:
    ``exact`` is the nearest one (None if further than snap_tol). Refuses a sector whose momentum polarization has no
    phase to read (``mp_error`` > h_tol: e.g. a fixed point, where a small field helps) or whose state is not invariant
    under the translation around the cylinder (|ov| < 0.99)."""
    labels = sorted(secs, reverse=True)
    vac = labels[0]
    if any(x != 1 for x in vac):
        raise ValueError(f"no vacuum sector (all-plus label) among {labels}")
    err = {a: mp_error(secs[a]) for a in labels}
    weak = [a for a in labels if err[a] > h_tol or secs[a].mp["ov"][0] < 0.99]
    if weak:
        raise ValueError(f"spins: momentum polarization has no phase to read in {weak} (error estimate of h "
                         f"{ {a: err[a] for a in weak} } > {h_tol}: e.g. a fixed point, add a small field) or the state is "
                         f"not invariant around the cylinder (|ov| { {a: secs[a].mp['ov'][0] for a in weak} } < 0.99)")
    h0 = secs[vac].mp["h_minus_c24_mod1"]
    h = {a: (secs[a].mp["h_minus_c24_mod1"] - h0) % 1.0 for a in labels}
    exact = {a: (round(4 * h[a]) / 4) % 1.0 for a in labels}
    return {"labels": labels, "h": h, "error": {a: err[a] + (err[vac] if a != vac else 0.0) for a in labels},
            "exact": {a: exact[a] if I.mod1_distance(h[a], exact[a]) < snap_tol else None for a in labels},
            "deviation": {a: I.mod1_distance(h[a], exact[a]) for a in labels}}


def inferred_s(labels, h) -> np.ndarray:
    """S of an abelian theory from its topological spins h and fusion rules (``fuse``):
    S_ab = theta_ab / (theta_a theta_b) / D, theta = e^{2 pi i h}, D^2 = the number of anyons."""
    if len(set(labels)) != len(labels) or any(fuse(a, b) not in labels for a in labels for b in labels):
        raise ValueError(f"labels {labels} are not closed under fusion")
    th = {a: np.exp(TWO_PI * 1j * h[a]) for a in labels}
    S = np.array([[th[fuse(a, b)] / (th[a] * th[b]) for b in labels] for a in labels]) / np.sqrt(len(labels))
    return np.where(np.abs(S.imag) < 1e-12, S.real, S) if np.abs(S.imag).max() > 1e-12 else S.real


def modular(secs, direct=None, snap_tol=0.06, h_tol=0.02) -> dict:
    """Modular matrices of {label: Sector} at one circumference, rows in the order ``labels`` (the vacuum first).

    ``T``: the diagonal e^{2 pi i (h_a - h_vacuum)} from momentum polarization (``h`` with it, ``h_error`` its error
    estimate, ``spins``; a sector over ``h_tol`` is refused). ``S``: inferred from
    the spins and the fusion rules of the labels (``S_kind`` = "inferred"), or, with ``direct`` = a dict of
    ``rotation_overlaps`` options ({} for the defaults), measured (``S_kind`` = "measured", ``S_error``; the inferred one
    is then in ``S_inferred``). ``S`` is None, with the reason in ``note``, when the spins do not settle on an abelian
    theory. ``unitarity``: ||S S^+ - 1||; ``d``: quantum dimensions relative to the vacuum from the entropies."""
    for a, s in secs.items():
        if s.purity.get("superposition", True):
            raise SuperpositionError(f"sector {a} is a superposition of flux sectors")
        if s.purity.get("label_ok") is False:
            raise ValueError(f"sector {a}: its loops {s.purity['loops']} do not match its label")
        if s.flux.get("distinct") is False:
            raise ValueError(f"sector {a}: the flux quantum gave back the state it started from (overlap per cell "
                             f"{s.flux['overlap_per_cell']:.12f}): not a new sector")
    sp = spins(secs, snap_tol, h_tol)
    labels = sp["labels"]
    out = {"labels": labels, "h": sp["h"], "h_error": sp["error"],
           "T": np.exp(TWO_PI * 1j * np.array([sp["h"][a] for a in labels])),
           "deviation": sp["deviation"], "S": None, "S_kind": None,
           "d": {a: float(np.exp(secs[a].entropy["vn"]["S"] - secs[labels[0]].entropy["vn"]["S"])) for a in labels}}
    if any(v is None for v in sp["exact"].values()):
        out["note"] = f"spins not within {snap_tol} of a multiple of 1/4: {sp['h']}"
    else:
        S = inferred_s(labels, sp["exact"])
        dev = float(np.linalg.norm(S @ S.conj().T - np.eye(len(S))))
        if dev < 1e-9:
            out.update(S=S, S_kind="inferred", unitarity=dev)
        else:
            out["note"] = f"the spins {sp['exact']} do not give a unitary S: not all sectors, or not a modular theory"
    if direct is not None:
        theta = np.array([np.exp(TWO_PI * 1j * (sp["h"][a] if sp["exact"][a] is None else sp["exact"][a]))
                          for a in labels])
        r = measured_s([secs[a] for a in labels], theta, **direct)
        out.update(S_inferred=out["S"], S=r["S"], S_kind="measured", S_error=r["error"], direct=r,
                   unitarity=float(np.linalg.norm(r["S"] @ r["S"].conj().T - np.eye(len(labels)))))
    return out


# ---- direct S: sector states closed on a torus, against their rotated copies ----------------------------------------
HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)


def torus_rotation(spec) -> tuple:
    """(order, perm, onsite) of the Ly x Ly torus of a cylinder spec: the rotation by 2 pi / order (6 on the kagome
    lattice, 4 for the square-lattice toric code) as a permutation (the spin of site i moves to site perm[i]), and the
    on-site basis change of each unit-cell site that makes it a pure permutation (None: none)."""
    lat, Ly = spec.lattice, spec.lattice["Ly"]
    if lat["kind"] == "kagome":
        perm = L.rotation(L.kagome(Ly, Ly, "torus", nshells=1), 6)
        return 6, perm, [HADAMARD if r else None for r in lat.get("rotated", [0] * spec.N)]
    if lat["kind"] == "toric_code_edges":
        # (x, y) -> (-y, x): edge h(x, y) -> v(-y, x), v(x, y) -> h(-y - 1, x)
        perm = []
        for x, y, kind in product(range(Ly), range(Ly), (0, 1)):
            X = (-y - kind) % Ly
            perm.append((X * Ly + x) * 2 + 1 - kind)
        return 4, perm, [HADAMARD if i % 2 == 0 else None for i in range(spec.N)]
    raise ValueError(f"torus_rotation: not known for a {lat['kind']!r} cylinder")


def _tensors(psi, onsite):
    """Right-canonical tensors B[s] of the unit cell as arrays (s, left, right), s = 0 the up state."""
    psi.convert_form("B")
    out = []
    for i in range(psi.L):
        B = psi.get_B(i, "B").copy().itranspose(["p", "vL", "vR"]).to_ndarray()
        sz = np.real(np.diag(psi.sites[i].get_op("Sz").to_ndarray()))
        B = B[np.argsort(-sz)]
        out.append(B if onsite[i] is None else np.tensordot(onsite[i], B, axes=1))
    return out


def _step(X, B, s):
    """X[n] -> X[n] B[s[n]] for every sample n."""
    Y = np.empty((len(X), X.shape[1], B.shape[2]), dtype=np.result_type(X, B))
    for v in (0, 1):
        k = np.nonzero(s == v)[0]
        if len(k):
            Y[k] = (X[k].reshape(-1, X.shape[2]) @ B[v]).reshape(len(k), X.shape[1], -1)
    return Y


def _sample(B, S, N, n, rng):
    """n configurations of N sites drawn from p(sigma) = ||S B...B||^2 (the infinite state's own distribution), their
    ln p, and the torus amplitude tr(B...B) / sqrt(p)."""
    X = np.broadcast_to(np.diag(S / np.linalg.norm(S)), (n, len(S), len(S))).copy()
    sig, logp = np.empty((n, N), dtype=np.int8), np.zeros(n)
    for i in range(N):
        b = B[i % len(B)]
        Y = (X.reshape(-1, X.shape[2]) @ b).reshape(2, n, X.shape[1], -1)
        w = np.sum(np.abs(Y) ** 2, axis=(2, 3))
        s = (rng.random(n) * w.sum(axis=0) >= w[0]).astype(np.int8)
        ws = np.where(s == 0, w[0], w[1])
        X = np.where((s == 0)[:, None, None], Y[0], Y[1]) / np.sqrt(ws)[:, None, None]
        sig[:, i] = s
        logp += np.log(ws)
    return sig, logp, np.einsum("naa,a->n", X, np.linalg.norm(S) / S)


def _amplitude(B, sig):
    """Torus amplitude tr(B...B) of each configuration, as (value, ln scale)."""
    n, N = sig.shape
    D = B[0].shape[1]
    X, logs = np.broadcast_to(np.eye(D), (n, D, D)), np.zeros(n)
    for i in range(N):
        X = _step(X, B[i % len(B)], sig[:, i])
        nrm = np.sqrt(np.sum(np.abs(X) ** 2, axis=(1, 2)))
        ok = nrm > 0
        X = X / np.where(ok, nrm, 1.0)[:, None, None]
        logs += np.where(ok, np.log(np.where(ok, nrm, 1.0)), 0.0)
    return np.einsum("naa->n", X), logs


def rotation_overlaps(secs, nsamples=2000, seed=0, batch=64, nboot=200) -> dict:
    """M_ab = <a| R |b> / (||a|| ||b||): the sector states ``secs`` closed on the Ly x Ly torus, R the lattice rotation
    (``torus_rotation``), by perfect sampling: configurations are drawn independently from the infinite state a, so the
    estimate is unbiased up to the ratio and its bootstrap ``error`` is a real one-sigma bar. Cost per sample and pair
    ~ N chi^3. Also ``closed``: the fraction of samples whose configuration closes on the torus (amplitude not 0)."""
    Ly, ncol = secs[0].Ly, secs[0].spec.lattice["ncol"]
    if Ly % ncol:
        raise ValueError(f"a unit cell of {ncol} columns does not fit an Ly = {Ly} torus")
    order, perm, onsite = torus_rotation(secs[0].spec)
    N = len(perm)
    T = [_tensors(s.psi, onsite) for s in secs]
    S = [np.asarray(s.psi.get_SL(0), dtype=float) for s in secs]
    m, rng = len(secs), np.random.default_rng(seed)
    norm = np.zeros((m, nsamples))
    ov = np.zeros((m, m, nsamples), dtype=complex)
    for a in range(m):
        for k in range(0, nsamples, batch):
            n = min(batch, nsamples - k)
            sig, logp, r = _sample(T[a], S[a], N, n, rng)
            norm[a, k:k + n] = np.abs(r) ** 2
            tau = sig[:, perm]                # <sigma| R |psi> = psi(tau), tau_i = sigma_perm[i]
            hit = np.nonzero(np.abs(r) > 1e-12)[0]
            if not len(hit):
                continue
            for b in range(m):
                v, logs = _amplitude(T[b], tau[hit])
                ov[a, b, k + hit] = np.conj(r[hit]) * v * np.exp(logs - logp[hit] / 2)

    def matrix(idx):
        na = np.array([norm[a, idx[a]].mean() for a in range(m)])
        return np.array([[ov[a, b, idx[a]].mean() for b in range(m)] for a in range(m)]) / np.sqrt(np.outer(na, na))
    full = matrix([np.arange(nsamples)] * m)
    boot = np.array([matrix([rng.integers(0, nsamples, nsamples) for _ in range(m)]) for _ in range(nboot)])
    return {"M": full, "error": np.sqrt(np.mean(np.abs(boot - full) ** 2, axis=0)), "boot": boot, "order": order,
            "nsamples": nsamples, "closed": float(np.mean(norm > 1e-24))}


def measured_s(secs, theta, **kw) -> dict:
    """S from ``rotation_overlaps`` (secs[0] the vacuum, ``theta`` the T phases). A rotation by 90 degrees acts as S, one
    by 60 degrees as S T, in the basis of the sector states, up to a common factor and a phase per state. The phases are
    fixed by a positive first row (S_1b = d_b / D > 0), the factor by sum |S_ab|^2 = number of anyons. Checked on
    theories with real theta only; for complex theta the sense of the rotation (S T or S T^-1) is not."""
    r = rotation_overlaps(secs, **kw)

    def fix(Mx):
        A = Mx / theta[None, :] if r["order"] == 6 else Mx
        A = A * np.sqrt(len(A)) / np.linalg.norm(A)
        ph = A[0] / np.abs(A[0])
        return (A / ph[None, :]) * (ph[:, None] / ph[0])
    S = fix(r["M"])
    boot = np.array([fix(b) for b in r["boot"]])
    return {"S": S, "error": np.sqrt(np.mean(np.abs(boot - S) ** 2, axis=0)), "M": r["M"], "M_error": r["error"],
            "order": r["order"], "nsamples": r["nsamples"], "closed": r["closed"]}
