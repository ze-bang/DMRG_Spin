"""Checked runs: the ground state with provenance, the spec gate and cross-backend agreement, truncation analysis
and excited states."""
from __future__ import annotations

from . import ed, provenance
from . import truncation as _truncation
from .backends import (BACKENDS, BackendNotInstalled, GroundState, Schedule, Unsupported, available_backends,
                       chi_ramp, get_backend)
from .model import ModelSpec, check_symmetry

__all__ = ["ground_state", "excited", "check_excited", "claims", "spec_gate", "gate_reference", "cross_backend", "GateFailure",
           "chi_ramp", "Schedule", "GroundState", "Unsupported", "BackendNotInstalled"]


class GateFailure(AssertionError):
    """A check of a model or a backend against a reference failed."""


def ground_state(spec: ModelSpec, backend: str = "tenpy", schedule: Schedule | None = None,
                 symmetry: str | None = "U1:Sz", sector: int = 0, measure=(), out=None, allow_dirty: bool = False,
                 config: dict | None = None, threads: int | None = None, psi0=None, keep_state: bool = False,
                 truncation: dict | None = None, entanglement: dict | None = None,
                 save_psi=None) -> tuple[GroundState, dict, dict]:
    """Lowest state of ``spec`` in a symmetry sector, by two-site DMRG on ``backend``.

    Args:
        spec: the model (finite, or infinite: iDMRG on TeNPy, energy per site).
        backend: "tenpy", "block2", "itensors" or "itensors-gpu".
        schedule: sweep schedule; default ``chi_ramp(256)``.
        symmetry: "U1:Sz", "SU2" (block2) or None/"none". It must be declared by the spec and true of its
            terms (checked here), and the backend must offer it.
        sector: 2 S^z of the target state (U(1)), or 2 S (SU(2)). With no symmetry the Néel start fixes nothing.
        measure: observables (TeNPy): "Sz" (vector), "SzSz" (N x N matrix), "string" (N x N, <S^z_i exp(i pi
            sum_{i<k<j} S^z_k) S^z_j>); "variance" (<H^2> - <H>^2 of the final state; block2, itensors,
            itensors-gpu): on block2, and on the itensors backends with a chi-stage option of the schedule, it is
            measured at the end of every chi stage, with that state's <H>, into ``gs.extra["stages"]``
            (``backends.stage_record``).
        out: path of the result file (HDF5 plus a JSON sidecar). With ``out``, a source tree with uncommitted
            changes is refused unless ``allow_dirty``.
        config: anything to record in the provenance (the CLI passes its config file here).
        threads: threads for the engine; default OMP_NUM_THREADS, else every CPU the process may use (TeNPy: at
            most 4 of them; an explicit count is used as given).
        psi0: warm start from a state a previous run returned (``gs.psi``; block2 returns one only with
            ``keep_state=True``).
        truncation: None, or a dict of ``truncation.analyse`` options ({} for the defaults): the energy
            extrapolated to zero discarded weight, with its error bar, goes to ``gs.extra["truncation"]`` (finite
            runs on a ramp with several sweeps per chi stage, e.g. ``truncation.trunc_ramp``).
        entanglement: None, or a dict of options ({} for the defaults; ``finite_cyl.options``: ``spectrum_bonds``,
            default the bonds between columns and the middle bond; ``per_sweep``, itensors backends only): the final
            state's entropies at every bond and Schmidt spectra with charges go to ``gs.extra["entanglement"]`` and
            the result file (finite runs on tenpy, itensors, itensors-gpu).
        save_psi: a path; the itensors backends write the final MPS there in the format dmrg_suite.mps/1
            (``finite_cyl.load_mps``; on tenpy, ``gs.psi`` is the MPS already).

    Returns:
        (GroundState, observables dict, provenance dict).
    """
    spec.validate()
    check_symmetry(spec, symmetry)
    be = get_backend(backend)
    be.check(spec, symmetry)
    schedule = schedule or chi_ramp(256)
    rec = provenance.start(spec, be, schedule, allow_dirty=allow_dirty, config=config, check_dirty=out is not None)
    kw = {}
    if psi0 is not None:
        kw["psi0"] = psi0
    if keep_state:
        kw["keep_state"] = True
    ent = None
    if entanglement is not None:
        from . import finite_cyl
        if spec.infinite:
            raise Unsupported("entanglement records are for finite runs (iMPS: anyons.entropies, infinite)")
        ent = finite_cyl.options(spec, entanglement)
        if be.name in ("itensors", "itensors-gpu"):
            kw["entanglement"] = ent
        elif be.name != "tenpy":
            raise Unsupported(f"{be.name}: entanglement records on tenpy, itensors and itensors-gpu")
        elif ent["per_sweep"]:
            raise Unsupported("tenpy: per-sweep entropies are recorded by the itensors backends only")
    if "variance" in measure and (be.name == "block2" or (be.name in ("itensors", "itensors-gpu")
                                                          and schedule.staged())):
        kw["stage_variance"] = True
    if save_psi is not None:
        if be.name not in ("itensors", "itensors-gpu"):
            raise Unsupported(f"{be.name}: save_psi is for the itensors backends (tenpy returns its MPS as gs.psi)")
        kw["export_psi"] = str(save_psi)
    gs = be.ground_state(spec, schedule, symmetry=symmetry, sector=sector, threads=threads, **kw)
    if ent is not None and be.name == "tenpy":
        gs.extra["entanglement"] = finite_cyl.entanglement(gs.psi, ent["spectrum_bonds"])
    if truncation is not None:
        if spec.infinite:
            raise Unsupported("truncation analysis is for finite runs (iDMRG records are per check, not per chi)")
        gs.extra["truncation"] = _truncation.analyse(gs, **dict(truncation))
    obs = be.measure(gs, list(measure))
    provenance.finish(rec)
    if out is not None:
        provenance.write_result(out, rec, gs, obs, spec)
    return gs, obs, rec


def claims(spec: ModelSpec, backends=None) -> list:
    """Every (backend, symmetry) pair among the installed backends (or ``backends``) that can run this spec."""
    out = []
    for name in backends or available_backends():
        be = get_backend(name)
        for sym in sorted(be.caps["ground_state"]):
            s = None if sym == "none" else sym
            try:
                if s is not None:
                    check_symmetry(spec, s)
                be.check(spec, sym)
                out.append((name, sym))
            except (Unsupported, ValueError):
                pass
    return out


def _ed_energy(spec: ModelSpec, twoSz):
    """Lowest ED level of S^z sector ``twoSz`` (None: the whole space). Mixed S runs through the reference ED of the
    optional ``spin_model`` package; one S for every site through ``ed``."""
    if spec.mixed_S:
        try:
            from spin_model import ed as sm_ed
        except ImportError as e:
            raise Unsupported("ED of a spec with mixed spins needs the optional spin_model package") from e
        from .spinmodel import to_model
        return float(sm_ed.ground_state(to_model(spec), twoSz)[0])
    return float(ed.ground_state(spec, twoSz=twoSz)[0])


def gate_reference(spec: ModelSpec, symmetry, sector=0):
    """The ED level a spec-gate run with ``symmetry`` must reach: (E, twoSz), twoSz the S^z sector of that level
    (None when the terms do not conserve S^z). A run that conserves S^z (U1:Sz, SU2) stays in sector ``sector``, so
    its reference is that sector's lowest level. A run without symmetry may leave the sector it starts in (a field
    along z puts the ground state in another sector, and DMRG without charges follows it), so its reference is the
    lowest level of the whole space: the lowest of the sector levels when the terms conserve S^z, else the
    whole-space ED."""
    from .model import SymmetryError, check_u1
    try:
        check_u1(spec)
    except SymmetryError:
        return _ed_energy(spec, None), None
    if symmetry not in (None, "none"):
        return _ed_energy(spec, sector), sector
    top = sum(round(2 * S) for S in spec.S_list)
    levels = {m: _ed_energy(spec, m) for m in range(-top, top + 1, 2)}
    m = min(levels, key=levels.get)
    return levels[m], m


def spec_gate(spec: ModelSpec, tol: float = 1e-9, chi: int = 256, sector: int = 0, threads: int | None = None,
              schedule: Schedule | None = None, pairs=None) -> list:
    """Run a small instance (ED-sized, N <~ 20) through every installed backend that claims it and compare with
    exact diagonalization: |E - E_ED| <= tol max(1, |E_ED|). Returns one row per (backend, symmetry); raises
    GateFailure listing the failed rows. Each row's reference ``E_ed`` is ``gate_reference``:
    the lowest level of S^z sector ``sector`` for a run that conserves S^z, the lowest level of the whole space for a
    run without symmetry or for terms that do not conserve S^z.
    ``ref`` says which ("sector" or "whole space") and ``ref_twoSz`` the sector the level lies in (None when S^z is
    not conserved). ``schedule`` replaces the default ramp (chi0 16 to ``chi``, 4 final sweeps); ``pairs`` limits
    the (backend, symmetry) pairs."""
    refs, rows = {}, []
    for name, sym in (claims(spec) if pairs is None else pairs):
        key = sym in (None, "none")
        if key not in refs:
            refs[key] = gate_reference(spec, sym, sector)
        E_ed, ref_twoSz = refs[key]
        sch = schedule or chi_ramp(chi, chi0=16, final_sweeps=4)
        gs, _, _ = ground_state(spec, name, sch, symmetry=sym, sector=sector, threads=threads)
        rows.append({"backend": name, "symmetry": sym, "E": gs.energy, "E_ed": E_ed, "dE": gs.energy - E_ed,
                     "ref": "whole space" if key or ref_twoSz is None else "sector", "ref_twoSz": ref_twoSz,
                     "pass": abs(gs.energy - E_ed) <= tol * max(1.0, abs(E_ed))})
    bad = [r for r in rows if not r["pass"]]
    if bad:
        raise GateFailure(f"spec gate failed: {bad}")
    return rows


def cross_backend(spec: ModelSpec, schedule: Schedule, tol: float = 1e-7, sector: int = 0,
                  threads: int | None = None, pairs=None) -> tuple[list, float]:
    """Every claiming (backend, symmetry) pair, or ``pairs``, on the same schedule; the energies must agree to
    ``tol``. Returns (rows, spread); raises GateFailure if the spread exceeds ``tol``."""
    rows = []
    for name, sym in pairs or claims(spec):
        gs, _, _ = ground_state(spec, name, schedule, symmetry=sym, sector=sector, threads=threads)
        rows.append({"backend": name, "symmetry": sym, "E": gs.energy, "wall_s": gs.wall_s,
                     "dw": gs.sweeps[-1]["max_discarded_weight"]})
    Es = [r["E"] for r in rows]
    spread = max(Es) - min(Es)
    if spread > tol:
        raise GateFailure(f"cross-backend spread {spread:.3e} > {tol}: {rows}")
    return rows, spread


def check_excited(spec: ModelSpec, backend="tenpy", symmetry="U1:Sz"):
    """The checks ``excited`` makes before it runs: the spec, the symmetry (declared and satisfied by the terms), the
    backend's ``check_excited`` (its ground-state check, and whether it offers excited states for this spec). Raises
    Unsupported, SymmetryError or ValueError with the reason; returns the backend. ``spinmodel.support_answer`` asks
    the same function, so its answer and the run agree."""
    spec.validate()
    check_symmetry(spec, symmetry)
    be = get_backend(backend)
    be.check_excited(spec, symmetry)
    return be


def excited(spec: ModelSpec, backend="tenpy", schedule: Schedule | None = None, symmetry="U1:Sz", sector=0,
            n_states=2, weight=None, threads=None, truncation=None, out=None, allow_dirty=False, config=None):
    """The ``n_states`` lowest states of one symmetry sector by orthogonality (TeNPy: exact projection; block2: an
    energy penalty ``weight`` on the states already found, checked per state and raised from its default when a state
    fails the check: see ``block2_backend.weight_certified``), each on the full schedule. Checks as
    ``ground_state``. A sector with fewer than ``n_states`` states returns all of them (the list is shorter, and each
    state's ``extra["sector_states"]`` gives the sector's number of states), as ``spin_model.ed`` returns at most a
    sector's levels.
    Returns (list of GroundState, provenance record); with ``out`` (a directory) state k is written to
    ``out/state{k}.h5``. ``truncation`` as in ``ground_state``, per state."""
    be = check_excited(spec, backend, symmetry)
    if n_states < 1:
        raise ValueError("n_states >= 1")
    schedule = schedule or chi_ramp(256)
    rec = provenance.start(spec, be, schedule, allow_dirty=allow_dirty, config=config, check_dirty=out is not None)
    states = be.excited(spec, schedule, symmetry=symmetry, sector=sector, n_states=n_states, threads=threads,
                        weight=weight)
    if truncation is not None:
        for g in states:
            g.extra["truncation"] = _truncation.analyse(g, **dict(truncation))
    provenance.finish(rec)
    if out is not None:
        from pathlib import Path
        for k, g in enumerate(states):
            provenance.write_result(Path(out) / f"state{k}.h5", dict(rec, state=k), g, {}, spec)
    return states, rec
