"""Backend contract. A backend runs a ModelSpec; asking it for something it does not declare is an error, never a
silent fallback.

Backends: ``tenpy`` (TeNPy) and ``block2`` (pyblock2). Each engine is an optional dependency, installed with
``pip install ".[tenpy]"`` or ``pip install ".[block2]"``; :func:`available_backends` lists the installed ones.
``itensors`` and ``itensors-gpu`` (ITensorMPS in Julia, on the CPU or an NVIDIA GPU) are used only when named; they
need Julia and the Julia project in ``dmrg_suite/backends/itensors``.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import asdict, dataclass, field
from typing import Any

from .. import _removed


class Unsupported(ValueError):
    """The backend does not declare this combination of method, symmetry, site type or observable."""


class BackendNotInstalled(Unsupported, ImportError):
    """The engine behind a backend is not installed in this Python environment."""


@dataclass
class Schedule:
    """Backend-neutral two-site DMRG schedule.

    ``chi``: the bond dimension of each full sweep (left to right and back), one entry per sweep; in SU(2) mode it
    counts multiplets. The mixer (TeNPy's subspace-expansion mixer, block2's perturbative noise) has amplitude
    ``mixer`` during the first ``mixer_sweeps`` sweeps and is off afterwards. ``cutoff``: singular values below it
    are discarded. ``solver_tol``: tolerance of the local eigensolver (an energy accuracy of 1e-10 needs about
    1e-12). ``init``: the start state: 'neel', 'random' (block2), or a list of S^z values, one per site (of the unit
    cell, for infinite MPS). ``seed``: random seed (block2's start state; the same seed gives the same run).
    ``stop_after_s``: wall-time budget in seconds; block2 stops before a sweep predicted to overrun it, TeNPy stops
    after the sweep that does.

    Infinite MPS only: the engine checks convergence (and records a row) every ``check_every`` sweeps (TeNPy's
    default 10 if None) and stops early, once the chi list is exhausted, when the energy per site changes by less
    than ``E_tol`` and the mean entropy by less than ``S_tol`` per sweep (0 = never: run every sweep of ``chi``).
    ``degeneracy_tol``: never truncate between two singular values closer than this (log ratio; TeNPy
    ``degeneracy_tol``), so that multiplets stay whole and symmetries (translation around a cylinder) survive the
    truncation. ``raw_options``: backend-native engine options used verbatim instead of the fields above
    (reproductions of runs made with other drivers); recorded with the result.

    Finite MPS, chi stages (block2, itensors and itensors-gpu; TeNPy refuses them). A *chi stage* is a run of equal
    consecutive entries of ``chi``; its entries are its largest number of sweeps. ``stage_E_tol`` (> 0; 0 = off): a
    stage ends once the total energy changed by at most ``stage_E_tol`` in two sweeps in a row, counting only
    changes between two sweeps of the stage that both ran without the mixer (so a stage needs three such sweeps);
    the run then goes on with the next stage, and the stage record says whether the stage stopped this way
    ("E_tol") or ran all its sweeps ("max_sweeps"). ``stage_mixer_sweeps``: the mixer is also on for the first that
    many sweeps of every stage. With either field set, or with the "variance" measurement on block2, the run
    records one row per stage (``GroundState.extra["stages"]``, see :func:`stage_record`) and each sweep record
    gets its schedule position ``entry`` (1-based; entries of a stage that stopped early are skipped) and whether
    the mixer was on (``mixer``). Both fields are left out of ``to_dict`` when they are 0, so the records of runs
    without them are unchanged.
    """
    chi: list
    mixer: float = 1e-5
    mixer_sweeps: int = 0
    cutoff: float = 1e-12
    solver_tol: float = 1e-10
    init: str | list = "neel"
    seed: int = 0
    stop_after_s: float | None = None   # wall budget; block2 stops before a sweep predicted to overrun it
    check_every: int | None = None
    E_tol: float = 0.0
    S_tol: float = 0.0
    degeneracy_tol: float | None = None
    raw_options: dict | None = None
    stage_E_tol: float = 0.0
    stage_mixer_sweeps: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("stage_E_tol", "stage_mixer_sweeps"):
            if not d[k]:
                del d[k]
        return d

    def staged(self) -> bool:
        """Whether a finite-MPS chi-stage option (``stage_E_tol``, ``stage_mixer_sweeps``) is set."""
        return bool(self.stage_E_tol) or bool(self.stage_mixer_sweeps)

    def check_stages(self):
        """Refuse chi-stage options that cannot work: a negative tolerance or count, or a stopping tolerance on a
        stage too short to show two changes between sweeps without the mixer."""
        if self.stage_E_tol < 0 or self.stage_mixer_sweeps < 0:
            raise ValueError("stage_E_tol and stage_mixer_sweeps must be >= 0")
        if self.stage_E_tol > 0:
            for a, b in stage_bounds(self.chi):
                clean = sum(1 for k in range(a, b) if not mixer_on(self, k, a))
                if clean < 3:
                    raise ValueError(f"stage_E_tol: the chi stage at entries {a + 1}-{b} (chi {self.chi[a]}) has "
                                     f"{clean} sweeps without the mixer; the stop rule needs at least 3 (two changes)")


def stage_bounds(chi) -> list:
    """The chi stages of a schedule: [(first entry, one past the last entry)] (0-based) of each run of equal
    consecutive entries of ``chi``."""
    out, a = [], 0
    for k in range(1, len(chi) + 1):
        if k == len(chi) or int(chi[k]) != int(chi[a]):
            out.append((a, k))
            a = k
    return out


def mixer_on(schedule: Schedule, k: int, stage_start: int) -> bool:
    """Whether schedule entry ``k`` (0-based) runs with the mixer: one of the first ``mixer_sweeps`` entries of the
    run, or one of the first ``stage_mixer_sweeps`` entries of its stage (which starts at entry ``stage_start``)."""
    return k < schedule.mixer_sweeps or k - stage_start < schedule.stage_mixer_sweeps


def stage_converged(energies, tol) -> bool:
    """The stop rule of a chi stage: ``energies`` (of the stage's sweeps without the mixer, in order) changed by at
    most ``tol`` in each of the last two sweeps."""
    return tol > 0 and len(energies) >= 3 and all(abs(energies[i] - energies[i - 1]) <= tol for i in (-1, -2))


def stage_record(stage, chi, first_entry, max_sweeps, sweeps, stop) -> dict:
    """One row of ``GroundState.extra["stages"]``: ``stage`` (0-based), ``chi``, ``first_entry`` (1-based),
    ``max_sweeps`` (the stage's entries), ``n_sweeps`` (run), ``stop`` ("E_tol": the stop rule ended it;
    "max_sweeps": it ran every entry; "budget": the wall budget ended the run in it), ``dE`` (the energy changes
    between its consecutive sweeps without the mixer, later minus earlier), ``E_sweep`` (its last sweep's energy).
    With the "variance" measurement the row also has ``E`` (<H> of the state the stage leaves, after its last
    truncation, constant included), ``variance`` (<H^2> - <H>^2 of that state) and ``var_wall_s``. The last sweep's
    energy is not ``E``: it is the energy before that sweep's last truncation, of another state."""
    clean = [s["energy"] for s in sweeps if not s.get("mixer")]
    return {"stage": int(stage), "chi": int(chi), "first_entry": int(first_entry), "max_sweeps": int(max_sweeps),
            "n_sweeps": len(sweeps), "stop": stop, "dE": [float(b - a) for a, b in zip(clean, clean[1:])],
            "E_sweep": float(sweeps[-1]["energy"]) if sweeps else None}


def chi_ramp(chi_max: int, chi0: int = 32, final_sweeps: int = 4, sweeps_per_stage: int = 1, mixer: float = 1e-5,
             **kw) -> Schedule:
    """The default schedule: bond dimension chi0, 2 chi0, 4 chi0, ... below ``chi_max`` (``sweeps_per_stage``
    sweeps each, mixer on), then ``final_sweeps`` sweeps at ``chi_max`` with the mixer on for the first of them only.
    Other keywords (``cutoff``, ``solver_tol``, ``seed``, ``stop_after_s``, ``init``) go to :class:`Schedule`.

    >>> chi_ramp(256).chi
    [32, 64, 128, 256, 256, 256, 256]
    """
    chis, c = [], chi0
    while c < chi_max:
        chis += [c] * sweeps_per_stage
        c *= 2
    n_mix = len(chis) + 1
    chis += [chi_max] * final_sweeps
    return Schedule(chi=chis, mixer=mixer, mixer_sweeps=min(n_mix, len(chis) - 1), **kw)


def ichi_ramp(chis, sweeps_per_stage=10, final_sweeps=20, mixer=1e-5, **kw) -> Schedule:
    """Infinite-MPS ramp: ``sweeps_per_stage`` sweeps at each chi of ``chis`` but the last, then ``final_sweeps`` at
    the last; the mixer is on until the last stage starts plus half its sweeps."""
    chis = list(chis)
    chi = [c for c in chis[:-1] for _ in range(sweeps_per_stage)] + [chis[-1]] * final_sweeps
    n_mix = len(chi) - final_sweeps + final_sweeps // 2
    return Schedule(chi=chi, mixer=mixer, mixer_sweeps=n_mix, **kw)


@dataclass
class GroundState:
    """What a ground-state run returns. ``energy``: the total energy (finite MPS) or the energy per site (infinite
    MPS, ``extra["bc"] == "infinite"``). ``sweeps``: one record per sweep, {"sweep", "energy",
    "max_discarded_weight", "chi", "wall_s"} (with chi-stage options also "entry" and "mixer": ``Schedule``);
    ``extra["stages"]``: one row per chi stage when the run records them (``stage_record``).
    ``sector``: 2 S^z (U(1) or no symmetry) or 2 S (SU(2)). ``psi``: the
    engine's MPS object (TeNPy; a handle to the Julia state for ITensors; None for block2). ``extra``: engine details
    (schedule, MPO bond dimension, thread and BLAS settings used)."""
    energy: float
    sweeps: list
    backend: str
    backend_version: str
    symmetry: str
    sector: int
    wall_s: float
    psi: Any = field(default=None, repr=False)
    extra: dict = field(default_factory=dict)


def neel(spec, twoSz: int) -> list:
    """Product state of S^z values (alternating +S_i, -S_i, then raised or lowered to reach 2 S^z = twoSz); one S
    per site when the spec has mixed spins. A twoSz of the wrong parity ends one step below it."""
    S = spec.S_list
    sz = [S[i] if i % 2 == 0 else -S[i] for i in range(spec.N)]
    tot = round(2 * sum(sz))
    i = 0
    while tot < twoSz:
        if sz[i] < S[i]:
            sz[i] += 1
            tot += 2
        else:
            i += 1
    while tot > twoSz:
        if sz[i] > -S[i]:
            sz[i] -= 1
            tot -= 2
        else:
            i += 1
    return sz


BACKENDS = ("tenpy", "block2")              # the Python engines; run.claims and the spec gate use the installed ones
JULIA_BACKENDS = ("itensors", "itensors-gpu")   # ITensorMPS in Julia on the CPU or an NVIDIA GPU: opt-in, by name
_ENGINE = {"tenpy": ("tenpy", "physics-tenpy", "tenpy"), "block2": ("pyblock2", "block2", "block2")}


def installed(name: str) -> bool:
    """True if the engine behind backend ``name`` can be imported (checked without importing it); for the Julia
    backends, if the julia binary (``DMRG_SUITE_JULIA``, default ``julia`` on PATH) is found."""
    if name in JULIA_BACKENDS:
        return shutil.which(os.environ.get("DMRG_SUITE_JULIA", "julia")) is not None
    module = _ENGINE[name][0]
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def available_backends() -> list:
    """The Python backends whose engine is installed, in the order of BACKENDS."""
    return [b for b in BACKENDS if installed(b)]


def get_backend(name: str):
    """The backend object for ``name`` ('tenpy', 'block2', 'itensors' or 'itensors-gpu'). Raises Unsupported for an
    unknown name and BackendNotInstalled, with the install command, when a Python engine is missing. The Julia
    backends are returned without Julia, since their ``check`` is pure Python (what they claim does not depend on
    the machine); BackendNotInstalled comes when a run starts the Julia process and julia is not found."""
    if name not in BACKENDS + JULIA_BACKENDS:
        raise Unsupported(f"unknown backend {name!r}; have {', '.join(BACKENDS + JULIA_BACKENDS)}")
    if name not in JULIA_BACKENDS and not installed(name):
        _, dist, extra = _ENGINE[name]
        raise BackendNotInstalled(f"backend {name!r} needs the {dist} package, which is not installed in this "
                                  f"environment. Install it with: pip install {dist} (or, in a source checkout, "
                                  f"pip install \".[{extra}]\")")
    if name == "tenpy":
        from .tenpy_backend import TenpyBackend
        return TenpyBackend()
    if name == "block2":
        from .block2_backend import Block2Backend
        return Block2Backend()
    from .itensors_backend import ItensorsBackend
    return ItensorsBackend("gpu" if name == "itensors-gpu" else "cpu")


def resolve_threads(threads: int | None = None, auto_max: int | None = None) -> int:
    """The thread count a run uses: ``threads`` if given; otherwise (the automatic count) OMP_NUM_THREADS if set, else
    every CPU this process may run on (its affinity mask, which batch schedulers set to the allocation), at most
    ``auto_max`` when that is given. An explicit ``threads`` is never capped."""
    if threads:
        return int(threads)
    env = os.environ.get("OMP_NUM_THREADS", "").strip()
    if env.isdigit() and int(env) > 0:
        n = int(env)
    else:
        try:
            n = len(os.sched_getaffinity(0))
        except AttributeError:      # not Linux
            n = os.cpu_count() or 1
    return min(n, int(auto_max)) if auto_max else n


# Names removed in 2.0.0, refused with what to use instead (dmrg_suite/_removed.py).
_REMOVED = {"Timer": "time the block with time.perf_counter()"}


def __getattr__(name):
    _removed.refuse_name(__name__, name, _REMOVED)
