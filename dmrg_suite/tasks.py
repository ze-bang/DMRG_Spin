"""``support/1``: dmrg_suite's answer to "can you run this model, and which tasks?", the one document a planner that
drives several spin codes asks each of them about one spin_model/1 file.

    from dmrg_suite import spinmodel
    ans = spinmodel.support_answer("model.json")     # or a ModelSpec, a document or JSON text; cluster= as in load
    ans["tasks"]["spectrum"]   # {"can", "engine", "cost", "reasons", "engines", optional "approximation"}

Command line: ``dmrg support model.json [--cluster '{"L": [2], "bc": "infinite"}']`` prints it as JSON.

The document::

    {"schema": "support/1", "code": "dmrg_suite", "version": <dmrg_suite.__version__>,
     "commit": <suite commit, with "-dirty" when the tree has uncommitted changes>,
     "model_hash": <the spin_model hash>, "spin_model_version": <spin_model.__version__>, "answered_by": "native",
     "tasks": {<task>: {"can": bool, "engine": <the engine that would run it> or null, "cost": null,
                        "reasons": [<one sentence per obstacle, empty when can is true>],
                        "engines": {<engine>: {"can": bool, "reason": str}}, "approximation": str (optional)}}}

Six tasks, each answered by the engines below in order of preference ("engine" is the first that can). Every
engine's verdict and reason come from the check its own run makes first, so an answer and a run cannot disagree:

ground_state     ``<backend>/<symmetry>`` for tenpy (U1:Sz, none), block2 (SU2, U1:Sz) and itensors (U1:Sz, none):
                 ``spinmodel.support``, the symmetry check and the backend's check that ``run.ground_state`` makes.
                 DMRG on finite MPS; iDMRG (tenpy) on infinite MPS.
spectrum         finite MPS: ``<backend>/<symmetry>/excited`` for tenpy and block2, the lowest levels of a sector one
                 after the other, each orthogonal to those below (``run.check_excited``, the check of
                 ``run.excited``); infinite MPS: ``tenpy/excitation-ansatz``, the plane-wave ansatz on the iDMRG
                 state (``excitations.check``, and a TeNPy ground state of the spec).
thermodynamics   ``tenpy/purification`` (``thermal.cool``) and ``tenpy/metts`` (``thermal.metts``):
                 ``thermal.engine_support``, which both call before they evolve.
dynamics         real-time evolution ``tenpy/tdvp``, ``tenpy/tebd``, ``itensors/tdvp`` (``evolve.support``; for
                 itensors also the backend's check, which its run makes next), then ``ddmrg``, the correction vector
                 (``ddmrg.to_chain``, the first step of its runs).
quench           real-time evolution, as for dynamics.
classical_order  no engine: dmrg_suite simulates quantum spins.

Models of one or two sites: TeNPy solves a finite chain of 1 or 2 sites exactly (its two-site DMRG does not sweep
one); block2, the ITensors backends, two-site TDVP and the correction vector refuse a single site, and iDMRG a 1-site
unit cell, each in its own check, so the answer names the engine that runs.

``cost`` is null: dmrg_suite has no cost estimate yet. ``approximation`` is given for the excitation ansatz only;
every other engine is controlled by parameters its result records (bond dimension, time step, broadening). A file
dmrg_suite refuses as a whole (for example a non-Hermitian H) gets an answer with every task refused for that reason.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import __version__, provenance
from .backends import JULIA_BACKENDS, BackendNotInstalled, Unsupported, get_backend
from .model import ModelSpec

SCHEMA = "support/1"
CODE = "dmrg_suite"
TASKS = ("ground_state", "spectrum", "thermodynamics", "dynamics", "quench", "classical_order")
GS_BACKENDS = ("tenpy", "block2", "itensors")       # = spinmodel.support's default
EXCITED_BACKENDS = ("tenpy", "block2")              # the backends whose run.excited is wired
REALTIME = (("tenpy", "tdvp"), ("tenpy", "tebd"), ("itensors", "tdvp"))    # wired real-time evolution, preferred first
ANSATZ = "tenpy/excitation-ansatz"
APPROXIMATION = {
    ANSATZ: "plane-wave (single-mode) ansatz on the iDMRG state: one-particle excitations only; on a cylinder, the "
            "lowest level over all momenta around it",
}
NO_ENGINE = {"classical_order": "dmrg_suite simulates quantum spins; it has no engine for their classical limit"}


def _verdict(ok, reason="") -> dict:
    return {"can": bool(ok), "reason": "" if ok else str(reason)}


def _why(e) -> str:
    return f"{type(e).__name__}: {e}"


def _missing(backend):
    """None when the engine behind ``backend`` is installed (or is a Julia backend, whose claims do not depend on the
    machine), else the install message ``get_backend`` raises."""
    try:
        get_backend(backend)
        return None
    except BackendNotInstalled as e:
        return _why(e)


# ---- each task's engines ------------------------------------------------------------------------------------------
def ground_state_engines(spec: ModelSpec) -> dict:
    """{"<backend>/<symmetry>": verdict} from ``spinmodel.support`` (a missing engine: one row "<backend>")."""
    from . import spinmodel
    out = {}
    for name in GS_BACKENDS:
        miss = _missing(name)
        if miss:
            out[name] = _verdict(False, miss)
            continue
        for r in spinmodel.support(spec, backends=(name,)):
            out[f"{r['backend']}/{r['symmetry']}"] = _verdict(r["claims"], r["reason"])
    return out


def spectrum_engines(spec: ModelSpec, ground_state: dict | None = None) -> dict:
    """Excited states by orthogonality (``run.check_excited``) for tenpy and block2 in each symmetry they offer, then
    the excitation ansatz (``excitations.check``; its iDMRG ground state from TeNPy, the tenpy rows of
    ``ground_state``)."""
    from . import run
    out = {}
    for name in EXCITED_BACKENDS:
        miss = _missing(name)
        if miss:
            out[f"{name}/excited"] = _verdict(False, miss)
            continue
        for sym in sorted(get_backend(name).caps["ground_state"]):
            try:
                run.check_excited(spec, name, sym)
                out[f"{name}/{sym}/excited"] = _verdict(True)
            except (Unsupported, ValueError) as e:
                out[f"{name}/{sym}/excited"] = _verdict(False, _why(e))
    gs = ground_state if ground_state is not None else ground_state_engines(spec)
    tenpy_rows = {k: v for k, v in gs.items() if k.split("/")[0] == "tenpy"}
    try:
        from . import excitations
        excitations.check(spec)
        if any(v["can"] for v in tenpy_rows.values()):
            out[ANSATZ] = _verdict(True)
        else:
            out[ANSATZ] = _verdict(False, "excitations: no TeNPy ground state to start from (" +
                                   "; ".join(f"{k}: {v['reason']}" for k, v in tenpy_rows.items()) + ")")
    except (Unsupported, ValueError) as e:
        out[ANSATZ] = _verdict(False, _why(e))
    return out


def thermodynamics_engines(spec: ModelSpec) -> dict:
    """``tenpy/purification`` and ``tenpy/metts`` from ``thermal.engine_support`` (their runs' own check)."""
    from . import thermal
    miss = _missing("tenpy")
    return {f"tenpy/{eng}": (_verdict(False, miss) if miss else _verdict(*thermal.engine_support(spec, eng)))
            for eng in thermal.ENGINES}


def realtime_engines(spec: ModelSpec) -> dict:
    """Real-time evolution, ``<backend>/<method>``: ``evolve.support``, and for the ITensors backend also its
    ``check`` (``ItensorsBackend.evolve`` makes it after ``evolve.support``; ``evolve.support`` alone does not look
    at the spin length)."""
    from . import evolve
    out = {}
    for backend, method in REALTIME:
        key = f"{backend}/{method}"
        miss = _missing(backend)
        if miss:
            out[key] = _verdict(False, miss)
            continue
        ok, why = evolve.support(spec, method, backend, False)
        if ok and backend in JULIA_BACKENDS:
            try:
                get_backend(backend).check(spec, "none")
            except Unsupported as e:
                ok, why = False, str(e)
        out[key] = _verdict(ok, why)
    return out


def ddmrg_engine(spec: ModelSpec) -> dict:
    """The correction vector (DDMRG_FT_Spin's engine): ``ddmrg.to_chain``, the first step of ``ddmrg.spectrum`` and
    ``ddmrg.thermal_spectrum``."""
    try:
        from . import ddmrg
        ddmrg.to_chain(spec, "none")
        return _verdict(True)
    except Unsupported as e:
        return _verdict(False, _why(e))
    except ImportError as e:
        return _verdict(False, f"ddmrg: the correction-vector engine needs the ddmrg_ft package, which is not "
                               f"installed ({e}); in a source tree: pip install ./vendor/ddmrg_ft")


def engines(spec: ModelSpec) -> dict:
    """{task: {engine: {"can", "reason"}}} for the five tasks dmrg_suite has engines for, in order of preference."""
    gs = ground_state_engines(spec)
    rt = realtime_engines(spec)
    return {"ground_state": gs,
            "spectrum": spectrum_engines(spec, gs),
            "thermodynamics": thermodynamics_engines(spec),
            "dynamics": {**rt, "ddmrg": ddmrg_engine(spec)},
            "quench": dict(rt)}


# ---- the answer ---------------------------------------------------------------------------------------------------
def _reasons(eng: dict) -> list:
    """One sentence per obstacle: the refusing engines, those with the same reason named together."""
    by = {}
    for name, v in eng.items():
        by.setdefault(v["reason"], []).append(name)
    return [f"{', '.join(names)}: {reason}" for reason, names in by.items()]


def task_answer(eng: dict) -> dict:
    """One task of support/1 from its engines' verdicts (in order of preference)."""
    claiming = [k for k, v in eng.items() if v["can"]]
    if claiming:
        t = {"can": True, "engine": claiming[0], "cost": None, "reasons": []}
        if claiming[0] in APPROXIMATION:
            t["approximation"] = APPROXIMATION[claiming[0]]
    elif eng:
        t = {"can": False, "engine": None, "cost": None, "reasons": _reasons(eng)}
    else:
        t = {"can": False, "engine": None, "cost": None, "reasons": ["dmrg_suite has no engine for this task"]}
    t["engines"] = {k: dict(v) for k, v in eng.items()}
    return t


def _document(model):
    if isinstance(model, dict):
        return model
    s = str(model)
    return json.loads(s if s.lstrip().startswith("{") else Path(s).read_text())


def answer(model, cluster: dict | None = None) -> dict:
    """The support/1 answer for ``model``: a ModelSpec, or a model file (path, document or JSON text, in either format
    ``spinmodel.load`` reads; ``cluster`` as there). A file that ``spinmodel.load`` refuses (ValueError, e.g. a
    non-Hermitian H) gets every task refused with that reason, provided spin_model can still hash it; an unreadable
    file raises."""
    from . import spinmodel
    sm = spinmodel._sm()
    refused = None
    if isinstance(model, ModelSpec):
        if cluster is not None:
            raise ValueError("cluster: give a model file, not a ModelSpec")
        spec = model
    else:
        doc = _document(model)
        try:
            spec = spinmodel.from_document(doc, cluster)
        except ValueError as e:
            if doc.get("format") != spinmodel.FORMAT:
                raise
            spec, refused = None, _why(e)
            model_hash = sm.from_dict(doc, cluster).hash      # raises if spin_model cannot read the file either
    if spec is not None:
        model_hash = spinmodel.spin_model_hash(spec)
        eng = engines(spec)
        tasks = {t: (task_answer(eng[t]) if t in eng else task_answer({})) for t in TASKS}
    else:
        tasks = {t: {"can": False, "engine": None, "cost": None,
                     "reasons": [f"dmrg_suite refuses the model file: {refused}"]} for t in TASKS}
    for t, why in NO_ENGINE.items():
        tasks[t] = {"can": False, "engine": None, "cost": None, "reasons": [why]}
    sha, dirty = provenance.suite_commit()
    return {"schema": SCHEMA, "code": CODE, "version": __version__,
            "commit": f"{sha}-dirty" if dirty else str(sha),
            "model_hash": model_hash, "spin_model_version": str(getattr(sm, "__version__", "unknown")),
            "answered_by": "native", "tasks": tasks}

