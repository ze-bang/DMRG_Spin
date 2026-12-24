"""Provenance and output: every result is an HDF5 file plus a JSON sidecar, written atomically.

Schema ``dmrg_suite.result/1``: HDF5 root attributes ``schema``, ``energy``, ``provenance`` (JSON string, the keys in
REQUIRED_KEYS), ``model`` (the ModelSpec JSON); dataset group ``sweeps`` (one column per record key); group
``observables`` (one dataset each). The sidecar ``<name>.json`` holds schema, energy, provenance and sweeps.
:func:`read_result` reads either file back into plain Python objects.

The provenance record names the code (``suite_commit`` from git, or from ``_build_info.json`` in a frozen copy, and
``suite_version``), the engine and its version, the Python packages (``pip_lock_sha256``: SHA-256 of the sorted
``name==version`` list of installed distributions, with the list itself under ``packages``), BLAS, threads, host,
batch job id, the call and the model hash. A result written from a git checkout with uncommitted changes is refused
unless ``allow_dirty`` (which is recorded).
"""
from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

SCHEMA = "dmrg_suite.result/1"
REQUIRED_KEYS = ("suite_commit", "suite_commit_short", "suite_version", "dirty", "allow_dirty", "backend",
                 "backend_version",
                 "python", "numpy", "blas", "threads", "pip_lock_sha256", "host", "slurm_job", "argv", "config",
                 "model_hash", "seed", "started", "finished")
REPO = Path(__file__).resolve().parent.parent


class DirtyTreeError(RuntimeError):
    """The suite's working tree has uncommitted changes and the run did not pass allow_dirty."""


def suite_version() -> str:
    from . import __version__
    return __version__


def suite_commit():
    """(full sha, dirty) from git, or from _build_info.json in a frozen copy (no .git there). An installed copy with
    neither gives ("unknown", None): its version identifies it, and dirty is unknown rather than true."""
    info = Path(__file__).resolve().parent / "_build_info.json"
    if (REPO / ".git").exists():
        def g(*a):
            return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
        sha = g("rev-parse", "HEAD")
        dirty = bool(g("status", "--porcelain", "--untracked-files=no"))
        return sha, dirty
    if info.exists():
        d = json.loads(info.read_text())
        return d["commit"], bool(d.get("dirty", False))
    return "unknown", None


@functools.lru_cache(maxsize=1)
def installed_packages() -> tuple:
    """Sorted ``name==version`` of every installed distribution (read once per process: no pip subprocess)."""
    from importlib import metadata
    seen = {}
    for d in metadata.distributions():
        name = (d.metadata["Name"] or "").strip()
        if name:
            seen.setdefault(name.lower().replace("_", "-"), f"{name}=={d.version}")
    return tuple(seen[k] for k in sorted(seen))


def _pip_lock_hash():
    return hashlib.sha256("\n".join(installed_packages()).encode()).hexdigest()


def _blas():
    try:
        cfg = np.show_config(mode="dicts")
        b = cfg.get("Build Dependencies", {}).get("blas", {})
        return f"{b.get('name', '?')} {b.get('version', '')}".strip()
    except Exception as e:                                  # a result is never lost over its BLAS name
        return f"unknown ({type(e).__name__}: {e})"


def _spin_model_record(spec):
    """For a spec read from a spin_model/1 file: its spin_model hash, and spin_model's version and commit."""
    if "spin_model_hash" not in spec.params:
        return {}
    try:
        import spin_model
        ver, com = spin_model.__version__, spin_model.commit()
    except Exception as e:
        ver = com = f"unavailable ({type(e).__name__}: {e})"
    return {"spin_model_hash": spec.params["spin_model_hash"], "spin_model_version": ver, "spin_model_commit": com}


def start(spec, backend, schedule, *, allow_dirty=False, config=None, seed=None, check_dirty=True):
    sha, dirty = suite_commit()
    if check_dirty and dirty and not allow_dirty:
        raise DirtyTreeError(f"dmrg_suite tree at {REPO} is dirty; commit, or pass allow_dirty (recorded)")
    return {**_spin_model_record(spec), "suite_commit": sha, "suite_commit_short": sha[:7],
            "suite_version": suite_version(), "dirty": dirty, "allow_dirty": bool(allow_dirty),
            "backend": backend.name, "backend_version": backend.version,
            "python": platform.python_version(), "numpy": np.__version__, "blas": _blas(),
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "pip_lock_sha256": _pip_lock_hash(), "packages": list(installed_packages()), "host": socket.gethostname(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "argv": list(sys.argv), "config": config or {},
            "model_hash": spec.hash(), "model_name": spec.name,
            "schedule": schedule.to_dict() if schedule is not None else None,
            "seed": schedule.seed if schedule is not None else seed,
            "started": _dt.datetime.now().astimezone().isoformat(timespec="seconds"), "finished": None}


def finish(rec):
    rec["finished"] = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    return rec


def write_result(path, rec, gs, observables, spec):
    """Atomic HDF5 + JSON sidecar."""
    import h5py
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    missing = [k for k in REQUIRED_KEYS if k not in rec]
    if missing:
        raise ValueError(f"provenance record lacks {missing}")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with h5py.File(tmp, "w") as f:
        f.attrs["schema"] = SCHEMA
        f.attrs["energy"] = gs.energy
        f.attrs["symmetry"] = gs.symmetry
        f.attrs["sector"] = gs.sector
        f.attrs["provenance"] = json.dumps(rec, default=str)
        f.attrs["model"] = spec.to_json()
        g = f.create_group("sweeps")
        for key in gs.sweeps[0]:
            g.create_dataset(key, data=np.array([s[key] for s in gs.sweeps]))
        o = f.create_group("observables")
        for k, v in observables.items():
            o.create_dataset(k, data=np.asarray(v))
        ent = (gs.extra or {}).get("entanglement")
        if ent is not None:
            write_entanglement(f, ent)
    os.replace(tmp, path)
    side = path.with_suffix(".json")
    tmpj = side.with_name(side.name + f".tmp{os.getpid()}")
    tmpj.write_text(json.dumps({"schema": SCHEMA, "energy": gs.energy, "symmetry": gs.symmetry, "sector": gs.sector,
                                "provenance": rec, "sweeps": gs.sweeps, "extra": gs.extra}, indent=1, default=str))
    os.replace(tmpj, side)
    return path


def read_result(path) -> dict:
    """A result file (the ``.h5`` or its ``.json`` sidecar) as plain Python objects: {"schema", "energy",
    "symmetry", "sector", "provenance", "sweeps", "observables" (from HDF5 only), "model" (from HDF5 only)}."""
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    import h5py
    with h5py.File(path, "r") as f:
        keys = list(f["sweeps"].keys())
        n = len(f["sweeps"][keys[0]]) if keys else 0
        sweeps = [{k: f["sweeps"][k][i].item() for k in keys} for i in range(n)]
        return {"schema": str(f.attrs["schema"]), "energy": float(f.attrs["energy"]),
                "symmetry": str(f.attrs["symmetry"]), "sector": int(f.attrs["sector"]),
                "provenance": json.loads(f.attrs["provenance"]), "model": json.loads(f.attrs["model"]),
                "sweeps": sweeps, "observables": {k: f["observables"][k][()] for k in f["observables"]}}


def write_entanglement(f, ent):
    """Group ``entanglement`` of a result file (the ITensors driver writes the same layout): datasets bonds, S_vn,
    S_renyi2, chi; spectra/<bond>/{schmidt, charge_2Sz}; with per-sweep records also sweep, S_vn_sweeps and
    S_renyi2_sweeps (sweep x bond). Bond b is the cut after b sites (``finite_cyl``)."""
    g = f.create_group("entanglement")
    for k in ("bonds", "S_vn", "S_renyi2", "chi"):
        g.create_dataset(k, data=np.asarray(ent[k]))
    sp = g.create_group("spectra")
    for b, r in ent["spectra"].items():
        h = sp.create_group(str(b))
        h.create_dataset("schmidt", data=np.asarray(r["schmidt"], dtype=float))
        if "charge_2Sz" in r:
            h.create_dataset("charge_2Sz", data=np.asarray(r["charge_2Sz"], dtype=int))
    rows = ent.get("sweeps")
    if rows:
        g.create_dataset("sweep", data=np.asarray([r["sweep"] for r in rows], dtype=int))
        g.create_dataset("S_vn_sweeps", data=np.asarray([r["S_vn"] for r in rows], dtype=float))
        g.create_dataset("S_renyi2_sweeps", data=np.asarray([r["S_renyi2"] for r in rows], dtype=float))
    return g
