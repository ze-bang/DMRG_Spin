"""Command line: ``dmrg run <config.toml>``, ``dmrg spec-check <model.json>``, ``dmrg support <model.json>``,
``dmrg validate <tier>``.

``dmrg run --help`` lists every config key with its default; a config with an unknown key is refused, with the
closest known key suggested.
"""
from __future__ import annotations

import argparse
import difflib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

from . import lattice, run
from .backends import BACKENDS, chi_ramp
from .model import ModelSpec, check_symmetry, j_xxz

# section -> key -> (default, help). The defaults are the ones `dmrg run` uses when a key is absent.
KEYS = {
    "model": {
        "file": (None, "model file (dmrg_suite.model/1, or spin_model/1 with the spin_model package); if given, "
                       "the builder keys below are not used"),
        "cluster": (None, "spin_model/1 files only: a cluster replacing the file's lattice-form one, e.g. "
                          "{L = [2, 4], bc = [\"infinite\", \"periodic\"]}"),
        "lattice": ({"kind": "chain", "Lx": 16}, "lattice to build: a table with the keys of [model.lattice]"),
        "J": ([1.0], "couplings of neighbour shells 1, 2, ... (J1, J2, ...)"),
        "Delta": (1.0, "XXZ anisotropy: J_k (Sx Sx + Sy Sy + Delta Sz Sz) on every shell"),
        "name": (None, "model name recorded in the result (default: built from the parameters)"),
    },
    "model.lattice": {
        "kind": ("chain", "chain | square | triangular | honeycomb | kagome"),
        "Lx": (16, "cells along the MPS direction (sites, for the chain)"),
        "Ly": (1, "cells around the cylinder (width); 1 for the chain"),
        "boundary": ("open", "open | cylinder | torus; for the chain open | ring"),
        "order": ("column", "MPS path: column (x outer) | row (y outer)"),
        "nshells": (None, "neighbour shells to build (default: max(2, len(J)))"),
        "allow_alias": (False, "keep every image on clusters too small for the shells (otherwise refused)"),
    },
    "run": {
        "backend": ("tenpy", " | ".join(BACKENDS)),
        "symmetry": ("U1:Sz", "U1:Sz | SU2 (block2) | none (TeNPy)"),
        "sector": (0, "target 2 S^z (U1:Sz) or 2 S (SU2)"),
        "measure": ([], "observables (TeNPy): Sz, SzSz, string"),
        "out": (None, "result file (.h5, with a .json sidecar); omitted: print only"),
        "threads": (None, "threads (default: OMP_NUM_THREADS, else every CPU this process may use; TeNPy at most 4)"),
        "allow_dirty": (False, "write a result from a source tree with uncommitted changes (recorded)"),
    },
    "schedule": {
        "chi_max": (256, "final bond dimension (SU2: multiplets)"),
        "chi0": (32, "first bond dimension of the ramp chi0, 2 chi0, ... < chi_max"),
        "sweeps_per_stage": (1, "sweeps at each ramp bond dimension"),
        "final_sweeps": (4, "sweeps at chi_max (mixer on for the first only)"),
        "mixer": (1e-5, "mixer (TeNPy) / noise (block2) amplitude during the ramp"),
        "cutoff": (1e-12, "discard singular values below this"),
        "solver_tol": (1e-10, "local eigensolver tolerance (1e-12 for energies to 1e-10)"),
        "seed": (0, "random seed"),
        "stop_after_s": (None, "wall-time budget in seconds"),
    },
}


class ConfigError(ValueError):
    """A config file with an unknown section or key, or a value of the wrong kind."""


def keys_help() -> str:
    lines = ["config keys (TOML), with the default used when a key is absent:"]
    for sec, keys in KEYS.items():
        lines.append(f"  [{sec}]")
        for k, (d, h) in keys.items():
            dv = "none" if d is None else json.dumps(d)
            lines.append(f"    {k:<17} = {dv:<28} {h}")
    return "\n".join(lines)


def _unknown(where: str, key: str, known) -> ConfigError:
    near = difflib.get_close_matches(key, list(known), n=1)
    hint = f"; did you mean {near[0]!r}?" if near else f"; known: {', '.join(known)}"
    return ConfigError(f"unknown key {key!r} in [{where}]{hint}")


def check_config(cfg: dict) -> dict:
    """Refuse unknown sections and keys (with the closest known one); return cfg with defaults filled in."""
    out = {}
    for sec in cfg:
        if sec not in ("model", "run", "schedule"):
            raise _unknown("top level", sec, ["model", "run", "schedule"])
    for sec in ("model", "run", "schedule"):
        given = cfg.get(sec, {})
        if not isinstance(given, dict):
            raise ConfigError(f"[{sec}] must be a table")
        for k in given:
            if k not in KEYS[sec]:
                raise _unknown(sec, k, KEYS[sec])
        out[sec] = {k: given.get(k, d) for k, (d, _) in KEYS[sec].items()}
    if "file" not in cfg.get("model", {}):
        lat = cfg.get("model", {}).get("lattice", KEYS["model"]["lattice"][0])
        if not isinstance(lat, dict):
            raise ConfigError("[model] lattice must be a table, e.g. lattice = {kind = \"chain\", Lx = 16}")
        for k in lat:
            if k not in KEYS["model.lattice"]:
                raise _unknown("model.lattice", k, KEYS["model.lattice"])
        out["model"]["lattice"] = {k: lat.get(k, d) for k, (d, _) in KEYS["model.lattice"].items()}
    return out


def spec_from_config(m: dict) -> ModelSpec:
    if m.get("file"):           # dmrg_suite.model/1 or spin_model/1; "cluster" replaces a lattice-form cluster
        from .spinmodel import load
        return load(m["file"], cluster=m.get("cluster"))
    J = tuple(float(x) for x in (m["J"] if isinstance(m["J"], list) else [m["J"]]))
    lat = dict(m["lattice"])
    if lat["nshells"] is None:
        lat["nshells"] = max(2, len(J))
    kind = lat.pop("kind")
    if kind == "chain":
        L = lattice.chain(lat["Lx"], lat["boundary"], nshells=lat["nshells"], order=lat["order"],
                          allow_alias=lat["allow_alias"])
    else:
        L = lattice.build(kind, **lat)
    return j_xxz(L, J, float(m["Delta"]), name=m.get("name"))


def schedule_from_config(sc: dict):
    return chi_ramp(int(sc["chi_max"]), chi0=int(sc["chi0"]), final_sweeps=int(sc["final_sweeps"]),
                    sweeps_per_stage=int(sc["sweeps_per_stage"]), mixer=float(sc["mixer"]),
                    cutoff=float(sc["cutoff"]), solver_tol=float(sc["solver_tol"]), seed=int(sc["seed"]),
                    stop_after_s=sc["stop_after_s"])


def cmd_run(path, allow_dirty=False, threads=None):
    raw = tomllib.loads(Path(path).read_text())
    cfg = check_config(raw)
    spec = spec_from_config(cfg["model"])
    rc = cfg["run"]
    sym = None if str(rc["symmetry"]).lower() == "none" else rc["symmetry"]
    gs, obs, rec = run.ground_state(spec, rc["backend"], schedule_from_config(cfg["schedule"]), symmetry=sym,
                                    sector=int(rc["sector"]), measure=rc["measure"], out=rc["out"],
                                    allow_dirty=allow_dirty or rc["allow_dirty"], config=raw,
                                    threads=threads or rc["threads"])
    return {"energy": gs.energy, "N": spec.N, "backend": gs.backend, "symmetry": gs.symmetry, "sector": gs.sector,
            "sweeps": len(gs.sweeps), "last_sweep": gs.sweeps[-1], "wall_s": gs.wall_s,
            "model_hash": rec["model_hash"], "suite_commit": rec["suite_commit_short"],
            "suite_version": rec["suite_version"], "out": rc["out"]}


def main(argv=None):
    p = argparse.ArgumentParser(prog="dmrg", description="DMRG for quantum spin lattice models over TeNPy and block2.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a ground-state search from a TOML config",
                       description="Run a ground-state search from a TOML config and print a JSON summary.",
                       epilog=keys_help(), formatter_class=argparse.RawDescriptionHelpFormatter)
    r.add_argument("config", help="TOML config file")
    r.add_argument("--allow-dirty", action="store_true", help="same as [run] allow_dirty = true")
    r.add_argument("--threads", type=int, help="same as [run] threads")
    s = sub.add_parser("spec-check", help="check a ModelSpec: declared symmetries, and on <= 16 sites every "
                                          "backend against exact diagonalization",
                       description="Check a ModelSpec JSON file: verify each declared symmetry on its terms; on at "
                                   "most 16 sites also run the spec gate (every installed backend that claims the "
                                   "model against exact diagonalization to 1e-9).")
    s.add_argument("model", help="model file (dmrg_suite.model/1 or spin_model/1)")
    u = sub.add_parser("support", help="print the support/1 answer for a model file: which tasks dmrg_suite can run "
                                       "on it, with which engine, or why not",
                       description="Print the support/1 answer (JSON) for a model file: for each task (ground_state, "
                                   "spectrum, thermodynamics, dynamics, quench, classical_order) whether dmrg_suite "
                                   "can run it, the engine that would, and every engine's verdict with its reason. "
                                   "Nothing is run.")
    u.add_argument("model", help="model file (spin_model/1, or dmrg_suite.model/1)")
    u.add_argument("--cluster", help="spin_model/1 lattice-form files only: a cluster (JSON) replacing the file's, e.g. "
                                     "'{\"L\": [2], \"bc\": \"infinite\"}'")
    v = sub.add_parser("validate", help="run the test tiers (needs a source checkout with tests/)",
                       description="tier0: unit and spec tests (minutes); tier1: exact results (minutes on 8 "
                                   "threads); all: both.")
    v.add_argument("tier", choices=["tier0", "tier1", "all"])
    a = p.parse_args(argv)

    if a.cmd == "run":
        try:
            out = cmd_run(a.config, a.allow_dirty, a.threads)
        except ConfigError as e:
            sys.exit(f"dmrg run: {a.config}: {e}")
        print(json.dumps(out, default=str))
    elif a.cmd == "spec-check":
        from .spinmodel import load
        spec = load(a.model)
        out = {"model_hash": spec.hash(), "N": spec.N, "declared": spec.symmetry, "verified": []}
        for sym in spec.symmetry:
            check_symmetry(spec, sym)
            out["verified"].append(sym)
        if spec.N <= 16:
            out["spec_gate"] = run.spec_gate(spec)
        else:
            out["spec_gate"] = "skipped: N > 16; run the gate on a <= 16-site instance of the same family"
        print(json.dumps(out, indent=1, default=str))
    elif a.cmd == "support":
        from .spinmodel import support_answer
        print(json.dumps(support_answer(a.model, json.loads(a.cluster) if a.cluster else None), indent=1))
    elif a.cmd == "validate":
        marks = {"tier0": "tier0", "tier1": "tier1", "all": "tier0 or tier1"}[a.tier]
        tests = Path(__file__).resolve().parent.parent / "tests"
        if not tests.is_dir():
            sys.exit("dmrg validate: the tests are not installed with the package; run it from a source checkout "
                     "(pip install -e \".[tenpy,block2,test]\"), or there: python -m pytest -m tier0 tests")
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", "-m", marks, str(tests)]))


if __name__ == "__main__":
    main()
