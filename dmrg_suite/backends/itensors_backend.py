"""ITensorMPS backend: finite two-site DMRG and real-time TDVP through the Julia package DMRGSuiteJL
(``dmrg_suite/backends/itensors``), on the CPU (backend name ``itensors``) or on an NVIDIA GPU (``itensors-gpu``,
CUDA.jl; dense tensors, or U(1) block-sparse ones). Spin 1/2 and 1, U(1) or no symmetry, complex couplings, any-range
many-body terms (several factors on one site: spin 1/2 only; check() refuses them for spin 1).

How it runs: the spec and each job go to Julia as JSON files; one Julia process per device is kept for the Python
process (``JuliaSession``; start-up with CUDA is 1-3 minutes, paid once) and answers with JSON. The suite's HDF5
result is written by ``run.ground_state`` as for every backend; the Julia driver also writes it standalone
(``driver.jl JOB.json`` with verb ``run``). Julia's tensors stay in Julia: ``GroundState.psi`` is a handle
(``JuliaState``) to the latest state only, so measure right after the run.

Conventions (fenced by tests/test_s4.py against the suite's dense ED): see the module docstring of
``itensors/src/DMRGSuiteJL.jl``. In short, spin matrices with hbar = 1, the rightmost factor acts first, ModelSpec site
k is MPS site k + 1, and ``Schedule.cutoff`` (on singular values) is passed squared, as ITensors' cutoff bounds the
discarded weight. ITensors' local eigensolver defaults (Krylov dimension 3, one restart) are kept; ``raw_options``
passes any ``dmrg`` keyword verbatim (e.g. a schedule given as ``maxdim``, ``noise``, ``cutoff`` lists).

Environment:
- ``DMRG_SUITE_JULIA``: the julia binary (default ``julia`` on PATH; tested with Julia 1.10.10);
- ``DMRG_SUITE_JULIA_PROJECT``: the Julia project (default the backend folder, whose Manifest pins ITensors 0.9.32,
  ITensorMPS 0.4.2, CUDA.jl 5.11.1, HDF5.jl 0.17.2); the depot is Julia's default (~/.julia) unless
  ``JULIA_DEPOT_PATH`` says otherwise; ``JULIA_LOAD_PATH`` defaults to ``@:@stdlib`` (no user environments);
- ``DMRG_SUITE_SCRATCH``: where job files go (default the system's temporary folder).
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import _removed
from ..model import ModelSpec
from . import BackendNotInstalled, GroundState, Schedule, Unsupported, neel

CAPS = {"ground_state": {"U1:Sz", "none"}, "S": {0.5, 1.0}, "measure": {"Sz", "SzSz", "variance"},
        "bc": {"finite"}, "evolve": {"tdvp"}}
JL_DIR = Path(__file__).resolve().parent / "itensors"
# ITensorMPS dmrg keywords that define the sweeps: refused in raw_options together with chi stages
SCHEDULE_KEYS = {"nsweeps", "maxdim", "mindim", "cutoff", "noise"}
LOG_PREFIX = "DMRGSUITE-LOG "      # stdout lines of a running Julia job that go to the logger dmrg_suite.infinite_gpu
_jlog = logging.getLogger("dmrg_suite.infinite_gpu")


class JuliaError(RuntimeError):
    """The Julia process failed a job (the message holds Julia's error and backtrace) or exited."""


class JuliaSession:
    """One Julia process running ``driver.jl --serve`` on one device. ``call(job)`` sends a job (a dict) and returns
    its result (a dict). Julia's other output is passed through to stderr."""

    def __init__(self, device="cpu"):
        if device not in ("cpu", "gpu"):
            raise ValueError(f"device cpu or gpu, not {device!r}")
        self.device = device
        self.julia = os.environ.get("DMRG_SUITE_JULIA", "julia")
        if shutil.which(self.julia) is None:
            raise BackendNotInstalled(f"backend {'itensors-gpu' if device == 'gpu' else 'itensors'!r} needs Julia "
                                      f"(1.10) with the project in dmrg_suite/backends/itensors instantiated; julia "
                                      f"was not found (set DMRG_SUITE_JULIA to the binary). See docs/features.md "
                                      f"(ITensorMPS backend).")
        self.project = os.environ.get("DMRG_SUITE_JULIA_PROJECT", str(JL_DIR))
        self.tmp = Path(tempfile.mkdtemp(prefix="dmrg_suite_jl_", dir=os.environ.get("DMRG_SUITE_SCRATCH")))
        env = dict(os.environ)
        env.setdefault("JULIA_PKG_OFFLINE", "true")
        # the project's Manifest alone decides: preferences of ~/.julia/environments (e.g. a system MPI for MPI.jl)
        # would otherwise reach HDF5_jll and change which library it loads (an MPI library that clashes with the system's)
        env.setdefault("JULIA_LOAD_PATH", "@:@stdlib")
        cmd = [self.julia, f"--project={self.project}", "--startup-file=no", "--threads=1",
               str(JL_DIR / "driver.jl"), "--serve", "--device", device]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True,
                                     bufsize=1, env=env, cwd=self.tmp)
        self._k = 0
        self._wait(lambda line: line.startswith("DMRGSUITE-READY"), "start-up")
        self.info = self.call({"verb": "info"})
        atexit.register(self.close)

    def alive(self):
        return self.proc.poll() is None

    def _wait(self, done, what):
        for line in self.proc.stdout:
            if done(line):
                return line
            if line.startswith(LOG_PREFIX):      # a progress line of a running job (verb idmrg): to the logger
                _jlog.info("%s", line[len(LOG_PREFIX):].rstrip("\n"))
                continue
            sys.stderr.write(line)
        raise JuliaError(f"julia ({self.device}) exited during {what} with code {self.proc.wait()}; cmd "
                         f"{self.julia} --project={self.project}; its stderr is above")

    def call(self, job: dict) -> dict:
        if not self.alive():
            raise JuliaError(f"julia ({self.device}) is not running (exit code {self.proc.poll()})")
        self._k += 1
        jp, rp = self.tmp / f"job{self._k}.json", self.tmp / f"res{self._k}.json"
        job = dict(job, result=str(rp))
        jp.write_text(json.dumps(job, default=_jsonable))
        self.proc.stdin.write(f"{jp}\n")
        self.proc.stdin.flush()
        line = self._wait(lambda l: l.startswith(("DMRGSUITE-DONE ", "DMRGSUITE-ERROR ")) and l.split(" ", 1)[1].strip()
                          == str(jp), f"job {job.get('verb')}")
        res = json.loads(rp.read_text())
        jp.unlink(missing_ok=True)
        rp.unlink(missing_ok=True)
        if line.startswith("DMRGSUITE-ERROR"):
            if res.get("unsupported"):
                raise Unsupported(res["error"].split("\n")[0].removeprefix("Unsupported: "))
            raise JuliaError(f"julia ({self.device}) failed job {job.get('verb')}:\n{res.get('error', '?')[:6000]}")
        return res

    def spec_file(self, spec: ModelSpec) -> str:
        """The spec as canonical JSON (its SHA-256 is spec.hash(), which Julia records)."""
        p = self.tmp / f"spec-{spec.hash()[:16]}.json"
        if not p.exists():
            spec.save(p)
        return str(p)

    def close(self):
        if getattr(self, "proc", None) is not None and self.alive():
            try:
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=60)
            except (OSError, ValueError, subprocess.TimeoutExpired):      # its pipe is closed, or it hangs
                self.proc.kill()
        shutil.rmtree(self.tmp, ignore_errors=True)


def _jsonable(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON serialisable: {type(x)}")


def _same_site(ops) -> bool:
    """True when a term has two factors other than Id on one site (DMRGSuiteJL drops Id, then merges per site)."""
    sites = [s for o, s in ops if o != "Id"]
    return len(sites) != len(set(sites))


_SESSIONS: dict = {}


def session(device="cpu") -> JuliaSession:
    """The Julia process of this Python process for ``device`` (started on first use)."""
    s = _SESSIONS.get(device)
    if s is None or not s.alive():
        s = _SESSIONS[device] = JuliaSession(device)
    return s


@dataclass
class JuliaState:
    """Handle to an MPS kept in a Julia session (only the latest one is kept)."""
    session: JuliaSession
    id: int
    device: str


class ItensorsBackend:
    caps = CAPS

    def __init__(self, device="cpu"):
        self.device = device
        self.name = "itensors-gpu" if device == "gpu" else "itensors"

    @property
    def session(self) -> JuliaSession:
        return session(self.device)

    @property
    def version(self):
        info = self.session.info
        v = info["versions"]
        dev = info["device"]
        gpu = f"; {dev.get('name')}, CUDA.jl {dev.get('cuda_jl')}" if self.device == "gpu" else ""
        return (f"{info['backend_version']}{gpu}; julia {v['julia']}; manifest {v['manifest_sha256'][:12]}")

    def check(self, spec: ModelSpec, symmetry):
        if (symmetry or "none") not in CAPS["ground_state"]:
            raise Unsupported(f"{self.name}: symmetry {symmetry!r} not supported (U1:Sz or none; SU2 runs on block2)")
        if spec.mixed_S or spec.S_list[0] not in CAPS["S"]:
            raise Unsupported(f"{self.name}: one S for every site, S = 1/2 or 1 (this spec has S = "
                              f"{sorted(set(spec.S_list))}; any S and mixed S run on tenpy)")
        if spec.infinite:
            raise Unsupported(f"{self.name}: finite MPS only (infinite MPS run on tenpy)")
        if spec.N < 2:
            raise Unsupported(f"{self.name}: 2 or more sites (ITensorMPS's dmrg and tdvp refuse a single site; this "
                              f"spec has {spec.N}; it runs on tenpy)")
        # the translator (DMRGSuiteJL.merge_sites) multiplies factors on one site for spin 1/2 only; refused here
        # too, so that claims() lists only what runs
        if spec.S_list[0] != 0.5 and any(_same_site(ops) for _, ops in spec.terms):
            raise Unsupported(f"{self.name}: several factors on one site need spin 1/2 (this spec has S = "
                              f"{spec.S_list[0]} and, e.g., a single-ion term; it runs on tenpy)")

    def _init(self, spec, schedule: Schedule, symmetry, sector):
        if isinstance(schedule.init, (list, tuple)):
            sz = [float(z) for z in schedule.init]
            if len(sz) != spec.N:
                raise ValueError(f"init has {len(sz)} S^z values for {spec.N} sites")
            if symmetry == "U1:Sz" and round(2 * sum(sz)) != sector:
                raise ValueError(f"init has 2 S^z = {round(2 * sum(sz))}, the sector is {sector}")
            return sz
        if schedule.init == "neel":
            return neel(spec, sector)
        if schedule.init == "random":
            return "random"      # with U1:Sz a random state of the sector (ground_state passes init_sz)
        raise Unsupported(f"{self.name}: init must be 'neel', 'random' or a list of S^z values, not {schedule.init!r}")

    def ground_state(self, spec: ModelSpec, schedule: Schedule, symmetry="U1:Sz", sector=0, threads=None, psi0=None,
                     keep_state=False, entanglement=None, save_psi=None, export_psi=None, stage_variance=False):
        """Two-site DMRG; ``sector`` (2 S^z) is that of the initial state (U1:Sz keeps it): the product state
        ``schedule.init`` (S^z values; 'neel' = ``backends.neel``), or with init 'random' and the seed
        ``schedule.seed`` a random MPS of bond dimension min(16, first chi), with U1:Sz made of the Néel state of the
        sector by random charge-conserving two-site gates (ITensorMPS ``random_mps(sites, state)``). ``psi0`` (warm
        starts) is not offered yet. The state stays in Julia (``gs.psi``, the latest only).
        Chi stages (``Schedule.stage_E_tol``, ``stage_mixer_sweeps``) as on block2; ``stage_variance``: every stage
        row (``extra["stages"]``) also gets the kept state's <H> and <H^2> - <H>^2 (``inner(H, psi, H, psi)``),
        measured at the end of the stage (``run.ground_state`` sets it for ``measure=("variance",)`` with a stage
        option).
        ``entanglement``: None, or {"spectrum_bonds": [...], "per_sweep": bool} (``finite_cyl.options``): the final
        state's entanglement record (``finite_cyl`` module docstring) goes to ``gs.extra["entanglement"]``, with the
        per-sweep entropies under "sweeps" and the middle bond's in each sweep record (``S_vn_mid``).
        ``save_psi``: write the final MPS to this path in ITensors' own HDF5 format (group "psi");
        ``export_psi``: in the suite's plain format dmrg_suite.mps/1 (``finite_cyl.load_mps`` reads it into TeNPy)."""
        if psi0 is not None:
            raise Unsupported(f"{self.name}: warm starts (psi0) are not offered yet")
        symmetry = symmetry or "none"
        self.check(spec, symmetry)
        schedule.check_stages()
        clash = sorted(set(schedule.raw_options or {}) & SCHEDULE_KEYS)
        if clash and (schedule.staged() or stage_variance):
            raise Unsupported(f"{self.name}: chi-stage options and stage_variance with raw_options {clash}, which set "
                              "the sweeps themselves (local-solver options such as eigsolve_krylovdim are fine)")
        s = self.session
        sch = schedule.to_dict()
        sch["init"] = self._init(spec, schedule, symmetry, sector)
        if sch["init"] == "random" and symmetry == "U1:Sz":
            sch["init_sz"] = neel(spec, sector)
        job = {"verb": "ground_state", "spec": s.spec_file(spec), "symmetry": symmetry, "sector": sector,
               "schedule": sch, "threads": threads, "keep": True}
        if stage_variance:
            job["stage_variance"] = True
        if entanglement is not None:
            from ..finite_cyl import options
            job["entanglement"] = options(spec, entanglement)
        if save_psi is not None:
            job["save_psi"] = str(save_psi)
        if export_psi is not None:
            job["export_psi"] = str(export_psi)
        res = s.call(job)
        sweeps = res.pop("sweeps")
        extra = {k: v for k, v in res.items() if k != "state"}
        extra["schedule"] = schedule.to_dict()
        extra["stopped_early"] = res["stopped_early"]
        extra["chi_unit"] = "states"
        return GroundState(energy=float(res["energy"]), sweeps=sweeps, backend=self.name, backend_version=self.version,
                           symmetry=symmetry, sector=sector, wall_s=float(res["wall_s"]),
                           psi=JuliaState(s, int(res["state"]), self.device), extra=extra)

    def check_excited(self, spec: ModelSpec, symmetry):
        """The refusals of ``excited`` (``run.check_excited``): those of ``check``, then excited states altogether."""
        self.check(spec, symmetry)
        raise Unsupported(f"{self.name}: excited states are not offered yet (tenpy, block2)")

    def excited(self, spec, schedule, symmetry="U1:Sz", **kw):
        self.check_excited(spec, symmetry)

    def measure(self, gs: GroundState, observables):
        observables = list(observables)
        if not observables:
            return {}
        bad = [o for o in observables if o not in CAPS["measure"]]
        if bad:
            raise Unsupported(f"{self.name}: observables {bad} (have {sorted(CAPS['measure'])})")
        out = {}
        rows = gs.extra.get("stages") or []
        if "variance" in observables and rows and "variance" in rows[-1]:
            out["variance"] = float(rows[-1]["variance"])         # the final state's, measured at the run's end
            observables = [o for o in observables if o != "variance"]
            if not observables:
                return out
        st = gs.psi
        if not isinstance(st, JuliaState):
            raise ValueError("measure needs a GroundState from this backend")
        res = st.session.call({"verb": "measure", "state": st.id, "observables": observables})["observables"]
        for k, v in res.items():
            out[k] = float(v) if k == "variance" else np.asarray(v, dtype=float)
        return out

    def evolve(self, spec: ModelSpec, times, dt, chi, psi: GroundState | None = None, init=None, method="tdvp",
               nsite=2, cutoff=1e-12, symmetry="none", observables=("Sz",), threads=None, solver=None):
        """Real time, |psi(t)> = exp(-i H t)|psi(0)>, by TDVP (``nsite`` 2 grows the bond dimension up to ``chi``; 1
        keeps it). Start from ``psi`` (a GroundState of this backend, the latest run) or from the product state
        ``init`` (S^z values). ``times`` ascend from 0; each interval is split into steps of about ``dt``.
        Returns {"t", "chi", "norm", "wall_s", <observable>: array (time, ...)}."""
        if method != "tdvp":
            raise Unsupported(f"{self.name}: evolve method {method!r} (only tdvp)")
        self.check(spec, symmetry)
        s = self.session
        job = {"verb": "evolve", "spec": s.spec_file(spec), "symmetry": symmetry or "none", "times": list(times),
               "dt": dt, "chi": chi, "cutoff": cutoff, "nsite": nsite, "observables": list(observables),
               "threads": threads, "solver": solver or {}}
        if psi is not None:
            if not isinstance(psi.psi, JuliaState) or psi.psi.session is not s:
                raise ValueError("psi must be a GroundState of this backend and device")
            job["state"] = psi.psi.id
        else:
            if init is None:
                raise ValueError("give psi or init")
            job["init"] = [float(z) for z in init]
        res = s.call(job)
        for k in ("t", "chi", "norm", "wall_s", *observables):
            res[k] = np.asarray(res[k], dtype=float)
        return res

    def kick_quench(self, spec: ModelSpec, times, dt, chi, kicks, psi: GroundState | None = None, file=None,
                    group="psi", retag=None, ops=("Sx", "Sy", "Sz"), nsite=2, cutoff=1e-12, gse=0, gse_cutoff=1e-8,
                    solver=None, out=None, threads=None) -> dict:
        """Kick correlator after a quench: G_m[a, i](t) = <psi(t)| O^a_i |phi_m(t)>,
        psi(0) the start (``psi``, a GroundState of this backend, or the MPS in ``file``, e.g. an MPS on Qubit sites with
        ``retag=("Qubit", "S=1/2")``), phi_m(0) = B_m psi(0) for each kick (chain position, op name), both evolved by
        the same TDVP steps under ``spec``. ``ops``: the measured operators (spin, Pauli = 2 S). ``gse`` > 0: a global
        Krylov expansion of that many vectors before every step. ``out``: a JSONL file the Julia side appends one
        line per record to as it goes. Start states with quantum numbers are refused. Returns the Julia record with
        ``G`` = array [t, kick, op, site] (complex)."""
        s = self.session
        job = {"verb": "kick_quench", "spec": s.spec_file(spec), "times": [float(t) for t in times], "dt": float(dt),
               "chi": int(chi), "kicks": [[int(j), str(o)] for j, o in kicks], "ops": list(ops), "nsite": int(nsite),
               "cutoff": float(cutoff), "gse": int(gse), "gse_cutoff": float(gse_cutoff), "solver": solver or {},
               "out": str(out) if out else None, "threads": threads}
        if psi is not None:
            if not isinstance(psi.psi, JuliaState) or psi.psi.session is not s:
                raise ValueError("psi must be a GroundState of this backend and device")
            job["state"] = psi.psi.id
        elif file is not None:
            job.update(file=str(file), group=group, retag=list(retag) if retag else None)
        else:
            raise ValueError("give psi or file")
        res = s.call(job)
        res["G"] = np.asarray(res["G_re"], dtype=float) + 1j * np.asarray(res["G_im"], dtype=float)
        for k in ("t", "chi_psi", "norm_psi", "E_psi", "wall_s"):
            res[k] = np.asarray(res[k], dtype=float)
        return res

    # ---- readouts on a kept or stored state (finite_cyl) ------------------------------------------------------------
    def _state_job(self, gs, file, group="psi"):
        if gs is not None:
            st = gs.psi
            if not isinstance(st, JuliaState) or st.session is not self.session:
                raise ValueError("gs must be a GroundState of this backend and device (the latest run)")
            return {"state": st.id}
        if file is None:
            raise ValueError("give gs or file")
        return {"file": str(file), "group": group}

    def entanglement(self, gs: GroundState | None = None, spectrum_bonds=None, file=None, group="psi") -> dict:
        """The entanglement record (``finite_cyl`` module docstring) of the latest state (``gs``) or of an MPS in an
        ITensors HDF5 file; ``spectrum_bonds`` default: the middle bond."""
        job = dict(self._state_job(gs, file, group), verb="entanglement")
        if spectrum_bonds is not None:
            job["spectrum_bonds"] = [int(b) for b in spectrum_bonds]
        return self.session.call(job)

    def expect_products(self, products, gs: GroundState | None = None, file=None, group="psi") -> np.ndarray:
        """<prod_k op_k> for each product [c, [[op, site], ...]] (op Sz, Sx, Sy, Sp, Sm; one op per site; sites as in
        the spec), e.g. the loops of ``finite_cyl.loop_products``. Complex array."""
        job = dict(self._state_job(gs, file, group), verb="expect_products", products=list(products))
        res = self.session.call(job)
        return np.asarray(res["re"], dtype=float) + 1j * np.asarray(res["im"], dtype=float)

    def energy_of(self, spec: ModelSpec, gs: GroundState) -> float:
        """<psi|H|psi>/<psi|psi> + constant of the latest state under another spec on the same sites (e.g. a bulk
        region's terms, ``finite_cyl.region_spec``)."""
        s = self.session
        job = dict(self._state_job(gs, None), verb="energy_of_state", spec=s.spec_file(spec))
        return float(s.call(job)["energy"])

    def export_mps(self, out, gs: GroundState | None = None, file=None, group="psi", energy=None,
                   model_hash="") -> dict:
        """Write the latest state, or the MPS in an ITensors HDF5 file (``save_psi``), in the format dmrg_suite.mps/1."""
        job = dict(self._state_job(gs, file, group), verb="export_mps", out=str(out), model_hash=model_hash)
        if energy is not None:
            job["energy"] = float(energy)
        return self.session.call(job)

    # ---- checks used by the tests ---------------------------------------------------------------------------------
    def dense_hamiltonian(self, spec: ModelSpec) -> np.ndarray:
        """H as a dense matrix in the suite's ED basis (``ed.basis``), built through the ITensors translator."""
        s = self.session
        res = s.call({"verb": "dense", "spec": s.spec_file(spec)})
        return np.asarray(res["re"]) + 1j * np.asarray(res["im"])

    def energy_of_state(self, spec: ModelSpec, file, group="psi", retag=None) -> dict:
        """<psi|H|psi>/<psi|psi> of an MPS stored in an ITensors HDF5 file (e.g. a ground state written by another
        ITensors code, whose sites are tagged Qubit: retag=("Qubit", "S=1/2")), with H the spec's MPO on the state's
        own sites."""
        s = self.session
        return s.call({"verb": "energy_of_state", "spec": s.spec_file(spec), "file": str(file), "group": group,
                       "retag": list(retag) if retag else None})


# Names removed in 2.0.0, refused with what to use instead (dmrg_suite/_removed.py).
_REMOVED = {"close_sessions": "nothing: each Julia session closes itself when Python exits"}


def __getattr__(name):
    _removed.refuse_name(__name__, name, _REMOVED)
