"""block2 backend: finite two-site DMRG for spin 1/2, U(1) (SGB mode) or SU(2), real couplings.

Conventions, each fenced by a test in tests/test_tier0.py:
- spin models need ``SymmetryTypes.SGB``; ``SZ`` raises an IndexError in the MPO build;
- SU(2) needs ``finalize(adjust_order=False)``, otherwise "Empty Hamiltonian";
- the SU(2) form of J S_i.S_j is ``(T+T)0`` with coefficient -sqrt(3)/2 J;
- in SU(2) mode the target 2S goes in ``spin=`` (a nonzero ``heis_twosz`` there gives no states: "Cannot generate
  initial guess");
- block2's ``cutoff`` is a threshold on density-matrix weights (squared singular values), while ``Schedule.cutoff``
  (and TeNPy's ``svd_min``) is on singular values, so the backend passes ``cutoff ** 2``. Passed unsquared, it
  discards weights up to 1e-12 each, about 1e-10 per bond, and leaves a 24-site cylinder's energy 3e-9 high at any chi.

Threads. block2 calls BLAS from inside its own OpenMP threads and turns nested OpenMP on (max-active-levels 2) for
the whole process. Two guards make that safe on every BLAS setup; both do nothing where they do not apply:
- ``blas_for_block2``: on systems whose numpy and block2 link FlexiBLAS with a multithreaded BLIS-family backend
  (AOCL-BLAS, BLIS), each block2 thread opens its own BLAS team and the run stalls (a 24-site cylinder that takes
  1.3 s on one thread did not finish in 45 s on eight). Holding FlexiBLAS at one thread is not enough: once numpy has
  made a BLAS call in the process the stall returns. So while block2 runs, FlexiBLAS is switched to a backend that
  runs serially inside a caller's parallel region (OpenBLAS or MKL) at one thread, and its backend and thread count
  are restored afterwards, so numpy and TeNPy keep their threaded BLAS. Without FlexiBLAS (PyPI's block2 wheel
  bundles MKL, which block2 controls itself) it does nothing.
- ``openmp_restored``: block2 leaves max-active-levels at 2 and its own thread count set. On a BLIS-family LAPACK, a
  later numpy eigh or SVD then opens a team inside each of its threads (a 924 x 924 eigh: 22 s instead of 0.07 s).
  Every OpenMP runtime in the process (GNU libgomp, Intel libiomp5, LLVM libomp: block2 builds link one of them;
  PyPI's wheel carries its own copy of libgomp) gets its max-active-levels, thread count and dynamic flag back after
  the run. block2 is loaded before the state is recorded, so its runtime is restored on the first run too.

Start state. block2 starts from a random MPS in the target sector, from its generator seeded with ``Schedule.seed``,
except that seed 0, which block2 reads as "seed from the clock" (runs with the default seed 0 then differed from run
to run), is replaced by the fixed ``SEED0`` (``block2_seed``).

Sweeps. block2 counts half sweeps; one schedule sweep is two half sweeps. The backend builds the DMRG object and its
environments once and runs the schedule on it one sweep at a time (setting that sweep's bond dimension, noise and
solver tolerance, then ``DMRG.solve(2, ...)``), so wall times are per sweep and the environments are not rebuilt
between sweeps (calling ``DMRGDriver.dmrg`` once per sweep rebuilds them every time).

Chi stages and the variance. The schedule runs stage by stage (``Schedule``: ``stage_E_tol`` ends a stage early,
``stage_mixer_sweeps`` puts the noise on at the start of each). With ``stage_variance`` (``run.ground_state`` sets it
for ``measure=("variance",)``) every stage ends with the kept state's norm, <H> and <H^2>, the last with H stacked on
itself (``DMRGDriver.expectation(ket, mpo, ket, stacked_mpo=mpo)``, no truncation), each on a copy of the MPS (block2
copies a two-site MPS before measuring), so the run goes on from the same state. The stacked operator's environments
need about the MPO bond dimension times more memory than the DMRG's: raise ``DMRG_SUITE_B2_MEM_GB`` for large chi.

Excited states. State k is the DMRG ground state of H + w sum_{j<k} |psi_j><psi_j|. That is the next level only if
the weight w exceeds E_k - E_0; otherwise the penalised H has a state of the levels below (at E_0 + w) at or under
E_k, and the run returns that state or a mix with it, whose <H> lies between E_0 and E_k (the Heisenberg dimer in a
field at the default w = 1 = its gap: 0.138 for the level 0.25). So each state k >= 1 is checked
(``weight_certified``): its penalised energy must lie at least ``WEIGHT_MARGIN`` w below E_0 + w. Then the lowest
level of the penalised H lies below every penalised state, so it is E_k and w exceeds E_k - E_0. With the default
weight a state that fails the check is rerun from a new random MPS with w doubled (at most ``WEIGHT_DOUBLINGS`` times;
the later states start from the raised w); with a weight given, or after the last doubling, the state is flagged
(``extra["weight_check"]``) and a RuntimeWarning says why.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import shutil
import tempfile
import time
import warnings
from dataclasses import dataclass
from importlib import metadata

import numpy as np

from .. import _removed
from ..model import ModelSpec, canonical_terms, heisenberg_pairs, merged_site_ops, sector_states
from . import (GroundState, Schedule, Unsupported, mixer_on, resolve_threads, stage_bounds, stage_converged,
               stage_record)

CAPS = {"ground_state": {"U1:Sz", "SU2"}, "S": {0.5}, "measure": {"variance"}}
LETTER = {"Sz": "Z", "Sp": "P", "Sm": "M"}
WEIGHT_MARGIN = 0.2     # excited state k is certified when its penalised energy lies >= 0.2 w below E_0 + w
WEIGHT_DOUBLINGS = 6    # the default weight is doubled at most this often per state (up to 64 x the first)


def weight_certified(penalised_energy, e0, w, margin=WEIGHT_MARGIN):
    """Whether a state found as the ground state of H + w sum_{j<k} |psi_j><psi_j| is certified to be the next level
    of H: its penalised energy lies at least ``margin`` w below E_0 + w, the lowest penalised level of the states
    already found. The lowest level of the penalised H is then below every penalised state, so it is E_k, and
    w > E_k - E_0. Otherwise w may not exceed E_k - E_0 (then the state found is one of the levels below, or a mix with
    them), or the penalised gap is small enough to leave a mix in a finite number of sweeps."""
    return penalised_energy - e0 <= (1.0 - margin) * w


def loaded_flexiblas():
    """Handles to every FlexiBLAS library loaded in this process ([] without FlexiBLAS, e.g. PyPI's block2 wheel,
    which bundles MKL)."""
    try:
        with open("/proc/self/maps") as f:
            paths = sorted({line.split()[-1] for line in f if "/libflexiblas.so" in line})
    except OSError:
        return []
    libs = []
    for path in paths:
        try:
            lib = ctypes.CDLL(path)
            lib.flexiblas_get_num_threads.restype = ctypes.c_int
            lib.flexiblas_set_num_threads.argtypes = [ctypes.c_int]
            lib.flexiblas_current_backend.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            lib.flexiblas_load_backend.argtypes = [ctypes.c_char_p]
            lib.flexiblas_switch.argtypes = [ctypes.c_int]
        except (OSError, AttributeError):
            continue
        libs.append(lib)
    return libs


def flexiblas_backend(lib) -> str:
    buf = ctypes.create_string_buffer(256)
    lib.flexiblas_current_backend(buf, len(buf))
    return buf.value.decode()


# FlexiBLAS backends that open their own OpenMP team inside a caller's parallel region (they stall under block2),
# and the ones to use instead, which run serially there
NESTING_BACKENDS = ("AOCL", "BLIS")
SERIAL_IN_PARALLEL = ("OPENBLAS", "IMKL")


def _switch(lib, name) -> bool:
    bid = lib.flexiblas_load_backend(name.encode())
    return bid >= 0 and lib.flexiblas_switch(bid) == 0


@contextlib.contextmanager
def blas_for_block2():
    """Inside the block, every loaded FlexiBLAS runs a backend that is serial inside block2's threads, at one thread;
    afterwards its backend and thread count are restored. Yields one record per FlexiBLAS library
    ({"outside", "threads_outside", "inside"}), [] when FlexiBLAS is not loaded."""
    libs = loaded_flexiblas()
    recs = []
    for lib in libs:
        rec = {"outside": flexiblas_backend(lib), "threads_outside": lib.flexiblas_get_num_threads()}
        if any(k in rec["outside"].upper() for k in NESTING_BACKENDS):
            for alt in SERIAL_IN_PARALLEL:
                if _switch(lib, alt):
                    break
            else:
                warnings.warn(f"FlexiBLAS backend {rec['outside']} opens OpenMP teams inside block2's threads and "
                              f"none of {SERIAL_IN_PARALLEL} could be loaded; block2 may stall on several threads")
        rec["threads_inside_before"] = lib.flexiblas_get_num_threads()
        lib.flexiblas_set_num_threads(1)
        rec["inside"] = flexiblas_backend(lib)
        recs.append(rec)
    try:
        yield recs
    finally:
        for lib, rec in zip(libs, recs):
            lib.flexiblas_set_num_threads(rec.pop("threads_inside_before"))
            if flexiblas_backend(lib) != rec["outside"]:
                _switch(lib, rec["outside"])


OPENMP_RUNTIMES = ("libgomp", "libiomp5", "libomp")       # GNU, Intel, LLVM; all export the omp_* API used here


def loaded_openmp():
    """(path, handle) for every OpenMP runtime loaded in this process."""
    try:
        with open("/proc/self/maps") as f:
            maps = {line.split()[-1] for line in f if "/" in line}
    except OSError:
        return []
    paths = sorted(p for p in maps if p.rsplit("/", 1)[-1].startswith(OPENMP_RUNTIMES) and ".so" in p)
    out = []
    for path in paths:
        try:
            lib = ctypes.CDLL(path)
            for fn in ("omp_get_max_active_levels", "omp_get_max_threads", "omp_get_dynamic"):
                getattr(lib, fn).restype = ctypes.c_int
            for fn in ("omp_set_max_active_levels", "omp_set_num_threads", "omp_set_dynamic"):
                getattr(lib, fn).argtypes = [ctypes.c_int]
        except (OSError, AttributeError):
            continue
        out.append((path, lib))
    return out


def openmp_state(lib):
    return {"max_active_levels": lib.omp_get_max_active_levels(), "max_threads": lib.omp_get_max_threads(),
            "dynamic": lib.omp_get_dynamic()}


@contextlib.contextmanager
def openmp_restored():
    """Every OpenMP runtime loaded on entry gets its max-active-levels, thread count and dynamic flag back on exit:
    block2 sets them process-wide (nested regions on) and leaves them so. Load block2 before entering, so that its
    runtime is among them. Yields one record per runtime ({"path", "outside", "left_by_block2"}), filled in on
    exit."""
    libs = loaded_openmp()
    recs = [{"path": p.rsplit("/", 1)[-1], "outside": openmp_state(lib)} for p, lib in libs]
    try:
        yield recs
    finally:
        for (_, lib), rec in zip(libs, recs):
            rec["left_by_block2"] = openmp_state(lib)
            o = rec["outside"]
            lib.omp_set_max_active_levels(o["max_active_levels"])
            lib.omp_set_num_threads(o["max_threads"])
            lib.omp_set_dynamic(o["dynamic"])


SEED0 = 24301    # block2's generator seed for Schedule.seed == 0 (block2 reads 0 as "seed from the clock")


def block2_seed(seed: int) -> int:
    """The seed block2's random generator gets for a schedule's ``seed``: the seed itself, except 0, which block2
    reads as "seed from the clock" (a different start state on every run) and which becomes the fixed ``SEED0``.
    Every seed, the default 0 included, then gives the same start state on every run."""
    s = int(seed)
    return s if s != 0 else SEED0


def stack_memory_gb() -> float:
    """block2's working stack in GB: ``DMRG_SUITE_B2_MEM_GB``, default 4. block2 aborts the process when a run
    outgrows it ("exceeding allowed memory"), so a value that is not a positive number is refused here."""
    raw = os.environ.get("DMRG_SUITE_B2_MEM_GB", "4")
    try:
        gb = float(raw)
    except ValueError:
        gb = float("nan")
    if not gb > 0:
        raise ValueError(f"DMRG_SUITE_B2_MEM_GB={raw!r}: give block2's working memory in GB, a positive number "
                         "(for example 80 % of the memory the run may use)")
    return gb


@dataclass
class Block2State:
    """A block2 MPS kept on disk after a run (``keep_state=True``): its scratch folder and tag. Pass it as ``psi0``
    to start another run of the same N, symmetry and sector from it; ``discard()`` removes the folder."""
    path: str
    tag: str
    N: int
    symmetry: str
    sector: int

    def discard(self):
        shutil.rmtree(self.path, ignore_errors=True)


class Block2Backend:
    name = "block2"
    caps = CAPS

    @property
    def version(self):
        try:
            return "block2 " + metadata.version("block2")
        except metadata.PackageNotFoundError:
            import block2
            return "block2 " + getattr(block2, "__version__", "?")

    def check(self, spec: ModelSpec, symmetry):
        if symmetry not in CAPS["ground_state"]:
            raise Unsupported(f"block2: symmetry {symmetry!r} not supported (block2 offers U1:Sz and SU2)")
        if spec.mixed_S or spec.S_list[0] != 0.5:
            raise Unsupported(f"block2: spin 1/2 on every site only (this spec has S = {sorted(set(spec.S_list))}; "
                              f"any S and mixed S run on tenpy)")
        if spec.infinite:
            raise Unsupported("block2: finite MPS only (infinite MPS run on tenpy)")
        if spec.N < 2:
            raise Unsupported(f"block2: 2 or more sites (block2's DMRG sweeps a two-site block; this spec has "
                              f"{spec.N}; a single site runs on tenpy)")
        # refused here, not only at run time, so that run.claims() lists only what block2 runs
        terms, _ = canonical_terms(spec)
        if any(abs(np.imag(c)) > 1e-15 for c, _ in terms):
            raise Unsupported("block2: complex couplings not supported (they run on tenpy)")
        if symmetry != "SU2" and any(len(merged_site_ops(ops)) != len(ops) for _, ops in terms):
            raise Unsupported("block2: several factors on one site (reduce them in the spec, or run on tenpy)")

    def ground_state(self, spec: ModelSpec, schedule: Schedule, symmetry="U1:Sz", sector=0, threads=None,
                     psi0=None, keep_state=False, stage_variance=False):
        """``psi0`` (a ``Block2State`` of the same N, symmetry and sector, from a run with ``keep_state``): start from
        a copy of that MPS instead of a random one (warm start; the schedule's first chi truncates it).
        ``keep_state``: keep the final MPS on disk and return it as ``gs.psi`` (a ``Block2State``; the caller
        removes it with ``discard()``). Without either, the run starts from a random MPS and keeps nothing.
        ``stage_variance``: at the end of every chi stage, <H> and <H^2> - <H>^2 of the kept state go into the stage
        rows (``extra["stages"]``; module docstring); ``measure(gs, ["variance"])`` returns the last."""
        return self._run(spec, schedule, symmetry, sector, threads, psi0=psi0, keep_state=keep_state,
                         stage_variance=stage_variance)[0]

    def excited(self, spec: ModelSpec, schedule: Schedule, symmetry="U1:Sz", sector=0, n_states=2, threads=None,
                weight=None):
        """The ``n_states`` lowest states of the sector, one after the other: state k is the DMRG ground state of
        H + w sum_{j<k} |psi_j><psi_j| (block2 ``proj_mpss``), each on the full schedule. Its energy is
        <psi_k|H|psi_k> / <psi_k|psi_k>, not the penalised eigenvalue. ``weight`` w (> 0) must exceed E_k - E_0;
        default max(1, |E_0| / 2), doubled for a state that fails ``weight_certified`` and rerun (at most
        ``WEIGHT_DOUBLINGS`` times; later states keep the raised w). Returns a list of GroundState;
        ``extra["overlaps"]`` holds |<psi_j|psi_k>| for j < k, ``extra["weight"]`` the w of the state kept, and
        ``extra["weight_check"]`` (states k >= 1) whether it is certified and each try's w, penalised energy and wall
        time. A state not certified (a weight given, or after the last doubling) also raises a RuntimeWarning; its
        ``wall_s`` counts every try. A sector with fewer than ``n_states`` states (U1:Sz: states of 2 S^z = sector;
        SU2: multiplets of 2 S = sector) returns all of them, and each state's ``extra["sector_states"]`` gives their
        number (the penalty would otherwise return an earlier state again, uncertified)."""
        if weight is not None and not weight > 0:
            raise ValueError(f"block2: weight must be > 0 (got {weight})")
        self.check_excited(spec, symmetry)
        n_sector = sector_states(spec.S_list, sector, multiplets=symmetry == "SU2")
        n = min(n_states, n_sector) if n_sector > 0 else n_states     # an empty sector: block2's own error
        out = self._run(spec, schedule, symmetry, sector, threads, n_states=n_states, weight=weight, n_run=n)
        if n < n_states:
            for g in out:
                g.extra["sector_states"] = n_sector
        return out

    def check_excited(self, spec: ModelSpec, symmetry):
        """The refusals of ``excited`` (the run's own first step; ``run.check_excited``): those of ``check``."""
        self.check(spec, symmetry)

    def _run(self, spec: ModelSpec, schedule: Schedule, symmetry, sector, threads, psi0=None, keep_state=False,
             n_states=1, weight=None, n_run=None, stage_variance=False):
        """``n_states`` > 1: excited states (``excited``), of which the first ``n_run`` (default all) are run."""
        from pyblock2.driver.core import DMRGDriver, MPOAlgorithmTypes, SymmetryTypes
        self.check(spec, symmetry)
        schedule.check_stages()
        if stage_variance and n_states > 1:
            raise Unsupported("block2: the variance is measured for ground states (one state)")
        su2 = symmetry == "SU2"
        terms, const = canonical_terms(spec)
        if any(abs(np.imag(c)) > 1e-15 for c, _ in terms):
            raise Unsupported("block2: complex couplings not supported")
        if keep_state and n_states > 1:
            raise ValueError("block2: keep_state is for a single state")
        if psi0 is not None:
            if not isinstance(psi0, Block2State):
                raise ValueError("block2: psi0 must be a Block2State (a run with keep_state=True)")
            if (psi0.N, psi0.symmetry, psi0.sector) != (spec.N, symmetry, sector):
                raise ValueError(f"block2: psi0 is (N, symmetry, sector) = {(psi0.N, psi0.symmetry, psi0.sector)}, "
                                 f"the run {(spec.N, symmetry, sector)}")
        threads = resolve_threads(threads)
        stack_gb = stack_memory_gb()
        import block2  # noqa: F401  (loads block2's OpenMP runtime and BLAS before the guards record their state)
        scratch = tempfile.mkdtemp(prefix="dmrg_suite_b2_", dir=os.environ.get("DMRG_SUITE_SCRATCH"))
        kept = False
        results = []
        try:
            if psi0 is not None:
                shutil.copytree(psi0.path, scratch, dirs_exist_ok=True)
            # block2 threads above BLAS, and leaves OpenMP nesting on; see the module docstring
            with openmp_restored() as omp, blas_for_block2() as blas:
                drv = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SU2 if su2 else SymmetryTypes.SGB,
                                 n_threads=threads, stack_mem=int(stack_gb * 1024 ** 3))
                # SU2 mode reads the target 2S from ``spin`` (heis_twosz must stay 0);
                # SGB mode reads 2S^z from heis_twosz
                drv.initialize_system(n_sites=spec.N, heis_twos=1, heis_twosz=0 if su2 else sector,
                                      spin=sector if su2 else 0)
                b = drv.expr_builder()
                if su2:
                    for (i, j), J in heisenberg_pairs(spec).items():
                        b.add_term("(T+T)0", [i, j], -np.sqrt(3) / 2 * J)
                    expr = b.finalize(adjust_order=False)
                else:
                    for c, ops in terms:
                        if len(merged_site_ops(ops)) != len(ops):
                            raise Unsupported("block2: several factors on one site (reduce them in the spec)")
                        b.add_term("".join(LETTER[o] for o, _ in ops), [s for _, s in ops], float(np.real(c)))
                    expr = b.finalize(adjust_order=True, fermionic_ops="")
                mpo = drv.get_mpo(expr, algo_type=MPOAlgorithmTypes.FastBipartite, iprint=0)
                # block2 seeds its generator from the clock when given 0 (see block2_seed)
                drv.bw.b.Random.rand_seed(block2_seed(schedule.seed))
                if schedule.init not in ("neel", "random"):
                    raise Unsupported("block2: init must be 'random' (or 'neel', mapped to random)")
                if psi0 is not None:
                    ket = drv.copy_mps(drv.load_mps(psi0.tag), "KET")
                else:
                    ket = drv.get_random_mps(tag="KET", bond_dim=min(schedule.chi[0], 16), nroots=1)
                impo = drv.get_identity_mpo() if n_states > 1 or stage_variance else None

                def kept_state(k):
                    """Norm, <H> (constant included) and <H^2> - <H>^2 of MPS ``k`` as it stands."""
                    t0 = time.time()
                    nrm = float(np.real(drv.expectation(k, impo, k)))
                    e = float(np.real(drv.expectation(k, mpo, k))) / nrm
                    e2 = float(np.real(drv.expectation(k, mpo, k, stacked_mpo=mpo))) / nrm
                    return {"E": e + float(np.real(const)), "variance": e2 - e * e, "norm": nrm,
                            "var_wall_s": time.time() - t0}
                kets, norms = [], []
                w_auto = None       # the default weight: set after state 0, doubled when a state fails the check
                for k in range(n_states if n_run is None else n_run):
                    tries, t_all = [], 0.0
                    while True:
                        if k > 0:
                            ket = drv.get_random_mps(tag=f"KET{k}" + (f"R{len(tries)}" if tries else ""),
                                                     bond_dim=min(schedule.chi[0], 16), nroots=1)
                        if weight is not None:
                            w = weight
                        elif k == 0:
                            w = 0.0
                        else:
                            w = w_auto = w_auto if w_auto is not None else max(1.0, abs(results[0].energy) / 2)
                        proj = {"proj_mpss": kets, "proj_weights": [float(w)] * len(kets)} if kets else {}
                        sweeps, t_try, stopped, stages = self._sweeps(
                            drv, mpo, ket, schedule, const, proj, kept_state if stage_variance else None)
                        t_all += t_try
                        if k == 0:
                            break
                        e_pen = sweeps[-1]["energy"]
                        ok = weight_certified(e_pen, results[0].energy, w)
                        tries.append({"weight": float(w), "penalised_energy": e_pen, "certified": ok,
                                      "wall_s": t_try})
                        if ok or weight is not None or len(tries) > WEIGHT_DOUBLINGS:
                            break
                        w_auto = 2.0 * w
                    extra = {"stopped_early": stopped, "schedule": schedule.to_dict(),
                             "chi_unit": "SU(2) multiplets" if su2 else "states", "threads": threads,
                             "flexiblas": blas, "openmp": omp}
                    if stages is not None:
                        extra["stages"] = stages
                    energy = sweeps[-1]["energy"]
                    if n_states > 1:
                        nrm = float(np.real(drv.expectation(ket, impo, ket)))
                        energy = float(np.real(drv.expectation(ket, mpo, ket))) / nrm + float(np.real(const))
                        extra.update(state=k, weight=float(w) if k else None, norm=nrm,
                                     penalised_energy=sweeps[-1]["energy"],
                                     overlaps=[abs(float(np.real(drv.expectation(kj, impo, ket))))
                                               / np.sqrt(nj * nrm) for kj, nj in zip(kets, norms)])
                        norms.append(nrm)
                    if tries:
                        chk = {"certified": ok, "rule": f"E_pen - E_0 <= {1 - WEIGHT_MARGIN:g} w",
                               "weight_given": weight is not None, "tries": tries}
                        if not ok:
                            e0 = results[0].energy
                            how = "weight given" if weight is not None else f"after {WEIGHT_DOUBLINGS} doublings"
                            chk["reason"] = (
                                f"block2 excited state {k} not certified: its penalised energy {e_pen:.12g} lies "
                                f"{e_pen - e0:.6g} above E_0 = {e0:.12g}, more than {1 - WEIGHT_MARGIN:g} x the "
                                f"weight {w:g} ({how}): the weight may not exceed E_{k} - E_0, and the level "
                                f"{energy:.12g} may mix in the states below. Pass a larger weight= (above the largest "
                                "gap asked for), or use tenpy (exact projection).")
                            warnings.warn(chk["reason"], RuntimeWarning, stacklevel=3)
                        extra["weight_check"] = chk
                    psi = None
                    if keep_state:
                        drv.copy_mps(ket, "WARM")
                        psi = Block2State(path=scratch, tag="WARM", N=spec.N, symmetry=symmetry, sector=sector)
                        kept = True
                    results.append(GroundState(energy=energy, sweeps=sweeps, backend=self.name,
                                               backend_version=self.version, symmetry=symmetry, sector=sector,
                                               wall_s=t_all, psi=psi, extra=extra))
                    kets.append(ket)
        finally:
            if not kept:
                shutil.rmtree(scratch, ignore_errors=True)
        return results

    @staticmethod
    def _sweeps(drv, mpo, ket, schedule, const, proj, kept_state=None):
        """Run the schedule on ``ket``, chi stage by chi stage; returns (sweep records, total sweep time, stopped by
        the wall budget, stage rows or None).

        Without projected states the DMRG object and its environments are built once (``n_sweeps=-1`` configures
        it exactly as ``drv.dmrg`` would, without sweeping) and each schedule sweep is two half sweeps on it with
        that sweep's bond dimension, noise and solver tolerance. Runs with projected states (``excited``) call
        ``drv.dmrg`` once per sweep, which rebuilds the environments of the projections each time.
        Stage rows (``stage_record``) are made when the schedule has a chi-stage option or ``kept_state`` (a
        function of the MPS returning its <H> and variance, added to each row) is given; the sweep records then
        carry ``entry`` and ``mixer``. Without either, the sweeps are those of every entry of ``schedule.chi`` in
        order, as before chi stages existed."""
        sweeps, t_all = [], 0.0
        stopped = False
        staged = schedule.staged() or kept_state is not None
        rows = [] if staged else None
        eng, forward = None, None
        if not proj:
            noise0 = schedule.mixer if schedule.mixer_sweeps > 0 or schedule.stage_mixer_sweeps > 0 else 0.0
            drv.dmrg(mpo, ket, n_sweeps=-1, bond_dims=[schedule.chi[0]] * 2, noises=[noise0] * 2,
                     thrds=[schedule.solver_tol] * 2, cutoff=schedule.cutoff ** 2, iprint=0, tol=0.0)
            eng = drv._dmrg
            eng.me.init_environments(False)
            forward = ket.center == 0      # two half sweeps bring the centre back: every sweep starts the same way
        for si, (a, b) in enumerate(stage_bounds(schedule.chi)):
            st, clean, stop = [], [], "max_sweeps"
            for k in range(a, b):
                chi = schedule.chi[k]
                if schedule.stop_after_s and sweeps:
                    pred = sweeps[-1]["wall_s"] * (chi / sweeps[-1]["chi"]) ** 3
                    if t_all + pred > schedule.stop_after_s:
                        stopped, stop = True, "budget"
                        break
                mix = mixer_on(schedule, k, a)
                rec, dt = Block2Backend._one_sweep(drv, mpo, ket, schedule, const, proj, eng, forward, k,
                                                 chi, mix)
                t_all += dt
                rec = {"sweep": len(sweeps) + 1, **rec}
                if staged:
                    rec.update(entry=k + 1, mixer=mix)
                sweeps.append(rec)
                st.append(rec)
                if not mix:
                    clean.append(rec["energy"])
                if stage_converged(clean, schedule.stage_E_tol):
                    stop = "E_tol"
                    break
            if staged and st:
                row = stage_record(si, schedule.chi[a], a + 1, b - a, st, stop)
                if kept_state is not None:
                    row.update(kept_state(ket))
                rows.append(row)
            if stopped:
                break
        return sweeps, t_all, stopped, rows

    @staticmethod
    def _one_sweep(drv, mpo, ket, schedule, const, proj, eng, forward, k, chi, mix):
        """Schedule sweep ``k`` (0-based) at bond dimension ``chi``, noise on if ``mix``: two half sweeps on the
        prepared engine ``eng`` (starting in direction ``forward``), or one ``drv.dmrg`` call with the projections
        ``proj`` when ``eng`` is None. Returns (record without its sweep number, wall time)."""
        noise = schedule.mixer if mix else 0.0
        t0 = time.time()
        if eng is not None:
            VU, VF = drv.bw.b.VectorUBond, drv.bw.VectorFP
            eng.bond_dims, eng.noises = VU([chi, chi]), VF([noise, noise])
            eng.davidson_conv_thrds = VF([schedule.solver_tol] * 2)
            n_before = len(eng.energies)
            E = eng.solve(2, forward, 0.0)
            if len(eng.energies) not in (2, n_before + 2):
                raise RuntimeError(f"block2 ran {len(eng.energies) - n_before} half sweeps for sweep {k + 1}, "
                                   "expected 2")
            dws = list(eng.discarded_weights)[-2:]
            ket.info.bond_dim = max(ket.info.bond_dim, int(chi))
        else:
            E = drv.dmrg(mpo, ket, n_sweeps=2, bond_dims=[chi, chi], noises=[noise, noise],
                         thrds=[schedule.solver_tol] * 2, cutoff=schedule.cutoff ** 2, iprint=0, tol=0.0, **proj)
            bd, dws, es = drv.get_dmrg_results()
        dt = time.time() - t0
        return {"energy": float(np.real(E)) + float(np.real(const)), "max_discarded_weight": float(np.max(dws)),
                "chi": int(chi), "wall_s": dt}, dt

    def measure(self, gs, observables):
        """Only "variance": that of the final state, measured at the end of the run's last chi stage (the run needs
        ``stage_variance``; ``run.ground_state`` sets it when ``measure`` names "variance")."""
        observables = list(observables)
        bad = [o for o in observables if o != "variance"]
        if bad:
            raise Unsupported(f"block2: observables {bad} (block2 measures only the variance; use tenpy)")
        if not observables:
            return {}
        rows = gs.extra.get("stages") or []
        if not rows or "variance" not in rows[-1]:
            raise ValueError("block2 measures the variance during the run: pass measure=('variance',) to "
                             "run.ground_state (or stage_variance=True to the backend)")
        return {"variance": float(rows[-1]["variance"])}


# Names removed in 2.0.0, refused with what to use instead (dmrg_suite/_removed.py).
_REMOVED = {"loaded_libgomp": "loaded_openmp, the same function under its current name"}


def __getattr__(name):
    _removed.refuse_name(__name__, name, _REMOVED)
