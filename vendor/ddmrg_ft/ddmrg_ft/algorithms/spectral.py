r"""High-level driver: finite-temperature spectral functions end to end.

    physical model
        -> purification (fused physical + ancilla sites, symmetry-resolved)
        -> imaginary-time evolution to :math:`|\Psi_T\rangle`
        -> source :math:`|A\rangle = A_k |\Psi_T\rangle`
        -> one DDMRG correction-vector solve per frequency  (embarrassingly parallel)
        -> :math:`S(k,\omega,T)` with sum-rule and detailed-balance diagnostics.

Every frequency is an independent variational problem, which is the main
practical advantage of the frequency-domain route over real-time evolution:
no error accumulates along a time axis, the resolution is set by :math:`\eta`
alone, and the whole :math:`\omega` grid parallelises perfectly across cores.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from ..mps.mpo import MPO, mpo_multiply
from ..mps.mps import MPS
from .ddmrg import DDMRGSolver
from .tebd import bond_hamiltonians, tebd_imaginary_time, tdvp_imaginary_time

__all__ = ["ThermalState", "SpectralResult", "ThermalDDMRG",
           "finite_temperature_spectral_function"]


@dataclass
class ThermalState:
    r"""A purified thermal state :math:`|\Psi_T\rangle = e^{-\beta H_P/2}|\Psi_\infty\rangle`."""
    beta: float
    psi: MPS
    log_norm: float
    L: int
    d: int
    energy: float = np.nan
    chi: int = 0
    trunc_err: float = 0.0

    @property
    def logZ(self) -> float:
        r""":math:`\log Z = 2\log\||\Psi_T\rangle\| + L\log d`."""
        return 2.0 * self.log_norm + self.L * np.log(self.d)

    @property
    def free_energy(self) -> float:
        return -self.logZ / self.beta if self.beta > 0 else np.nan

    def __repr__(self):
        return (f"ThermalState(beta={self.beta:.4g}, chi={self.chi}, "
                f"E={self.energy:.6g}, logZ={self.logZ:.6g})")


@dataclass
class SpectralResult:
    r""":math:`I_A(\omega)` on a frequency grid, plus diagnostics."""
    omegas: np.ndarray
    I: np.ndarray
    I_direct: np.ndarray
    ReG: np.ndarray
    eta: float
    beta: float
    chi: np.ndarray
    sweeps: np.ndarray
    converged: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def stationarity_residual(self) -> np.ndarray:
        r"""``|I_var - I_direct|`` -- a *convergence* diagnostic, not an error bar.

        At any stationary point of :math:`W` the scaling direction
        :math:`\delta\psi\propto\psi` gives
        :math:`\langle Y|M|Y\rangle = -\eta\langle A|Y\rangle`, hence
        :math:`W = \eta\langle A|Y\rangle` and the two estimates coincide
        *identically*.  A non-zero value therefore means the sweeps have not
        converged; it says nothing about the truncation error, which has to be
        assessed by varying :math:`\chi` (see
        :meth:`ThermalDDMRG.chi_convergence`).
        """
        return np.abs(self.I - self.I_direct)

    # kept as an alias so older scripts keep working, with the honest meaning
    error_estimate = stationarity_residual

    def integrate(self, weight=None) -> float:
        y = self.I if weight is None else self.I * weight(self.omegas)
        return float(np.trapezoid(y, self.omegas))

    def sum_rule(self) -> dict:
        r"""Compare :math:`\int I\,d\omega` and :math:`\int\omega I\,d\omega`
        with the exact moments :math:`\langle A^\dagger A\rangle_T` and
        :math:`\langle A^\dagger[H,A]\rangle_T` measured on the MPS.

        The exact moments are integrals over *all* frequencies, so the
        comparison is only meaningful if the grid spans the whole support --
        including :math:`\omega<0`, which carries weight
        :math:`e^{-\beta\omega}` relative to :math:`+\omega`.  ``coverage``
        reports the fraction recovered; a value well below 1 means the grid is
        too narrow, not that the calculation is wrong.  Lorentzian tails decay
        only as :math:`\omega^{-2}`, so a few percent shortfall is normal.
        """
        m0 = self.integrate()
        m1 = self.integrate(lambda w: w)
        out = {"m0_numeric": m0, "m1_numeric": m1}
        out["m0_exact"] = self.meta.get("m0_exact", np.nan)
        out["m1_exact"] = self.meta.get("m1_exact", np.nan)
        if np.isfinite(out["m0_exact"]) and out["m0_exact"] != 0:
            out["coverage"] = m0 / out["m0_exact"]
            out["m0_rel_err"] = abs(m0 - out["m0_exact"]) / abs(out["m0_exact"])
        return out

    def quantum_fisher_information(self, *, deconvolve: bool = False):
        r"""QFI density :math:`f_Q` obtained by integrating this spectrum.

        Uses :func:`ddmrg_ft.observables.qfi_from_spectrum`; see there for the
        convention (this is the asymmetric :math:`S(\omega)`, so the weight
        carries a single ``tanh``).  ``f_Q > m`` witnesses at least
        :math:`(m+1)`-partite entanglement, provided ``A`` was normalised as
        :math:`\sum_j a_j/\sqrt N`.

        The result is only as good as the window and the broadening: check
        ``tail_fraction`` on the returned object, and vary :math:`\eta`.
        """
        from ..observables import qfi_from_spectrum
        return qfi_from_spectrum(self.omegas, self.I, self.beta,
                                 eta=self.eta, deconvolve=deconvolve)

    def detailed_balance_residual(self) -> np.ndarray:
        r"""Residual of :math:`I(-\omega) = e^{-\beta\omega} I(\omega)`.

        Exact for the *unbroadened* spectrum; with finite :math:`\eta` there is
        an :math:`O(\eta)` contamination, so this is a diagnostic rather than a
        strict identity.  Requires a symmetric frequency grid.
        """
        w = self.omegas
        if not np.allclose(w, -w[::-1]):
            return np.array([np.nan])
        Ip, Im = self.I, self.I[::-1]
        pred = np.exp(-self.beta * w) * Ip
        scale = np.maximum(np.abs(Im), 1e-12)
        return (Im - pred) / scale

    def __repr__(self):
        return (f"SpectralResult(beta={self.beta:.4g}, eta={self.eta:.4g}, "
                f"n_omega={len(self.omegas)}, chi_max={int(np.max(self.chi))}, "
                f"unconverged={int(np.sum(~self.converged))}/{len(self.omegas)})")


# ----------------------------------------------------------------------
def _chunk_worker(payload):
    """Solve a contiguous block of frequencies in one process (warm-started)."""
    from ..parallel import set_blas_threads
    set_blas_threads(1)                       # each worker stays single-threaded
    Lm, L2, src, omegas, eta, cfg, n_sweeps, tol, continuation = payload
    out, prev = [], None
    for w in omegas:
        solver = DDMRGSolver(Lm, src, w, eta, L2_mpo=L2, **cfg)
        r = solver.run(psi0=prev if continuation else None, n_sweeps=n_sweeps, tol=tol)
        if continuation:
            prev = r["Y"]
        out.append({k: r[k] for k in
                    ("omega", "I", "I_direct", "ReG", "chi", "sweeps", "converged")})
    return out


class ThermalDDMRG:
    """Finite-temperature DDMRG workflow for one model.

    Parameters
    ----------
    model : SpinChain
    mode : {'diff', 'both'}
        Purification charge convention: ``'diff'`` is grand canonical with one
        :math:`U(1)`; ``'both'`` is canonical at fixed magnetisation with
        :math:`U(1)\\times U(1)` (pass ``sector=``).
    sector : list of int, optional
        Target charge for ``mode='both'`` (e.g. ``[0, 0]`` for :math:`M = 0`).
    """

    def __init__(self, model, mode: str = "diff", sector=None, verbose: bool = False):
        self.model = model
        self.pm = model.purify(mode)
        self.sector = sector
        self.verbose = verbose
        self._L2 = None
        self._thermal: dict[float, ThermalState] = {}

    # ------------------------------------------------------------------
    @property
    def L2(self) -> MPO:
        """Compressed :math:`\\mathcal L^2`, built once and shared by all frequencies."""
        if self._L2 is None:
            self._L2 = mpo_multiply(self.pm.L_mpo, self.pm.L_mpo, name="L^2").compress()
            if self.verbose:
                print(f"[ddmrg-ft] D(L) = {self.pm.L_mpo.max_bond}, "
                      f"D(L^2) = {self._L2.max_bond} after compression")
        return self._L2

    # ------------------------------------------------------------------
    def thermalize(self, betas, dbeta: float = 0.02, chi_max: int = 256,
                   cutoff: float = 1e-12, method: str = "auto", order: int = 4):
        r"""Imaginary-time evolve :math:`|\Psi_\infty\rangle` and record
        :math:`|\Psi_T\rangle` at each requested :math:`\beta`.

        ``method='auto'`` picks TEBD when every term is nearest-neighbour in the
        MPS ordering and TDVP otherwise.  A 2D lattice mapped onto a chain is
        long-ranged, so no Trotter splitting exists for it and TDVP is the only
        option; choosing wrongly is a silent modelling error, hence the default.
        """
        betas = sorted(float(b) for b in np.atleast_1d(betas))
        if method == "auto":
            nn = self.model.is_nearest_neighbour
            method = "tebd" if nn else "tdvp"
            if self.verbose:
                why = ("all terms are nearest-neighbour" if nn else
                       f"terms reach {self.model.max_term_range} sites along the "
                       "MPS ordering, so no Trotter splitting exists")
                print(f"[ddmrg-ft] imaginary time: {method.upper()} ({why})")
        elif method == "tebd" and not self.model.is_nearest_neighbour:
            raise ValueError(
                "TEBD needs nearest-neighbour terms but this model reaches "
                f"{self.model.max_term_range} sites along the MPS ordering; "
                "use method='tdvp' (or 'auto')")
        psi = self.pm.infinite_temperature_state(self.sector)
        L, d = self.pm.L, self.pm.sites[0].phys.dim
        log_norm = 0.0
        if method == "tebd":
            pterms = [(c, [(i, "P:" + op) for i, op in ops]) for c, ops in self.model.terms]
            h_bonds = bond_hamiltonians(self.pm.sites, pterms, L)
        tau_done = 0.0
        for b in betas:
            tau = b / 2.0 - tau_done
            if tau > 1e-14:
                if method == "tebd":
                    psi, info = tebd_imaginary_time(psi, h_bonds, tau, dtau=dbeta / 2,
                                                    chi_max=chi_max, cutoff=cutoff,
                                                    order=order)
                elif method == "tdvp":
                    # the Taylor warm-up exists to open bond directions that
                    # two-site TDVP cannot reach for a long-ranged H; a
                    # nearest-neighbour model does not need it and is slightly
                    # more accurate without
                    psi, info = tdvp_imaginary_time(
                        psi, self.pm.H_P, tau, dtau=dbeta / 2, chi_max=chi_max,
                        cutoff=cutoff,
                        warmup_steps=0 if self.model.is_nearest_neighbour else 4)
                else:
                    raise ValueError(f"unknown method {method!r}")
                log_norm += info["log_norm"]
                tau_done = b / 2.0
            snap = psi.copy()
            snap.canonical_form(chi_max=chi_max, cutoff=cutoff, normalize=True)
            snap.norm = 1.0
            st = ThermalState(beta=b, psi=snap, log_norm=log_norm, L=L, d=d,
                              energy=float(self.pm.H_P.expectation_value(snap).real),
                              chi=snap.max_chi)
            self._thermal[b] = st
            if self.verbose:
                print(f"[ddmrg-ft] beta = {b:8.4f}: chi = {st.chi:4d}, "
                      f"E/L = {st.energy / L:+.8f}, logZ = {st.logZ:.8f}")
        return self._thermal

    def thermal_state(self, beta: float) -> ThermalState:
        if beta not in self._thermal:
            self.thermalize([beta])
        return self._thermal[beta]

    # ------------------------------------------------------------------
    def chi_convergence(self, beta: float, omegas, eta: float, chis, **kw) -> dict:
        r"""Run the same spectrum at several bond dimensions.

        Truncation error is *not* observable from a single run (see
        :attr:`SpectralResult.stationarity_residual`), so the honest estimate is
        the difference between the two largest :math:`\chi`.

        Returns ``{'results': {chi: SpectralResult}, 'max_diff': float,
        'diff': ndarray}`` where the differences compare the two largest
        bond dimensions.
        """
        chis = sorted(int(c) for c in chis)
        kw.pop("chi_max", None)
        out = {c: self.spectrum(beta, omegas, eta, chi_max=c, **kw) for c in chis}
        diff = np.abs(out[chis[-1]].I - out[chis[-2]].I) if len(chis) > 1 else \
            np.zeros(len(np.atleast_1d(omegas)))
        return {"results": out, "diff": diff, "max_diff": float(np.max(diff)),
                "chis": chis}

    def source(self, beta: float, opname: str = "Sz", momentum: float = None,
               coeffs=None, chi_max: int = 256, cutoff: float = 1e-12,
               compress: str = "variational") -> MPS:
        r"""Build :math:`|A\rangle = A|\Psi_T\rangle` as an MPS (norm carries the weight)."""
        st = self.thermal_state(beta)
        if coeffs is not None:
            A = self.pm.local_operator_mpo(coeffs, opname)
        elif momentum is not None:
            A = self.pm.momentum_operator_mpo(opname, momentum)
        else:
            raise ValueError("give either `momentum` or `coeffs`")
        src = A.apply(st.psi, chi_max=chi_max, cutoff=cutoff, compress=compress)
        return src

    # ------------------------------------------------------------------
    def choose_solver(self, max_L2_bond: int = 1200) -> str:
        r"""Pick a local solver from the Liouvillian's MPO width.

        The variational route needs :math:`\mathcal L^2`, whose bond dimension
        is :math:`D_{\mathcal L}^2`.  That is 100 for a nearest-neighbour chain
        and perfectly cheap, but a 2D lattice mapped onto a chain reaches
        :math:`D_{\mathcal L} \sim 50\!-\!90`, so :math:`\mathcal L^2` alone
        would cost thousands -- more than the correction vector itself.  The
        correction-vector solver never forms :math:`\mathcal L^2`, so it stays
        usable there.
        """
        D = self.pm.L_mpo.max_bond
        return "ddmrg" if D * D <= max_L2_bond else "krylov"

    def spectrum(self, beta: float, omegas, eta: float, opname: str = "Sz",
                 momentum: float = None, coeffs=None, chi_max: int = 128,
                 cutoff: float = 1e-10, solver: str = "auto", n_sweeps: int = 6,
                 tol: float = 1e-6, mixer_alpha: float = 0.0, n_jobs: int = 1,
                 continuation: bool = True, chi_source: int = 256,
                 verbose: bool = None) -> SpectralResult:
        r"""Compute :math:`I_A(\omega)` on the given grid.

        Parameters
        ----------
        solver : {'auto', 'ddmrg', 'krylov'}
            ``'auto'`` picks from the Liouvillian MPO width (see
            :meth:`choose_solver`): 2D models cannot afford
            :math:`\mathcal L^2` and fall back to the correction vector.
            ``'ddmrg'`` minimises Jeckelmann's functional, so it returns a
            rigorous *lower bound* on :math:`I_A(\omega)` that increases
            monotonically with :math:`\chi`.  ``'krylov'`` solves for the
            complex correction vector instead: not variational, but empirically
            closer to the exact answer at small :math:`\chi` (on an
            :math:`L=8` Heisenberg chain at :math:`\chi=60` the errors against
            ED were :math:`4\times10^{-4}` and :math:`7\times10^{-6}`
            respectively).  Running both brackets the answer.
        n_jobs : int
            Frequencies are split into ``n_jobs`` contiguous blocks solved in
            parallel processes; within a block each solve warm-starts from the
            previous frequency.
        continuation : bool
            Warm-start each frequency from its neighbour's correction vector.
        """
        verbose = self.verbose if verbose is None else verbose
        if solver == "auto":
            solver = self.choose_solver()
            if verbose:
                D = self.pm.L_mpo.max_bond
                print(f"[ddmrg-ft] solver='{solver}' (D(L) = {D}, so L^2 would "
                      f"need D = {D * D})")
        omegas = np.asarray(omegas, dtype=float)
        src = self.source(beta, opname, momentum, coeffs, chi_max=chi_source, cutoff=cutoff)
        st = self.thermal_state(beta)

        cfg = dict(chi_max=chi_max, cutoff=cutoff, solver=solver, mixer_alpha=mixer_alpha)
        Lm, L2 = self.pm.L_mpo, self.L2

        if verbose:
            print(f"[ddmrg-ft] beta={beta}, eta={eta}, {len(omegas)} frequencies, "
                  f"chi_cv={chi_max}, solver={solver}, n_jobs={n_jobs}")

        n_jobs = max(1, min(int(n_jobs), len(omegas), os.cpu_count() or 1))
        if n_jobs == 1:
            rows = _chunk_worker((Lm, L2, src, omegas, eta, cfg, n_sweeps, tol, continuation))
        else:
            chunks = np.array_split(omegas, n_jobs)
            payloads = [(Lm, L2, src, c, eta, cfg, n_sweeps, tol, continuation)
                        for c in chunks if len(c)]
            # dmrg_suite fix 2: fresh (spawned) workers with one BLAS thread each; fork deadlocked (see pool_context)
            with pool_context(len(payloads)) as pool:
                rows = [r for part in pool.map(_chunk_worker, payloads) for r in part]

        rows.sort(key=lambda r: r["omega"])
        res = SpectralResult(
            omegas=np.array([r["omega"] for r in rows]),
            I=np.array([r["I"] for r in rows]),
            I_direct=np.array([r["I_direct"] for r in rows]),
            ReG=np.array([r["ReG"] for r in rows]),
            eta=eta, beta=beta,
            chi=np.array([r["chi"] for r in rows]),
            sweeps=np.array([r["sweeps"] for r in rows]),
            converged=np.array([r["converged"] for r in rows]),
            meta={"solver": solver, "opname": opname, "momentum": momentum,
                  "L": self.pm.L, "chi_thermal": st.chi, "chi_cv": chi_max,
                  "logZ": st.logZ, "energy": st.energy})
        res.meta["m0_exact"] = float(src.overlap(src).real)
        res.meta["m1_exact"] = float(_first_moment(src, self.pm.L_mpo))
        if verbose:
            sr = res.sum_rule()
            print(f"[ddmrg-ft] sum rule: int I dw = {sr['m0_numeric']:.6f} vs "
                  f"<A+A>_T = {sr['m0_exact']:.6f} "
                  f"(rel. {sr.get('m0_rel_err', np.nan):.2e}); "
                  f"max stationarity residual = "
                  f"{np.max(res.stationarity_residual):.2e}; "
                  f"{int(np.sum(~res.converged))}/{len(res.omegas)} unconverged")
        return res


POOL_START_METHOD = "spawn"   # dmrg_suite fix 2 (was "fork" where available)
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "FLEXIBLAS_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


class pool_context:
    r"""dmrg_suite fix 2: the process pool for ``spectrum(n_jobs > 1)``.

    The source forked the workers. A process whose BLAS has already run an
    OpenMP thread team (FlexiBLAS/AOCL on the Alliance clusters, with
    OMP_NUM_THREADS > 1) hangs in the forked child at its first BLAS call:
    there the source's own ``test_parallel_matches_serial``, its README ledger
    and a 10-site correction vector all hung until their time limits. Workers
    are therefore spawned (fresh interpreters), and they start with every BLAS
    thread variable at 1: the package's policy (parallel.py) is one BLAS
    thread per worker and parallelism over frequencies. Numbers are unchanged:
    each worker runs the same code on the same pickled payload.

    A spawned child normally re-imports the caller's main module, which re-runs
    a script that has no ``if __name__ == "__main__":`` guard (the fork pool
    never did). The workers only unpickle ddmrg_ft objects and run
    ``_chunk_worker``, so the main module is hidden from them while the pool
    starts, as for an interactive session."""

    def __init__(self, n: int):
        self.n = int(n)
        self._pool = None
        self._saved = {}

    def __enter__(self):
        import multiprocessing as mp
        import sys
        self._saved = {v: os.environ.get(v) for v in _THREAD_VARS}
        os.environ.update({v: "1" for v in _THREAD_VARS})    # read by the children at start
        main = sys.modules.get("__main__")
        hidden = {a: vars(main)[a] for a in ("__file__", "__spec__") if main is not None and a in vars(main)}
        try:
            if "__file__" in hidden:
                del main.__file__
            if "__spec__" in hidden:
                main.__spec__ = None
            self._pool = mp.get_context(POOL_START_METHOD).Pool(self.n)
        except BaseException:
            self._restore()
            raise
        finally:
            for a, v in hidden.items():
                setattr(main, a, v)
        return self._pool

    def _restore(self):
        for v, old in self._saved.items():
            if old is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = old

    def __exit__(self, *exc):
        try:
            self._pool.__exit__(*exc)
        finally:
            self._restore()
        return False


def _first_moment(src: MPS, L_mpo: MPO) -> float:
    r""":math:`\langle A|\mathcal L|A\rangle = \langle A^\dagger[H,A]\rangle_T`."""
    from .ddmrg import streaming_mpo_expectation
    return float(streaming_mpo_expectation(src, L_mpo).real)


# ----------------------------------------------------------------------
def finite_temperature_spectral_function(model, beta: float, omegas, eta: float,
                                         opname: str = "Sz", momentum: float = None,
                                         coeffs=None, mode: str = "diff", sector=None,
                                         chi_thermal: int = 256, chi_cv: int = 128,
                                         dbeta: float = 0.02, cutoff: float = 1e-12,
                                         solver: str = "auto", n_sweeps: int = 6,
                                         n_jobs: int = 1, verbose: bool = False,
                                         evolution: str = "auto",
                                         trotter_order: int = 4) -> SpectralResult:
    """One-call interface: model in, :math:`I_A(\\omega)` out."""
    run = ThermalDDMRG(model, mode=mode, sector=sector, verbose=verbose)
    run.thermalize([beta], dbeta=dbeta, chi_max=chi_thermal, cutoff=cutoff,
                   method=evolution, order=trotter_order)
    return run.spectrum(beta, omegas, eta, opname=opname, momentum=momentum,
                        coeffs=coeffs, chi_max=chi_cv, cutoff=max(cutoff, 1e-11),
                        solver=solver, n_sweeps=n_sweeps, n_jobs=n_jobs,
                        chi_source=chi_thermal, verbose=verbose)
