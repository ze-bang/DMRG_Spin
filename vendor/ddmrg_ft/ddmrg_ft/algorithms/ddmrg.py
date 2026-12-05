r"""Finite-temperature dynamical DMRG in Liouville space.

The object we solve for at each frequency is the *correction vector*

.. math::
    |c(\omega+i\eta)\rangle = \frac{1}{\omega + i\eta - \mathcal L}\,
    A\,|\Psi_T\rangle ,
    \qquad
    \mathcal L = H_P - H_Q ,

whose imaginary part gives the finite-temperature spectral function

.. math::
    I_A(\omega) = -\frac1\pi \mathrm{Im}\,
    \langle \Psi_T |A^\dagger \frac{1}{\omega+i\eta-\mathcal L} A|\Psi_T\rangle .

Splitting :math:`|c\rangle = |X\rangle + i|Y\rangle` gives the real equations

.. math::
    \big[(\omega-\mathcal L)^2 + \eta^2\big]|Y\rangle = -\eta |A\rangle,
    \qquad
    |X\rangle = -\frac{\omega - \mathcal L}{\eta}|Y\rangle ,

and Jeckelmann's variational functional

.. math::
    W(\psi) = \langle\psi|(\omega-\mathcal L)^2+\eta^2|\psi\rangle
              + 2\eta\,\mathrm{Re}\langle A|\psi\rangle ,
    \qquad W_{\min} = -\pi\eta\, I_A(\omega) .

Because :math:`W` is *stationary* at the solution, an MPS with error
:math:`\varepsilon` gives :math:`I_A` to :math:`O(\varepsilon^2)`, whereas
reading it off as :math:`-\langle A|Y\rangle/\pi` is only :math:`O(\varepsilon)`.
Both estimates are returned, and their difference is a free error bar.

Two local solvers are available at each two-site block:

``'krylov'``
    Tridiagonalise :math:`\mathcal L_{\rm eff}` and solve the small complex
    system -- condition number :math:`W/\eta` rather than :math:`(W/\eta)^2`
    (Nocera & Alvarez, PRE 94, 053308).
``'cg'``
    Conjugate gradient on the squared operator: literal DDMRG, needs the
    :math:`\mathcal L^2` MPO but minimises exactly the functional above.

References
----------
Jeckelmann, PRB 66, 045114 (2002);
Tiegel, Manmana, Pruschke, Honecker, PRB 90, 060406(R) (2014);
Nocera & Alvarez, PRE 94, 053308 (2016);
Jiang, Li, Ren, Shuai, J. Phys. Chem. Lett. 11, 3761 (2020).
"""

from __future__ import annotations

import numpy as np

from ..linalg.charges import LegCharge, make_pipe
from ..linalg.symtensor import QTYPE, SymTensor, inner, tensordot
from ..mps.mpo import (MPO, MPOEnvironment, OverlapEnvironment, TwoSiteEffH,
                       identity_mpo, mpo_add, mpo_multiply, split_two_site)
from ..mps.mps import MPS
from .dmrg import two_site_theta
from .krylov import (conjugate_gradient, lanczos_correction_vector_flat)

__all__ = ["DDMRGSolver", "streaming_mpo_expectation", "correction_vector"]


# ----------------------------------------------------------------------
def streaming_mpo_expectation(psi: MPS, W: MPO, phi: MPS = None) -> complex:
    """``<psi|W|phi>`` contracted left to right, keeping only one environment.

    Used for the :math:`\\mathcal L^2` contraction, where caching every
    environment would cost :math:`L\\chi^2 D^2` memory for no benefit.
    """
    phi = psi if phi is None else phi
    env = MPOEnvironment(psi, W, phi)
    LP = env.get_LP(0)
    for i in range(W.L):
        LP = env.attach_L(LP, i)
    RP = env.get_RP(W.L)
    val = tensordot(LP, RP, (["vR*", "wR", "vR"], ["vL*", "wL", "vL"]))
    return complex(val) * np.conj(psi.norm) * phi.norm


# ----------------------------------------------------------------------
class _Mixer:
    """DDMRG density-matrix targeting.

    Jeckelmann's prescription is to truncate with a density matrix built from
    *several* target states, not just the correction vector.  Here the source
    :math:`A|\\Psi_T\\rangle` is mixed in with weight ``alpha``, so that the
    retained basis keeps the states that carry spectral weight even where
    :math:`|Y\\rangle` itself is small.
    """

    def __init__(self, alpha: float = 1e-2, decay: float = 0.5, alpha_min: float = 1e-8):
        self.alpha = alpha
        self.decay = decay
        self.alpha_min = alpha_min

    def step(self):
        self.alpha = max(self.alpha * self.decay, 0.0)
        if self.alpha < self.alpha_min:
            self.alpha = 0.0

    @property
    def active(self) -> bool:
        return self.alpha > 0.0


def _split_with_targets(psi: MPS, i: int, theta: SymTensor, extra, direction: str,
                        chi_max: int, cutoff: float, alpha: float) -> float:
    """Split ``theta`` using a density matrix mixed with the ``extra`` targets."""
    if alpha <= 0 or not extra:
        return split_two_site(psi, i, theta, direction, chi_max, cutoff)

    pipes = [make_pipe([theta.get_leg("vL"), theta.get_leg("p0")], qconj=+1),
             make_pipe([theta.get_leg("p1"), theta.get_leg("vR")], qconj=+1)]
    m = theta.combine_legs([["vL", "p0"], ["p1", "vR"]], pipes=pipes)
    rho = tensordot(m, m.conj(), ([1], [1]))
    nrm = max(m.norm() ** 2, 1e-300)
    for t in extra:
        mt = t.combine_legs([["vL", "p0"], ["p1", "vR"]], pipes=pipes)
        n2 = mt.norm() ** 2
        if n2 > 1e-300:
            rho = rho + (alpha * nrm / n2) * tensordot(mt, mt.conj(), ([1], [1]))
    rho.iset_leg_labels(["pL", "pL*"])

    U, lam = _eig_truncate(rho, pipes[0], chi_max, cutoff)
    B = tensordot(U.conj(), m, ([0], [0]))                     # new*, pR
    A = U.split_legs([0]).iset_leg_labels(["vL", "p", "vR"])
    B = B.split_legs([1]).iset_leg_labels(["vL", "p", "vR"])
    s = np.sqrt(np.maximum(lam, 0.0))
    psi._S[i + 1] = s / max(np.linalg.norm(s), 1e-300)
    psi.set_T(i, A)
    psi.set_T(i + 1, B)
    # U is isometric, so the weight sits on site i+1 regardless of sweep direction
    psi.center = i + 1
    if direction == "left":
        psi.move_center_to(i, chi_max=chi_max, cutoff=cutoff)
    return 0.0


def _eig_truncate(rho: SymTensor, leg0, chi_max: int, cutoff: float):
    """Diagonalise a (charge-block-diagonal) density matrix and keep the top states."""
    vals, vecs, rows = [], [], []
    for blk, qi in zip(rho._blocks, rho._qdata):
        if int(qi[0]) != int(qi[1]):
            continue
        w, v = np.linalg.eigh(0.5 * (blk + blk.conj().T))
        order = np.argsort(w)[::-1]
        vals.append(w[order])
        vecs.append(np.ascontiguousarray(v[:, order]))
        rows.append(int(qi[0]))
    flat = np.concatenate(vals)
    total = float(np.sum(np.abs(flat)))
    order = np.argsort(flat)[::-1]
    keep_mask = np.ones(len(flat), bool)
    if cutoff > 0:
        tail = np.cumsum(np.abs(flat[order])[::-1])[::-1]
        keep_mask &= tail > cutoff * max(total, 1e-300)
    n_keep = max(1, min(int(np.sum(keep_mask)), chi_max if chi_max else len(flat)))
    sel = order[:n_keep]

    chinfo = rho.chinfo
    charges, degs, blocks, qdata, lam = [], [], [], [], []
    off, k_new = 0, 0
    for r, w, v in zip(rows, vals, vecs):
        loc = sel[(sel >= off) & (sel < off + len(w))] - off
        off += len(w)
        if len(loc) == 0:
            continue
        keep = int(np.max(loc) + 1)
        blocks.append(np.ascontiguousarray(v[:, :keep]))
        lam.append(w[:keep])
        charges.append(chinfo.make_valid(-leg0.qconj * leg0.charges[r]))
        degs.append(keep)
        qdata.append((r, k_new))
        k_new += 1
    leg_new = LegCharge.from_degeneracies(
        chinfo, np.array(charges, dtype=QTYPE).reshape(len(charges), chinfo.qnumber),
        degs, qconj=+1)
    U = SymTensor([leg0, leg_new], rho.dtype, None, ["pL", "vR"])
    U._set_blocks(blocks, qdata)
    return U, np.concatenate(lam) if lam else np.zeros(0)


# ----------------------------------------------------------------------
class DDMRGSolver:
    r"""Variational correction vector at a single frequency.

    Parameters
    ----------
    L_mpo : MPO
        The Liouvillian (or, at ``T = 0``, ``H - E_0``).
    source : MPS
        :math:`|A\\rangle = A|\\Psi_T\\rangle`, *not* normalised -- its norm
        carries the spectral weight.
    omega, eta : float
        Frequency and Lorentzian broadening.
    chi_max, cutoff : int, float
        Truncation control for the correction vector.
    solver : {'krylov', 'cg'}
        Local linear solver (see the module docstring).
    L2_mpo : MPO, optional
        :math:`\\mathcal L^2`, reused across frequencies; built on demand.
    mixer_alpha : float
        Weight of the source :math:`|A\rangle` in the truncation density
        matrix; decays over sweeps.  ``0`` (default) uses a plain SVD.
    target_X : bool
        Also target the *real* part of the correction vector,
        :math:`|X\rangle = -(\omega-\mathcal L)|Y\rangle/\eta`, when
        truncating -- Jeckelmann's multi-target prescription.  Off by default:
        on the chains benchmarked here two-site sweeps already explore well
        enough that neither this nor the source mixer moved the answer
        (:math:`4.07\times10^{-4}` vs :math:`4.06\times10^{-4}` at
        :math:`\chi=60`), while both cost time.  Turn them on if a sweep looks
        stuck.
    target_alpha : float
        Weight of the extra targets in the density matrix.
    """

    def __init__(self, L_mpo: MPO, source: MPS, omega: float, eta: float,
                 chi_max: int = 128, cutoff: float = 1e-10, solver: str = "ddmrg",
                 L2_mpo: MPO | None = None, mixer_alpha: float = 0.0,
                 krylov_dim: int = 120, cg_tol: float = 1e-7, cg_maxiter: int = 300,
                 krylov_tol: float = 1e-7, mpo_tol: float = 1e-13,
                 target_X: bool = False, target_alpha: float = 0.1):
        self.Lm = L_mpo
        self.source = source
        self.omega = float(omega)
        self.eta = float(eta)
        self.chi_max = chi_max
        self.cutoff = cutoff
        if solver == "cg":
            solver = "ddmrg"                      # backwards-compatible alias
        if solver not in ("ddmrg", "krylov"):
            raise ValueError("solver must be 'ddmrg' (variational, default) or "
                             "'krylov' (complex correction vector)")
        self.solver = solver
        self.mpo_tol = mpo_tol
        self.krylov_dim = krylov_dim
        self.cg_tol = cg_tol
        self.cg_maxiter = cg_maxiter
        self.krylov_tol = krylov_tol
        self.target_X = bool(target_X)
        self.target_alpha = float(target_alpha)
        self._L2 = L2_mpo
        self.mixer = _Mixer(mixer_alpha) if mixer_alpha and mixer_alpha > 0 else None
        self._Id = None

    # ------------------------------------------------------------------
    @property
    def L2(self) -> MPO:
        """:math:`\\mathcal L^2`, compressed (exactly) to its true MPO rank.

        For a nearest-neighbour chain the naive product has :math:`D = D_L^2`
        but rank only :math:`\\sim D_L^2/4`, and every effective-operator
        contraction scales linearly in :math:`D`, so this is a free speed-up.
        """
        if self._L2 is None:
            self._L2 = mpo_multiply(self.Lm, self.Lm, name="L^2").compress(self.mpo_tol)
        return self._L2

    def _M_mpo(self) -> MPO:
        """``(omega - L)^2 + eta^2`` as an MPO (the DDMRG functional operator)."""
        if self._Id is None:
            self._Id = identity_mpo(self.Lm.sites)
        M = mpo_add(self.L2, self.Lm * (-2.0 * self.omega))
        M = mpo_add(M, self._Id * (self.omega ** 2 + self.eta ** 2), name="M(omega)")
        return M.compress(self.mpo_tol)

    # ------------------------------------------------------------------
    def functional(self, Y: MPS) -> tuple[float, float]:
        r"""Return ``(W, <A|Y>)`` from *global* MPS contractions.

        Correct but expensive at large :math:`\chi` (it streams the
        :math:`\mathcal L^2` environments), so the sweep reads :math:`W` off
        the local block instead -- see :meth:`_local_functional`.  Kept as an
        independent check and used by the tests.
        """
        l2 = streaming_mpo_expectation(Y, self.L2).real
        l1 = streaming_mpo_expectation(Y, self.Lm).real
        n2 = Y.overlap(Y).real
        AY = self.source.overlap(Y)
        M = l2 - 2.0 * self.omega * l1 + (self.omega ** 2 + self.eta ** 2) * n2
        W = M + 2.0 * self.eta * AY.real
        return W, AY.real

    @staticmethod
    def _local_functional(meff, theta, b, eta: float) -> tuple[float, float]:
        r"""``(W, <A|Y>)`` evaluated on the two-site block.

        With the state in mixed canonical form around this bond the
        environments are isometries, so
        :math:`\langle Y|M|Y\rangle=\langle\theta|M_{\rm eff}|\theta\rangle`
        and :math:`\langle A|Y\rangle=\langle b|\theta\rangle` *exactly* --
        one extra matrix-vector product instead of a full sweep of
        :math:`\mathcal L^2` contractions.
        """
        AY = float(np.real(inner(b, theta)))
        MY = float(np.real(inner(theta, meff.matvec(theta))))
        return MY + 2.0 * eta * AY, AY

    def spectral_from_functional(self, W: float) -> float:
        return -W / (np.pi * self.eta)

    # ------------------------------------------------------------------
    def run(self, psi0: MPS | None = None, n_sweeps: int = 6, tol: float = 1e-6,
            verbose: bool = False) -> dict:
        """Sweep to convergence; returns the spectral function and diagnostics."""
        if self.solver == "ddmrg":
            return self._run_variational(psi0, n_sweeps, tol, verbose)
        return self._run_krylov(psi0, n_sweeps, tol, verbose)

    # ------------------------------------------------------------------
    def _trivial_result(self, Y):
        return {"omega": self.omega, "eta": self.eta, "I": 0.0, "I_direct": 0.0,
                "ReG": 0.0, "Y": Y, "sweeps": 0, "chi": 1, "W": 0.0, "history": [],
                "local_iters": 0, "converged": True, "solver": self.solver}

    def _run_variational(self, psi0, n_sweeps, tol, verbose) -> dict:
        r"""Jeckelmann DDMRG: minimise :math:`W` block by block with conjugate
        gradient on the true effective operator
        :math:`P\big[(\omega-\mathcal L)^2+\eta^2\big]P`.

        Warm-starting each block from the current correction vector, and
        tightening the local tolerance only as the sweeps settle, keeps the
        iteration count around ten per block despite the
        :math:`(W/\eta)^2` condition number of the squared operator.
        """
        Y = (psi0.copy() if psi0 is not None else self.source.copy() * 1.0)
        Y.canonical_form(chi_max=self.chi_max, cutoff=self.cutoff, normalize=False)
        if self.source.norm == 0 or self.source.get_T(0).norm() == 0:
            return self._trivial_result(Y)

        self._Mm = self._M_mpo()
        Menv = MPOEnvironment(Y, self._Mm, Y)
        # a second, cheap environment for L, used to build the |X> target
        Lenv = MPOEnvironment(Y, self.Lm, Y) if self.target_X else None
        Senv = OverlapEnvironment(Y, self.source)
        L, prev_I, hist = Y.L, None, []
        cg_iters = 0
        W_last, AY_last = np.nan, np.nan

        for sweep in range(n_sweeps):
            for direction, rng in (("right", range(L - 1)), ("left", range(L - 2, -1, -1))):
                for i in rng:
                    Y.move_center_to(i if direction == "right" else i + 1,
                                     chi_max=self.chi_max, cutoff=self.cutoff)
                    Menv.del_LP(i + 1)
                    Menv.del_RP(i + 1)
                    if Lenv is not None:
                        Lenv.del_LP(i + 1)
                        Lenv.del_RP(i + 1)
                    Senv.invalidate(i)
                    b = Senv.project_two_site(i) * self.source.norm
                    if b.norm() < 1e-300:
                        theta = two_site_theta(Y, i) * 0.0
                    else:
                        meff = TwoSiteEffH(Menv, i)
                        # loose early, tight once the sweeps have settled: the
                        # local solve only needs to beat the current sweep error
                        tol_loc = max(self.cg_tol, 1e-3 * 10.0 ** (-sweep))
                        guess = two_site_theta(Y, i) * Y.norm
                        theta, info = conjugate_gradient(
                            meff.matvec, b * (-self.eta), guess,
                            tol=tol_loc, maxiter=self.cg_maxiter)
                        cg_iters += info.n_iter
                    Y.norm = 1.0
                    extra = []
                    if self.mixer is not None and self.mixer.active:
                        extra.append(b)
                    if Lenv is not None:
                        # Jeckelmann targets the *real* part of the correction
                        # vector too, |X> = -(omega - L)|Y>/eta.  Truncating on
                        # |Y> alone throws away states that carry weight in
                        # Re G, and costs real accuracy at small chi.
                        leff = TwoSiteEffH(Lenv, i)
                        extra.append((leff.matvec(theta) - self.omega * theta)
                                     * (1.0 / self.eta))
                    alpha = self.mixer.alpha if self.mixer is not None else 0.0
                    if extra and alpha <= 0:
                        alpha = self.target_alpha
                    _split_with_targets(Y, i, theta, extra, direction,
                                        self.chi_max, self.cutoff, alpha)
                    if direction == "left" and i == 0:
                        # exact W of the *stored* (already truncated) state:
                        # LP[0] / RP[2] are untouched by the split
                        W_last, AY_last = self._local_functional(
                            meff if b.norm() >= 1e-300 else TwoSiteEffH(Menv, i),
                            two_site_theta(Y, i), b, self.eta)
                    Menv.del_LP(i + 1)
                    Menv.del_RP(i + 1)
                    if Lenv is not None:
                        Lenv.del_LP(i + 1)
                        Lenv.del_RP(i + 1)
                    Senv.invalidate(i)
            if self.mixer is not None:
                self.mixer.step()
            W, AY = W_last, AY_last
            I = self.spectral_from_functional(W)
            hist.append(I)
            if verbose:
                print(f"    [ddmrg] w={self.omega:+.4f} sweep {sweep + 1}: "
                      f"I={I:.10f}  I_dir={-AY / np.pi:.10f}  chi={Y.max_chi}  "
                      f"cg={cg_iters}")
            # Stop when the sweeps stop moving *relative to the truncation
            # error*: |I_var - I_direct| is an honest floor, so chasing below
            # it just burns sweeps.
            floor = max(tol * max(abs(I), 1e-8), 0.1 * abs(I + AY / np.pi))
            if prev_I is not None and abs(I - prev_I) < floor:
                prev_I = I
                break
            prev_I = I

        # the left sweep ended at bond 0, so Y is already canonical with the
        # centre on site 0 and W_last describes exactly this state
        W, AY = W_last, AY_last
        return {"omega": self.omega, "eta": self.eta,
                "I": self.spectral_from_functional(W), "I_direct": -AY / np.pi,
                "ReG": self._real_part(Y), "Y": Y, "sweeps": len(hist),
                "chi": Y.max_chi, "W": W, "history": hist, "solver": self.solver,
                "local_iters": cg_iters, "converged": len(hist) < n_sweeps}

    def _run_krylov(self, psi0, n_sweeps, tol, verbose) -> dict:
        r"""Kuehner-White / Nocera-Alvarez correction vector.

        The MPS carries the *complex* :math:`|c\rangle` and each two-site block
        solves :math:`P(\omega+i\eta-\mathcal L)P\,c = P|A\rangle` in a Krylov
        space of :math:`\mathcal L_{\rm eff}`.  Cheaper per matvec than the
        variational route (no :math:`\mathcal L^2`), but the spectral function
        is only :math:`O(\varepsilon)` accurate.
        """
        C = (psi0.copy() if psi0 is not None else self.source.copy())
        C = C.astype_complex()
        C.canonical_form(chi_max=self.chi_max, cutoff=self.cutoff, normalize=False)
        if self.source.norm == 0 or self.source.get_T(0).norm() == 0:
            return self._trivial_result(C)

        Lenv = MPOEnvironment(C, self.Lm, C)
        Senv = OverlapEnvironment(C, self.source)
        L, prev_I, hist = C.L, None, []
        kry_iters = 0
        G_last = complex(np.nan)
        for sweep in range(n_sweeps):
            for direction, rng in (("right", range(L - 1)), ("left", range(L - 2, -1, -1))):
                for i in rng:
                    C.move_center_to(i if direction == "right" else i + 1,
                                     chi_max=self.chi_max, cutoff=self.cutoff)
                    Lenv.del_LP(i + 1)
                    Lenv.del_RP(i + 1)
                    Senv.invalidate(i)
                    b = Senv.project_two_site(i) * self.source.norm
                    if b.norm() < 1e-300:
                        theta = two_site_theta(C, i) * 0.0
                    else:
                        heff = TwoSiteEffH(Lenv, i)
                        tol_loc = max(self.krylov_tol, 1e-3 * 10.0 ** (-2 * sweep))
                        theta, kinfo = lanczos_correction_vector_flat(
                            heff.matvec, b, self.omega, self.eta,
                            n_max=self.krylov_dim, tol=tol_loc)
                        kry_iters += kinfo.n_iter
                    C.norm = 1.0
                    extra = [b] if (self.mixer is not None and self.mixer.active) else []
                    alpha = self.mixer.alpha if self.mixer is not None else 0.0
                    _split_with_targets(C, i, theta, extra, direction,
                                        self.chi_max, self.cutoff, alpha)
                    if direction == "left" and i == 0:
                        # after the split, so this is the overlap of the state
                        # actually stored (truncation included)
                        G_last = complex(inner(b, two_site_theta(C, i)))
                    Lenv.del_LP(i + 1)
                    Lenv.del_RP(i + 1)
                    Senv.invalidate(i)
            if self.mixer is not None:
                self.mixer.step()
            G = G_last
            I = -G.imag / np.pi
            hist.append(I)
            if verbose:
                print(f"    [cv]    w={self.omega:+.4f} sweep {sweep + 1}: "
                      f"I={I:.10f}  chi={C.max_chi}  krylov={kry_iters}")
            if prev_I is not None and abs(I - prev_I) < tol * max(abs(I), 1e-8):
                break
            prev_I = I

        G = G_last
        return {"omega": self.omega, "eta": self.eta, "I": -G.imag / np.pi,
                "I_direct": -G.imag / np.pi, "ReG": G.real, "Y": C,
                "sweeps": len(hist), "chi": C.max_chi, "W": np.nan, "history": hist,
                "solver": "krylov", "local_iters": kry_iters,
                "converged": len(hist) < n_sweeps}

    # ------------------------------------------------------------------
    def _real_part(self, Y: MPS) -> float:
        r""":math:`\mathrm{Re}\,G = \langle A|X\rangle` with
        :math:`|X\rangle = -(\omega-\mathcal L)|Y\rangle/\eta`."""
        ly = streaming_mpo_expectation(self.source, self.Lm, Y).real
        ay = self.source.overlap(Y).real
        return -(self.omega * ay - ly) / self.eta

    @staticmethod
    def _invalidate(Lenv, Senv, Menv, i, full: bool = False):
        Lenv.del_LP(i + 1)
        Lenv.del_RP(i + 1)
        Senv.invalidate(i)
        if Menv is not None:
            Menv.del_LP(i + 1)
            Menv.del_RP(i + 1)


# ----------------------------------------------------------------------
def correction_vector(L_mpo: MPO, source: MPS, omega: float, eta: float, **kw) -> dict:
    """Convenience wrapper around :class:`DDMRGSolver`."""
    n_sweeps = kw.pop("n_sweeps", 8)
    tol = kw.pop("tol", 1e-8)
    verbose = kw.pop("verbose", False)
    psi0 = kw.pop("psi0", None)
    return DDMRGSolver(L_mpo, source, omega, eta, **kw).run(
        psi0=psi0, n_sweeps=n_sweeps, tol=tol, verbose=verbose)
