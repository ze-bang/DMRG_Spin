r"""Krylov-space kernels operating directly on :class:`SymTensor` "vectors".

Everything here only needs ``+``, scalar multiplication, ``inner`` and
``norm``, so the same routines drive the ground-state search, imaginary-time
evolution and the correction-vector solves.

The correction-vector routine implements the Krylov-space variant of
Nocera & Alvarez, Phys. Rev. E **94**, 053308 (2016): rather than inverting the
*squared* operator :math:`(\omega-\mathcal L)^2+\eta^2` -- whose condition
number is :math:`\sim (W/\eta)^2` -- one tridiagonalises :math:`\mathcal L`
once and solves the tiny complex system :math:`(\omega+i\eta-T)z = \|A\| e_1`.
"""

from __future__ import annotations

import numpy as np

from ..linalg.symtensor import FlatSpace, SymTensor, inner

__all__ = ["lanczos_ground_state", "lanczos_expm", "lanczos_correction_vector",
           "lanczos_correction_vector_flat",
           "conjugate_gradient", "LanczosResult"]


class LanczosResult:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        return f"LanczosResult({self.__dict__})"


def _axpy(a, x: SymTensor, y: SymTensor) -> SymTensor:
    """``a*x + y`` without an extra copy of ``x``."""
    return y + a * x


def lanczos_ground_state(matvec, v0: SymTensor, n_max: int = 40, tol: float = 1e-13,
                         reortho: bool = True, min_iter: int = 2,
                         space: FlatSpace = None):
    """Lowest eigenpair of a Hermitian operator, by Lanczos on flat vectors.

    Like the other kernels here the Krylov arithmetic runs on a dense
    :class:`FlatSpace` view, so reorthogonalisation is one GEMV pair rather than
    a Python loop over blocks.
    """
    nrm = v0.norm()
    if nrm < 1e-300:
        raise ValueError("lanczos: zero start vector")
    sp = FlatSpace.of(v0) if space is None else space
    N = sp.size
    n_max = max(1, min(n_max, N))
    V = np.zeros((n_max, N), dtype=np.result_type(v0.dtype, np.float64))
    V[0] = sp.to_flat(v0) / nrm

    alphas: list[float] = []
    betas: list[float] = []
    E_prev, theta, n_used = np.inf, np.array([1.0]), 1
    E = np.inf
    for j in range(n_max):
        w = sp.to_flat(matvec(sp.from_flat(V[j])))
        a = float(np.real(np.vdot(V[j], w)))
        alphas.append(a)
        w -= a * V[j]
        if j > 0:
            w -= betas[-1] * V[j - 1]
        if reortho:
            w -= V[:j + 1].T @ (V[:j + 1].conj() @ w)
        b = float(np.linalg.norm(w))
        T = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        evals, evecs = np.linalg.eigh(T)
        E = float(evals[0])
        theta = evecs[:, 0]
        n_used = j + 1
        # dmrg_suite fix (DDMRG_FT_Spin 49d795c tested `n_used >= min_iter` first): a breakdown
        # (b ~ 0: the Krylov space is invariant, so E is exact) or the end of the space must stop the loop at any
        # iteration, else V[j + 1] = w / b divides by zero (a breakdown at the first iteration, e.g. a Neel start
        # on a long chain, gave NaN and then "SVD did not converge") or indexes past V.
        if (b < 1e-12 or j == n_max - 1
                or (n_used >= min_iter and abs(E - E_prev) < tol * max(abs(E), 1.0))):
            break
        E_prev = E
        betas.append(b)
        V[j + 1] = w / b
    psi = sp.from_flat(theta @ V[:n_used])
    psi = psi * (1.0 / max(psi.norm(), 1e-300))
    return E, psi, LanczosResult(n_iter=n_used, converged=abs(E - E_prev))


def lanczos_expm(matvec, v0: SymTensor, dt: complex, n_max: int = 30,
                 tol: float = 1e-12, reortho: bool = True,
                 space: FlatSpace = None):
    r"""``exp(dt * A) |v0>`` by Lanczos, for Hermitian ``A``, on flat vectors.

    ``dt`` is real and negative for imaginary-time evolution
    (:math:`e^{-\tau H}`), or purely imaginary for real time.  This is the inner
    loop of TDVP, so it carries the same flat-vector treatment as the other
    kernels -- which matters most for two-dimensional models, where TDVP is the
    only available way to cool.
    """
    nrm = v0.norm()
    if nrm < 1e-300:
        return v0.copy()
    sp = FlatSpace.of(v0) if space is None else space
    N = sp.size
    n_max = max(1, min(n_max, N))
    V = np.zeros((n_max, N), dtype=np.result_type(v0.dtype, np.float64))
    V[0] = sp.to_flat(v0) / nrm

    alphas: list[float] = []
    betas: list[float] = []
    coeff = np.array([1.0 + 0.0j])
    n_used = 1
    for j in range(n_max):
        w = sp.to_flat(matvec(sp.from_flat(V[j])))
        a = float(np.real(np.vdot(V[j], w)))
        alphas.append(a)
        w -= a * V[j]
        if j > 0:
            w -= betas[-1] * V[j - 1]
        if reortho:
            w -= V[:j + 1].T @ (V[:j + 1].conj() @ w)
        b = float(np.linalg.norm(w))
        T = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        ev, evec = np.linalg.eigh(T)
        coeff = evec @ (np.exp(dt * ev) * evec[0, :].conj())
        n_used = j + 1
        # the last Krylov coefficient bounds the truncation of the exponential
        if (n_used > 1 and abs(coeff[-1]) < tol) or b < 1e-13 or j == n_max - 1:
            break
        betas.append(b)
        V[j + 1] = w / b
    # for imaginary time `dt` is real, so `coeff` stays real and the state is
    # never silently promoted to complex (which would double the cost)
    return sp.from_flat((nrm * coeff[:n_used]) @ V[:n_used])


def lanczos_correction_vector(matvec, b: SymTensor, omega: float, eta: float,
                              n_max: int = 60, tol: float = 1e-10, reortho: bool = True):
    r"""Solve :math:`(\omega + i\eta - A)|c\rangle = |b\rangle` in a Krylov space.

    Returns ``(X, Y, info)`` with :math:`|c\rangle = |X\rangle + i|Y\rangle`, so
    that :math:`\mathrm{Im}\,\langle b|c\rangle = \langle b|Y\rangle`.
    """
    nrm = b.norm()
    if nrm < 1e-300:
        z = b.copy()
        return z, z.copy(), LanczosResult(n_iter=0, residual=0.0)
    V = [b / nrm]
    alphas: list[float] = []
    betas: list[float] = []
    z = None
    resid = np.inf
    for j in range(n_max):
        w = matvec(V[-1])
        a = float(np.real(inner(V[-1], w)))
        alphas.append(a)
        w = w - a * V[-1]
        if j > 0:
            w = w - betas[-1] * V[-2]
        if reortho:
            for u in V:
                w = w - complex(inner(u, w)) * u
        bb = w.norm()
        T = (np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)).astype(complex)
        rhs = np.zeros(len(alphas), dtype=complex)
        rhs[0] = nrm
        M = (omega + 1j * eta) * np.eye(len(alphas)) - T
        z = np.linalg.solve(M, rhs)
        # residual of the full system is |beta_j * z_j|
        resid = abs(bb * z[-1]) / max(nrm, 1e-300)
        if resid < tol or bb < 1e-13 or j == n_max - 1:
            break
        betas.append(bb)
        V.append(w / bb)
    X = np.real(z[0]) * V[0]
    Y = np.imag(z[0]) * V[0]
    for c, u in zip(z[1:], V[1:]):
        X = X + float(np.real(c)) * u
        Y = Y + float(np.imag(c)) * u
    return X, Y, LanczosResult(n_iter=len(alphas), residual=resid)


def conjugate_gradient(matvec, b: SymTensor, x0: SymTensor | None = None,
                       tol: float = 1e-10, maxiter: int = 400, space: FlatSpace = None):
    r"""CG for a Hermitian positive-definite operator, on flat vectors.

    This is the local solver of Jeckelmann's DDMRG: it minimises
    :math:`\langle\psi|M|\psi\rangle + 2\eta\,\mathrm{Re}\langle A|\psi\rangle`
    with :math:`M = P\big[(\omega-\mathcal L)^2+\eta^2\big]P` by solving
    :math:`M\psi = -\eta A`.

    The vector arithmetic runs on a dense :class:`FlatSpace` view rather than
    on block lists, so each iteration is a handful of BLAS calls plus one
    matrix-vector product.

    Returns ``(x, info)``.
    """
    sp = FlatSpace.of(b) if space is None else space
    bf = sp.to_flat(b)
    x0f = sp.to_flat(x0) if x0 is not None else np.zeros_like(bf)

    def A(v):
        return sp.to_flat(matvec(sp.from_flat(v)))

    Ax = A(x0f)
    dtype = np.result_type(bf.dtype, x0f.dtype, Ax.dtype, np.float64)
    bf = bf.astype(dtype, copy=False)
    x = x0f.astype(dtype, copy=False)
    r = bf - Ax.astype(dtype, copy=False)
    p_ = r.copy()
    rz = complex(np.vdot(r, r))
    bnorm = max(float(np.linalg.norm(bf)), 1e-300)
    it = 0
    for it in range(1, maxiter + 1):
        Ap = A(p_)
        pAp = complex(np.vdot(p_, Ap))
        if abs(pAp) < 1e-300:
            break
        alpha = rz / pAp
        x = x + alpha * p_
        r = r - alpha * Ap
        res = float(np.linalg.norm(r)) / bnorm
        if res < tol:
            break
        rz_new = complex(np.vdot(r, r))
        p_ = r + (rz_new / rz) * p_
        rz = rz_new
    return sp.from_flat(x), LanczosResult(n_iter=it,
                                          residual=float(np.linalg.norm(r)) / bnorm)


def lanczos_correction_vector_flat(matvec, b: SymTensor, omega: float, eta: float,
                                   n_max: int = 120, tol: float = 1e-8,
                                   reortho: bool = True, space: FlatSpace = None):
    r"""Complex correction vector :math:`(\omega+i\eta-A)|c\rangle=|b\rangle`,
    with the Krylov algebra done on flat vectors.  Returns ``(c, info)``."""
    nrm = b.norm()
    if nrm < 1e-300:
        return b.copy(), LanczosResult(n_iter=0, residual=0.0)
    sp = FlatSpace.of(b) if space is None else space
    N = sp.size
    n_max = max(1, min(n_max, N))
    V = np.zeros((n_max, N), dtype=np.result_type(b.dtype, np.float64))
    V[0] = sp.to_flat(b) / nrm
    alphas: list[float] = []
    betas: list[float] = []
    z = np.zeros(1, dtype=complex)
    n_used, resid = 0, np.inf
    for j in range(n_max):
        w = sp.to_flat(matvec(sp.from_flat(V[j])))
        a = float(np.real(np.vdot(V[j], w)))
        alphas.append(a)
        w -= a * V[j]
        if j > 0:
            w -= betas[-1] * V[j - 1]
        if reortho:
            w -= V[:j + 1].T @ (V[:j + 1].conj() @ w)
        bb = float(np.linalg.norm(w))
        n = j + 1
        n_used = n
        T = (np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)).astype(complex)
        rhs = np.zeros(n, dtype=complex)
        rhs[0] = nrm
        z = np.linalg.solve((omega + 1j * eta) * np.eye(n) - T, rhs)
        resid = abs(bb * z[-1]) / max(nrm, 1e-300)
        if resid < tol or bb < 1e-13 or j == n_max - 1:
            break
        betas.append(bb)
        V[j + 1] = w / bb
    c = sp.from_flat((z @ V[:n_used]).astype(complex))
    return c, LanczosResult(n_iter=n_used, residual=resid)
