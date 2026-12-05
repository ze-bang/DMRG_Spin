r"""Exact diagonalisation references for the finite-temperature workflow.

Two independent references are provided:

* :func:`ed_spectral_function` -- the Lehmann representation evaluated from a
  full dense diagonalisation.  This is *exact* (up to the explicit Lorentzian
  broadening) and is the primary benchmark.
* :func:`qed_spectral_function` -- a bridge to the external ``qed`` package
  (finite-temperature Lanczos, ``method='ftlm_dynamical'``), used as an
  independent, differently-implemented cross-check.

The Lehmann formula for a (not necessarily Hermitian) probe :math:`A` is

.. math::
    I_A(\omega) = \frac1Z \sum_{m,n} e^{-\beta E_n}\,|\langle m|A|n\rangle|^2\,
                  \delta_\eta\!\big(\omega - (E_m - E_n)\big),

which is exactly what the Liouville-space resolvent
:math:`-\pi^{-1}\mathrm{Im}\langle\Psi_T|A^\dagger(\omega+i\eta-\mathcal L)^{-1}
A|\Psi_T\rangle` evaluates -- see ``docs/THEORY.md``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["dense_operator", "momentum_operator_dense", "ed_spectral_function",
           "ed_thermal_expectation", "ed_sum_rules", "qed_spectral_function",
           "EDReference"]


def _kron_list(mats):
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def dense_operator(model, coeffs, opname: str) -> np.ndarray:
    r""":math:`\sum_j c_j\, O_j` as a dense matrix in the physical Hilbert space."""
    L = model.L
    d = model.sites[0].dim
    out = np.zeros((d ** L, d ** L), dtype=complex)
    for j, c in enumerate(coeffs):
        if c == 0:
            continue
        mats = [np.eye(d)] * L
        mats[j] = model.sites[j].get_dense(opname)
        out += c * _kron_list(mats)
    return out


def momentum_operator_dense(model, opname: str, k: float, boundary: str = None) -> np.ndarray:
    """Dense counterpart of :meth:`PurifiedModel.momentum_operator_mpo`."""
    boundary = boundary or model.boundary
    L = model.L
    if boundary == "open":
        coeffs = np.sqrt(2.0 / (L + 1)) * np.sin(k * (np.arange(L) + 1))
    else:
        coeffs = np.exp(1j * k * np.arange(L)) / np.sqrt(L)
    return dense_operator(model, coeffs, opname)


class EDReference:
    """Cached dense diagonalisation of a model, for repeated spectral queries."""

    def __init__(self, model):
        self.model = model
        self.H = model.dense_H()
        self.E, self.V = np.linalg.eigh(self.H)
        self.dim = len(self.E)

    def logZ(self, beta: float) -> float:
        e = -beta * self.E
        m = np.max(e)
        return float(m + np.log(np.sum(np.exp(e - m))))

    def weights(self, beta: float) -> np.ndarray:
        e = -beta * self.E
        w = np.exp(e - np.max(e))
        return w / np.sum(w)

    def expectation(self, A: np.ndarray, beta: float) -> complex:
        p = self.weights(beta)
        Ad = self.V.conj().T @ A @ self.V
        return complex(np.sum(p * np.diagonal(Ad)))

    def spectral(self, A: np.ndarray, beta: float, omegas, eta: float,
                 broadening: str = "lorentzian") -> np.ndarray:
        r"""Lehmann :math:`I_A(\omega)` with Lorentzian (or Gaussian) broadening."""
        Amn = self.V.conj().T @ A @ self.V
        w2 = np.abs(Amn) ** 2
        p = self.weights(beta)[None, :]          # e^{-beta E_n}/Z, n = column
        dE = self.E[:, None] - self.E[None, :]   # E_m - E_n
        wgt = (w2 * p).ravel()
        de = dE.ravel()
        keep = wgt > 1e-16 * max(wgt.max(), 1e-300)
        wgt, de = wgt[keep], de[keep]
        omegas = np.asarray(omegas, dtype=float)
        out = np.empty_like(omegas)
        for i, w in enumerate(omegas):
            x = w - de
            if broadening == "lorentzian":
                out[i] = np.sum(wgt * (eta / np.pi) / (x * x + eta * eta))
            else:
                out[i] = np.sum(wgt * np.exp(-0.5 * (x / eta) ** 2)
                                / (eta * np.sqrt(2 * np.pi)))
        return out

    def sum_rules(self, A: np.ndarray, beta: float) -> dict:
        r"""Exact moments :math:`\int I\,d\omega = \langle A^\dagger A\rangle_T`
        and :math:`\int \omega I\,d\omega = \langle A^\dagger[H,A]\rangle_T`."""
        Ad = A.conj().T
        comm = self.H @ A - A @ self.H
        return {"m0": self.expectation(Ad @ A, beta).real,
                "m1": self.expectation(Ad @ comm, beta).real,
                "m2": self.expectation(
                    (Ad @ self.H - self.H @ Ad) @ comm, beta).real}


def ed_spectral_function(model, beta: float, omegas, eta: float, opname: str = "Sz",
                         momentum: float = None, coeffs=None,
                         broadening: str = "lorentzian"):
    """One-shot exact reference; returns ``(I, info)``."""
    ref = EDReference(model)
    if coeffs is not None:
        A = dense_operator(model, coeffs, opname)
    elif momentum is not None:
        A = momentum_operator_dense(model, opname, momentum)
    else:
        raise ValueError("give either `momentum` or `coeffs`")
    I = ref.spectral(A, beta, omegas, eta, broadening)
    info = ref.sum_rules(A, beta)
    info["logZ"] = ref.logZ(beta)
    info["E"] = float(np.sum(ref.weights(beta) * ref.E))
    return I, info


def ed_thermal_expectation(model, A: np.ndarray, beta: float) -> complex:
    return EDReference(model).expectation(A, beta)


def ed_sum_rules(model, A: np.ndarray, beta: float) -> dict:
    return EDReference(model).sum_rules(A, beta)


# ----------------------------------------------------------------------
def qed_spectral_function(model, beta: float, omegas, eta: float, q_int: int,
                          num_random_vectors: int = 16, krylov_dim: int = 120,
                          verbose: bool = False):
    r"""Independent cross-check via the external ``qed`` package (FTLM).

    Uses the periodic plane-wave convention
    :math:`S^z_Q = N^{-1/2}\sum_j e^{-iQj}S^z_j` with :math:`Q = 2\pi q/N`, so
    the model must be periodic for the comparison to be meaningful.  Note that
    this is a *stochastic* method (finite-temperature Lanczos with random
    vectors), so agreement is expected only to the sampling error.

    The primary, unambiguous reference in this package is
    :class:`EDReference` (exact Lehmann); this bridge is a second opinion from a
    differently-implemented code.

    Returns ``(omega, S)``.  Raises ``RuntimeError`` with an actionable message
    if the installed ``qed`` build does not expose a finite-temperature
    dynamical lane in memory (some builds gate it behind the directory/CLI
    form, which needs the compiled ``ED`` binary and a ``parameters.def``
    deck).
    """
    import math

    import qed
    from qed import _core

    L = model.L
    if model.boundary != "periodic":
        raise ValueError("the qed bridge uses the plane-wave convention; "
                         "build the model with boundary='periodic'")
    builder = qed.input.HamiltonianBuilder(L)
    builder.heisenberg(model.bond_pairs(), J=1.0)
    H = builder.to_operator()

    obs = _core.Operator(L, 0.5)
    Q = 2.0 * math.pi * q_int / L
    coef = 1.0 / math.sqrt(L)
    for j in range(L):
        phase = complex(math.cos(-Q * j), math.sin(-Q * j))
        obs.add_one_body(_core.OP_SZ, j, coef * phase)

    try:
        res = qed.spectral(H, [obs], T=[1.0 / beta], omega=list(np.asarray(omegas)),
                           method="ftlm_dynamical", eta=eta, krylov_dim=krylov_dim,
                           num_random_vectors=num_random_vectors, verbose=verbose)
    except NotImplementedError as exc:
        raise RuntimeError(
            "this qed build gates finite-temperature dynamics behind the "
            "directory/CLI lane (method='dynamical_thermal'), which needs the "
            "compiled ED binary and a parameters.def deck. Use EDReference for "
            f"an exact reference instead. Original message: {exc}") from exc
    return np.asarray(res.omega), np.asarray(res.S_real)
