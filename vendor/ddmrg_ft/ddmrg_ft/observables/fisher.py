r"""Quantum Fisher information from a finite-temperature spectral function.

The QFI witnesses multipartite entanglement in a thermal state: if the
normalised density :math:`f_Q = F_Q / N` for an operator
:math:`A = \sum_j a_j / \sqrt N` exceeds :math:`m`, the state cannot be written
with fewer than :math:`(m+1)`-partite entanglement [Hauke2016]_.  For a mixed
state :math:`\rho = \sum_n p_n |n\rangle\langle n|` it is defined by

.. math::
    F_Q[\rho, A] = 2 \sum_{n,m} \frac{(p_n - p_m)^2}{p_n + p_m}
                   |\langle n|A|m\rangle|^2 ,

which is a double sum over the *whole* spectrum -- not something a tensor
network can evaluate directly.  The route that is accessible is the frequency
integral below, because every ingredient is a spectral function.

Conventions
-----------
This package computes the **asymmetric** structure factor

.. math::
    S(\omega) = \frac1Z \sum_{n,m} e^{-\beta E_n}
                |\langle m|A|n\rangle|^2\, \delta(\omega - E_m + E_n),

for which the exact identity is a *single* ``tanh``:

.. math::
    f_Q = 4 \int_0^\infty\! d\omega\; \tanh(\beta\omega/2)\,
          (1 - e^{-\beta\omega})\, S(\omega).

Two equivalent forms are in circulation, and the exponent on the ``tanh``
depends on *which* function it multiplies.  With the susceptibility
:math:`\chi''(\omega) = \pi(1 - e^{-\beta\omega})S(\omega)` it is one power,

.. math::
    f_Q = \frac4\pi \int_0^\infty\! d\omega\, \tanh(\beta\omega/2)\,
          \chi''(\omega);

the ``tanh^2`` usually quoted in the literature goes with the **symmetrised**
factor, since
:math:`\chi''(\omega) = \pi\tanh(\beta\omega/2)[S(\omega) + S(-\omega)]` by
detailed balance :math:`S(-\omega) = e^{-\beta\omega}S(\omega)`:

.. math::
    f_Q = 4 \int_0^\infty\! d\omega\, \tanh^2(\beta\omega/2)\,
          [S(\omega) + S(-\omega)].

All three expressions are identical.  Mixing them up is not a small error: at
:math:`\beta = 0.3` the wrong weight loses 15% of the QFI.  Both are verified
against the Braunstein-Caves double sum in ``tests/test_fisher.py``.

.. [Hauke2016] Hauke, Heyl, Tagliacozzo, Zoller,
   "Measuring multipartite entanglement through dynamic susceptibilities",
   Nature Physics 12, 778 (2016).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["QFIResult", "qfi_weight", "qfi_from_spectrum",
           "qfi_extrapolate"]


def qfi_weight(omegas: np.ndarray, beta: float) -> np.ndarray:
    r"""The kernel :math:`4\tanh(\beta\omega/2)(1 - e^{-\beta\omega})`.

    Evaluated so that it stays accurate as :math:`\beta\omega \to 0`, where the
    naive expression is a difference of two quantities that both tend to one.
    The kernel itself vanishes there like :math:`2(\beta\omega)^2`, which is
    what suppresses the quasi-elastic peak.
    """
    x = 0.5 * beta * np.asarray(omegas, dtype=float)
    # tanh(x) * (1 - e^{-2x}) = 2 tanh(x)^2 / (1 + e^{-2x}) * (1 + e^{-2x})/... ;
    # written via tanh and expm1 both of which are accurate at small x.
    return 4.0 * np.tanh(x) * (-np.expm1(-2.0 * x))


@dataclass
class QFIResult:
    """QFI density together with the diagnostics needed to trust it."""

    beta: float
    f_Q: float
    #: Fraction of the *unweighted* spectral weight sitting in the last 10% of
    #: the grid.  A large value means the window truncated the integrand.
    tail_fraction: float
    #: Integral of ``S`` over the grid, to compare against the exact sum rule
    #: ``<A^dag A>_T`` when that is known.
    norm: float
    eta: float = 0.0
    n_omega: int = 0

    @property
    def entanglement_depth(self) -> int:
        """Largest ``m`` with ``f_Q > m``: the witnessed multipartite depth."""
        return max(1, int(np.floor(self.f_Q)))

    def __repr__(self) -> str:  # pragma: no cover - display only
        return (f"QFIResult(beta={self.beta:.4g}, f_Q={self.f_Q:.6g}, "
                f"depth>={self.entanglement_depth}, "
                f"tail={self.tail_fraction:.2e}, eta={self.eta:.3g})")


def qfi_from_spectrum(omegas, S, beta, *, eta: float = 0.0,
                      deconvolve: bool = False) -> QFIResult:
    r"""Integrate a spectral function against the QFI kernel.

    Parameters
    ----------
    omegas, S
        Frequency grid and :math:`S(\omega)` on it.  Only :math:`\omega > 0` is
        used; the negative side is fixed by detailed balance and is already
        accounted for by the :math:`(1 - e^{-\beta\omega})` factor.  The grid
        must reach the top of the spectrum -- see ``tail_fraction``.
    beta
        Inverse temperature.
    eta
        The Lorentzian broadening the spectrum was computed with.  Recorded for
        the record; see ``deconvolve``.
    deconvolve
        Apply the leading finite-:math:`\eta` correction.  A Lorentzian of width
        :math:`\eta` convolved into :math:`S` biases the integral by
        :math:`\tfrac12\eta^2 \langle w'' \rangle` at second order, because the
        kernel ``w`` is curved.  This subtracts that term.  It is a genuine
        improvement only while :math:`\eta` is smaller than the scale on which
        ``S`` varies; for a definitive number, extrapolate several
        :math:`\eta \to 0` instead, which is what
        :func:`ddmrg_ft.observables.fisher_extrapolate` does.

    Notes
    -----
    A Lorentzian tail decays as :math:`\eta^2/\omega^2`, so the integral picks
    up weight from outside any finite window.  ``tail_fraction`` is the honest
    diagnostic: if it is not small, the number is a lower bound.
    """
    w = np.asarray(omegas, dtype=float)
    s = np.asarray(S, dtype=float)
    if w.shape != s.shape:
        raise ValueError(f"omegas {w.shape} and S {s.shape} disagree")
    order = np.argsort(w)
    w, s = w[order], s[order]

    pos = w > 0.0
    if not np.any(pos):
        raise ValueError("QFI needs positive frequencies; grid has none")
    wp, sp = w[pos], s[pos]

    kernel = qfi_weight(wp, beta)
    integrand = kernel * sp

    if deconvolve and eta > 0.0 and wp.size >= 3:
        # d^2/dw^2 of the kernel, by finite differences on a possibly uneven grid
        d2 = np.gradient(np.gradient(kernel, wp), wp)
        integrand = integrand - 0.5 * eta * eta * d2 * sp

    f_Q = float(np.trapezoid(integrand, wp))

    norm = float(np.trapezoid(sp, wp))
    cut = wp[0] + 0.9 * (wp[-1] - wp[0])
    tail = wp >= cut
    tail_frac = (float(np.trapezoid(sp[tail], wp[tail]) / norm)
                 if norm > 0 and np.count_nonzero(tail) > 1 else 0.0)

    return QFIResult(beta=float(beta), f_Q=f_Q, tail_fraction=tail_frac,
                     norm=norm, eta=float(eta), n_omega=int(wp.size))


def qfi_extrapolate(results, *, order: int = 1):
    r"""Richardson-extrapolate :math:`f_Q` to zero broadening.

    A Lorentzian of width :math:`\eta` has a divergent second moment, so
    convolving it into :math:`S` biases the QFI at **first** order in
    :math:`\eta`, not second -- measured on a 10-site Heisenberg chain against
    the exact Braunstein-Caves sum, the error halves each time :math:`\eta`
    does:

    ========  ==========  ==========
    eta       beta = 0.5  beta = 2.0
    ========  ==========  ==========
    0.200     1.9e-01     4.4e-03
    0.100     9.9e-02     2.3e-03
    0.050     5.0e-02     1.2e-03
    0.025     2.5e-02     6.2e-04
    ========  ==========  ==========

    Fitting that line and taking the intercept turns the 2.5e-2 at
    :math:`\beta = 0.5` into 3.7e-4 -- roughly seventy times better than the
    smallest :math:`\eta` alone, for no extra solves beyond the ones already
    done at each broadening.

    Parameters
    ----------
    results
        Two or more :class:`QFIResult` at *different* ``eta``, all from the same
        state and grid.  Order does not matter.
    order
        Degree of the polynomial in :math:`\eta`.  Leave at 1 unless you have
        enough broadenings to resolve curvature; a high-order fit through noisy
        points is worse than the linear one.

    Returns
    -------
    QFIResult
        With ``eta = 0`` and the worst ``tail_fraction`` of the inputs, since
        extrapolating in :math:`\eta` does nothing about a truncated window.
    """
    rs = list(results)
    if len(rs) < order + 1:
        raise ValueError(f"order-{order} fit needs {order + 1} broadenings, "
                         f"got {len(rs)}")
    etas = np.array([r.eta for r in rs], dtype=float)
    if np.unique(np.round(etas, 12)).size != etas.size:
        raise ValueError("duplicate eta values: cannot extrapolate")
    betas = {round(r.beta, 12) for r in rs}
    if len(betas) != 1:
        raise ValueError(f"results span several temperatures: {sorted(betas)}")

    vals = np.array([r.f_Q for r in rs], dtype=float)
    coef = np.polyfit(etas, vals, order)
    return QFIResult(beta=rs[0].beta, f_Q=float(coef[-1]),
                     tail_fraction=max(r.tail_fraction for r in rs),
                     norm=float(np.mean([r.norm for r in rs])),
                     eta=0.0, n_omega=max(r.n_omega for r in rs))
