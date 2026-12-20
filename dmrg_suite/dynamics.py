"""Stage S5: dynamics (epic §7.5 "Dynamics"): correlation functions in real time, spectral functions in frequency,
and their automatic diagnostics.

Time domain (TeNPy, any spec ``evolve`` runs; T = 0 and T > 0):

- ``correlator(spec, gs, times, cfg, A, B, j)``: G_i(t) = <psi| A_i(t) B_j(0) |psi> for every site i, psi an
  eigenstate of energy E (a ground state): G_i(t) = e^{iEt} <psi| A_i e^{-iHt} B_j |psi>, one evolution of B_j|psi>.
  ``A`` may be a tuple of operator names (e.g. ("Sx", "Sy", "Sz")): G[t, a, i], all from the same evolution.
  With ``coeffs`` instead of ``j`` (e.g. ``sine_mode``): G(t) = <psi| A_c(t)^dag A_c(0) |psi>, A_c = sum_j c_j A_j
  applied as an MPO (open chains: the standing waves of momentum k = pi n / (N + 1)).
- ``thermal_correlator``: the same at inverse temperature beta on the purified state |Psi_beta> (``thermal.cool``):
  G_i(t) = <Psi| A_{p,i} e^{-i L t} B_{p,j} |Psi>, L = H_P - H~_Q (``thermal.doubled(spec, 1, -1)``), which holds
  because L|Psi> = 0; one evolution, no phase.
- ``spectrum_from_time``: S(omega) = (1/2 pi) int dt e^{i omega t} G(t) W(t) over [-T, T] with G(-t) = G(t)* (A = B^dag),
  W a Gaussian window of width ``sigma_t`` (the spectrum is then broadened by a Gaussian of width 1/sigma_t).

Frequency domain: the correction vector at T = 0 and T > 0 runs on the frozen DDMRG_FT_Spin engine (``dmrg_suite.ddmrg``).

Diagnostics on any S(omega): ``sum_rule`` (int S d omega against G(0) = <A^dag A>), ``detailed_balance_residual``
(S(-omega) = e^{-beta omega} S(omega); exact only without broadening), and the quantum Fisher information
``qfi_from_spectrum`` (ported from DDMRG_FT_Spin 49d795c ``observables/fisher.py``: f_Q = 4 int_0^inf tanh(beta w / 2)
(1 - e^{-beta w}) S(w) dw for the asymmetric S; a Lorentzian broadening eta biases f_Q at FIRST order in eta, so a
warning is raised for eta > 0 unless ``qfi_extrapolate`` takes eta -> 0)."""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from . import _removed
from .backends import Unsupported
from .evolve import Evolution, evolve, start_state, tenpy_model
from .model import ModelSpec


def sine_mode(N: int, n: int) -> tuple:
    """(k, c): k = pi n / (N + 1), c_j = sqrt(2 / (N + 1)) sin(k (j + 1)): the standing waves of an open chain
    (DDMRG_FT_Spin's convention for open chains)."""
    k = math.pi * n / (N + 1)
    return k, math.sqrt(2.0 / (N + 1)) * np.sin(k * (np.arange(N) + 1))


def _op_sum_mpo(spec, coeffs, op, symmetry):
    """The MPO of sum_j c_j op_j on the spec's sites (a ModelSpec of one-site terms, built by the TeNPy backend)."""
    terms = [(complex(c), ((op, j),)) for j, c in enumerate(coeffs) if c != 0]
    s = ModelSpec(N=spec.N, terms=terms, sites=dict(spec.sites), symmetry=["U1:Sz"] if op == "Sz" else [],
                  name="op_sum")
    M, _ = tenpy_model(s, symmetry if op == "Sz" else "none")
    return M.H_MPO


def _source(spec, psi, j, coeffs, B, symmetry, chi):
    phi = psi.copy()
    if coeffs is not None:
        if B != "Sz":
            raise Unsupported("correlator: coeffs= sums Sz only (charged operators as single sites j)")
        W = _op_sum_mpo(spec, coeffs, B, symmetry)
        W.apply(phi, {"compression_method": "SVD", "trunc_params": {"chi_max": int(chi), "svd_min": 1e-14}})
    else:
        phi.apply_local_op(int(j), B, unitary=False, renormalize=False)
    return phi


@dataclass
class Correlation:
    """G[t_index, i] (complex; one column when ``coeffs`` was given), the evolution's records and settings."""
    t: np.ndarray
    G: np.ndarray
    records: list
    config: dict
    extra: dict


def correlator(spec: ModelSpec, gs, times, cfg: Evolution | None = None, A="Sz", B="Sz", j=None, coeffs=None,
               energy=None, symmetry="U1:Sz", sites=None) -> Correlation:
    """G_i(t) = <psi| A_i(t) B_j(0) |psi> (or, with ``coeffs``, <psi| A_c(t)^dag A_c |psi>, A_c = sum_j c_j Sz_j) for
    the eigenstate psi = ``gs`` (a TeNPy GroundState or MPS) of energy ``energy`` (default <psi|H|psi>, measured).
    ``A``: an operator name (G[t, i]) or a tuple of names (G[t, a, i], one evolution; with ``j`` only)."""
    from tenpy.networks.mps import MPSEnvironment
    cfg = cfg or Evolution()
    if (j is None) == (coeffs is None):
        raise ValueError("give exactly one of j (a site) and coeffs (a sum over sites)")
    model = tenpy_model(spec, symmetry)
    M, const = model
    psi = start_state(spec, gs, symmetry, model=M)
    psi.norm = 1.0
    E = float(np.real(M.H_MPO.expectation_value(psi))) if energy is None else float(energy) - const
    many = not isinstance(A, str)
    if many and coeffs is not None:
        raise ValueError("correlator: a tuple of operators A goes with a site j, not with coeffs")
    phi = _source(spec, psi, j, coeffs, B, symmetry, cfg.chi)
    bra = phi.copy() if coeffs is not None else psi
    sites = list(range(spec.N)) if sites is None else list(sites)

    def fn(st, t):
        env = MPSEnvironment(bra, st)
        if coeffs is not None:
            g = complex(env.full_contraction(0)) * np.exp(1j * E * t)
            return {"G_re": [g.real], "G_im": [g.imag]}
        ph = np.exp(1j * E * t)
        v = np.array([np.asarray(env.expectation_value(a, sites=sites), dtype=complex) * ph
                      for a in (A if many else (A,))])
        v = v if many else v[0]
        return {"G_re": v.real.tolist(), "G_im": v.imag.tolist()}

    traj = evolve(spec, phi, times, cfg, symmetry=symmetry, observables=(), measure=fn, model=model)
    G = np.array([np.array(r["G_re"]) + 1j * np.array(r["G_im"]) for r in traj.records])
    return Correlation(t=traj.t, G=G, records=traj.records, config=cfg.to_dict(),
                       extra={"energy": E + const, "source_norm": float(phi.norm), "sites": sites, "j": j,
                              "A": list(A) if many else A, "B": B, "T": 0.0})


def thermal_correlator(spec: ModelSpec, beta: float, times, cfg: Evolution | None = None, A="Sz", B="Sz", j=None,
                       coeffs=None, cool_cfg: Evolution | None = None, symmetry="U1:Sz", sites=None,
                       thermal=None) -> Correlation:
    """G_i(t) = Tr[rho_beta A_i(t) B_j(0)] by purification: |Psi_beta> from ``thermal.cool`` (or ``thermal``, a
    Thermal of the same spec whose last beta is ``beta``), then exp(-i L t) B_{p,j}|Psi_beta> on the doubled chain."""
    from tenpy.networks.mps import MPSEnvironment
    from .thermal import cool, doubled
    cfg = cfg or Evolution()
    if (j is None) == (coeffs is None):
        raise ValueError("give exactly one of j (a site) and coeffs (a sum over sites)")
    th = thermal if thermal is not None else cool(spec, [0.0, float(beta)] if beta > 0 else [0.0], cool_cfg,
                                                   symmetry=symmetry, observables=())
    if abs(th.beta[-1] - beta) > 1e-12:
        raise ValueError(f"thermal state is at beta {th.beta[-1]}, not {beta}")
    specL = doubled(spec, 1.0, -1.0)
    psi = th.psi.copy()
    psi.norm = 1.0
    if coeffs is not None:
        c2 = np.zeros(2 * spec.N)
        c2[0::2] = coeffs
        phi = _source(specL, psi, None, c2, B, symmetry, cfg.chi)
        bra = phi.copy()
    else:
        phi = _source(specL, psi, 2 * int(j), None, B, symmetry, cfg.chi)
        bra = psi
    sites = list(range(spec.N)) if sites is None else list(sites)

    def fn(st, t):
        env = MPSEnvironment(bra, st)
        if coeffs is not None:
            g = complex(env.full_contraction(0))
            return {"G_re": [g.real], "G_im": [g.imag]}
        v = np.asarray(env.expectation_value(A, sites=[2 * i for i in sites]), dtype=complex)
        return {"G_re": v.real.tolist(), "G_im": v.imag.tolist()}

    traj = evolve(specL, phi, times, cfg, symmetry=symmetry, observables=(), measure=fn)
    G = np.array([np.array(r["G_re"]) + 1j * np.array(r["G_im"]) for r in traj.records])
    return Correlation(t=traj.t, G=G, records=traj.records, config=cfg.to_dict(),
                       extra={"beta": float(beta), "source_norm": float(phi.norm), "sites": sites, "j": j, "A": A,
                              "B": B, "thermal_config": th.config, "logZ": float(th.logZ[-1])})


# ---- frequency ------------------------------------------------------------------------------------------------------
def spectrum_from_time(t, G, omegas, sigma_t=None):
    """S(omega) = (1/pi) Re int_0^T dt e^{i omega t} G(t) W(t) (trapezoid; t uniform from 0), W(t) = exp(-t^2 /
    (2 sigma_t^2)) (default sigma_t = T / 4, so W(T) = e^-8). Equal to the spectrum broadened by a Gaussian of
    width 1/sigma_t when G(-t) = G(t)*. G: (len(t),) or (len(t), m) -> S of shape (len(omegas),) or (len(omegas), m)."""
    t = np.asarray(t, dtype=float)
    G = np.asarray(G, dtype=complex)
    if abs(t[0]) > 1e-12 or np.max(np.abs(np.diff(t) - (t[1] - t[0]))) > 1e-9 * max(1.0, t[-1]):
        raise ValueError("spectrum_from_time needs a uniform time grid starting at 0")
    T = t[-1]
    sig = T / 4.0 if sigma_t is None else float(sigma_t)
    w = np.full(len(t), t[1] - t[0])
    w[0] *= 0.5
    w[-1] *= 0.5
    win = np.exp(-t ** 2 / (2 * sig ** 2)) * w
    ph = np.exp(1j * np.outer(np.asarray(omegas, dtype=float), t))      # (n_omega, n_t)
    Gw = G * (win[:, None] if G.ndim == 2 else win)
    return np.real(ph @ Gw) / math.pi


def gaussian(x, sigma):
    return np.exp(-0.5 * (x / sigma) ** 2) / (math.sqrt(2 * math.pi) * sigma)


def lorentzian(x, eta):
    return (eta / math.pi) / (x ** 2 + eta ** 2)


def sum_rule(omegas, S, m0_exact) -> dict:
    """int S d omega over the grid (trapezoid) against the exact zeroth moment <A^dag A>: coverage = ratio. The grid
    must span the whole support (both signs of omega at T > 0); broadening tails make coverage a little below 1."""
    m0 = float(np.trapezoid(np.asarray(S), np.asarray(omegas)))
    out = {"m0_numeric": m0, "m0_exact": float(m0_exact)}
    if m0_exact:
        out["coverage"] = m0 / float(m0_exact)
        out["m0_rel_err"] = abs(m0 - m0_exact) / abs(m0_exact)
    return out


def detailed_balance_residual(omegas, S, beta):
    """(S(-omega) - e^{-beta omega} S(omega)) / max(|S(-omega)|, 1e-12) on a grid symmetric about 0 (DDMRG_FT_Spin's
    diagnostic; exact for the unbroadened spectrum, O(broadening) otherwise)."""
    w = np.asarray(omegas, dtype=float)
    S = np.asarray(S, dtype=float)
    if not np.allclose(w, -w[::-1]):
        return np.array([np.nan])
    Sm = S[::-1]
    return (Sm - np.exp(-beta * w) * S) / np.maximum(np.abs(Sm), 1e-12)


# ---- quantum Fisher information (ported from DDMRG_FT_Spin 49d795c, observables/fisher.py) -------------------------------
def qfi_weight(omegas, beta):
    """4 tanh(beta w / 2)(1 - e^{-beta w}), accurate as beta w -> 0."""
    x = 0.5 * beta * np.asarray(omegas, dtype=float)
    return 4.0 * np.tanh(x) * (-np.expm1(-2.0 * x))


@dataclass
class QFI:
    beta: float
    f_Q: float
    tail_fraction: float      # share of the weight in the top 10 % of the grid: large = the window cut the integrand
    norm: float               # int S over omega > 0
    eta: float = 0.0
    n_omega: int = 0
    eta_bias_warning: bool = False

    # Attributes removed in 2.0.0, refused with what to use instead (dmrg_suite/_removed.py).
    _REMOVED = {"entanglement_depth": "f_Q itself: f_Q > m means at least (m + 1)-partite entanglement (the property "
                                      "gave floor(f_Q), one too low for a non-integer f_Q)"}

    def __getattr__(self, name):
        _removed.refuse_attribute(self, name, self._REMOVED)


def qfi_from_spectrum(omegas, S, beta, eta=0.0, deconvolve=False, warn=True) -> QFI:
    """f_Q of the asymmetric S(omega) (only omega > 0 used). A Lorentzian broadening eta biases f_Q at first order in
    eta (DDMRG_FT_Spin measured: the error halves with eta); with eta > 0 a UserWarning says so (``warn``), and
    ``qfi_extrapolate`` over several eta is the remedy. ``deconvolve`` subtracts the second-order term only."""
    w = np.asarray(omegas, dtype=float)
    s = np.asarray(S, dtype=float)
    if w.shape != s.shape:
        raise ValueError(f"omegas {w.shape} and S {s.shape} disagree")
    o = np.argsort(w)
    w, s = w[o], s[o]
    pos = w > 0.0
    if not np.any(pos):
        raise ValueError("QFI needs positive frequencies; the grid has none")
    wp, sp = w[pos], s[pos]
    kernel = qfi_weight(wp, beta)
    integrand = kernel * sp
    if deconvolve and eta > 0.0 and wp.size >= 3:
        d2 = np.gradient(np.gradient(kernel, wp), wp)
        integrand = integrand - 0.5 * eta * eta * d2 * sp
    f_Q = float(np.trapezoid(integrand, wp))
    norm = float(np.trapezoid(sp, wp))
    cut = wp[0] + 0.9 * (wp[-1] - wp[0])
    tail = wp >= cut
    tail_frac = (float(np.trapezoid(sp[tail], wp[tail]) / norm) if norm > 0 and np.count_nonzero(tail) > 1 else 0.0)
    flag = bool(eta > 0)
    if flag and warn:
        warnings.warn(f"QFI from a Lorentzian-broadened spectrum (eta = {eta:g}) is biased at first order in eta; "
                      "extrapolate several eta to 0 (qfi_extrapolate)", UserWarning, stacklevel=2)
    return QFI(beta=float(beta), f_Q=f_Q, tail_fraction=tail_frac, norm=norm, eta=float(eta), n_omega=int(wp.size),
               eta_bias_warning=flag)


def qfi_extrapolate(results, order=1) -> QFI:
    """Fit f_Q against eta (polynomial of ``order``) and take the eta -> 0 intercept (DDMRG_FT_Spin's remedy)."""
    rs = list(results)
    if len(rs) < order + 1:
        raise ValueError(f"order-{order} fit needs {order + 1} broadenings, got {len(rs)}")
    etas = np.array([r.eta for r in rs], dtype=float)
    if np.unique(np.round(etas, 12)).size != etas.size:
        raise ValueError("duplicate eta values: cannot extrapolate")
    if len({round(r.beta, 12) for r in rs}) != 1:
        raise ValueError("results span several temperatures")
    coef = np.polyfit(etas, np.array([r.f_Q for r in rs]), order)
    return QFI(beta=rs[0].beta, f_Q=float(coef[-1]), tail_fraction=max(r.tail_fraction for r in rs),
               norm=float(np.mean([r.norm for r in rs])), eta=0.0, n_omega=max(r.n_omega for r in rs))
