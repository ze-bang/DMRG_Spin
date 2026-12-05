"""Exact references for stage S5 (epic §8.2 tier 1): spin-1/2 chains that are free fermions.

A spin-1/2 chain whose terms are nearest-neighbour products of S^x, S^y (in any combination: XX, XY, the Ising
coupling S^x S^x) plus one-site S^z fields is quadratic in the Majorana operators of the Jordan-Wigner
transformation, a_{2i} = (prod_{k<i} sigma^z_k) sigma^x_i and a_{2i+1} = (prod_{k<i} sigma^z_k) sigma^y_i
(sigma = 2 S, a_m^2 = 1):

    sigma^z_i = -i a_{2i} a_{2i+1},   sigma^x_i sigma^b_{i+1} = -i a_{2i+1} a^b_{i+1},
    sigma^y_i sigma^b_{i+1} = +i a_{2i} a^b_{i+1}   (a^x_{i+1} = a_{2i+2}, a^y_{i+1} = a_{2i+3}),

so H = (i/4) sum_mn A_mn a_m a_n + const with A real antisymmetric (``Majorana.from_spec``). Then, with iA = W diag(l) W^dag:
  thermal <a a^T> = 1 + tanh(beta iA / 2) (beta = inf: the ground state, 1 + sign(iA));
  Z = prod_{l > 0} 2 cosh(beta l / 2) e^{-beta const}; <H> = (i/4) sum A_mn <a_m a_n> + const;
  a(t) = e^{A t} a in the Heisenberg picture, so <a_p(t) a_r> = [e^{At} G]_pr;
  <S^z_i(t) S^z_j(0)> = -(1/4) <a_p(t) a_q(t) a_r a_s> (p, q = 2i, 2i+1; r, s = 2j, 2j+1) by Wick's theorem.
The S^z S^z spectral function of a sum A_c = sum_j c_j S^z_j is a sum over pairs of modes, sum_{mu nu} amp_{mu nu}
delta(omega - l_mu - l_nu) plus the elastic |<A_c>|^2 delta(omega), broadened here by a Lorentzian (eta) or a Gaussian.
Every formula is checked against exact diagonalization of the same spec in tests/test_s5.py."""
from __future__ import annotations

import math

import numpy as np

from .model import ModelSpec, canonical_terms

_SPM = {"Sp": {"x": 0.5, "y": 0.5j}, "Sm": {"x": 0.5, "y": -0.5j}}     # S^+- = (sigma^x +- i sigma^y) / 2


class NotQuadratic(ValueError):
    """The spec is not a free-fermion chain in this Jordan-Wigner frame."""


class Majorana:
    def __init__(self, A, const=0.0):
        A = np.asarray(A, dtype=float)
        if np.max(np.abs(A + A.T)) > 1e-12:
            raise ValueError("A must be antisymmetric")
        self.A, self.const = A, float(const)
        self.n = A.shape[0] // 2
        self.lam, self.W = np.linalg.eigh(1j * A)

    # -- builders
    @classmethod
    def from_spec(cls, spec: ModelSpec) -> "Majorana":
        """The Majorana form of a spin-1/2 chain spec (open, MPS order = chain order); NotQuadratic otherwise."""
        if spec.infinite or spec.mixed_S or spec.S != 0.5:
            raise NotQuadratic("finite spin-1/2 chains only")
        terms, const = canonical_terms(spec)
        N = spec.N
        X = np.zeros((2 * N, 2 * N), dtype=complex)        # H = sum_{m<n} X_mn a_m a_n + const
        for c, ops in terms:
            sites = [s for _, s in ops]
            if len(ops) == 1 and ops[0][0] == "Sz":
                i = sites[0]
                X[2 * i, 2 * i + 1] += c * 0.5 * (-1j)          # S^z = sigma^z / 2 = -(i/2) a_2i a_2i+1
            elif len(ops) == 2 and sites[1] == sites[0] + 1 and all(o in _SPM for o, _ in ops):
                i = sites[0]
                for ba, fa in _SPM[ops[0][0]].items():
                    for bb, fb in _SPM[ops[1][0]].items():
                        m = 2 * i + 1 if ba == "x" else 2 * i
                        sgn = -1j if ba == "x" else 1j
                        n = 2 * i + 2 if bb == "x" else 2 * i + 3
                        X[m, n] += c * fa * fb * sgn
            else:
                raise NotQuadratic(f"term {c} {list(ops)} is not quadratic in the Jordan-Wigner Majoranas")
        A = -2j * (X - X.T)                                   # (i/2) A_mn a_m a_n = X_mn a_m a_n for m < n
        if np.max(np.abs(A.imag)) > 1e-12:
            raise NotQuadratic("H is not Hermitian in this form (complex Majorana couplings)")
        return cls(A.real, float(np.real(const)))

    # -- states
    def G(self, beta=math.inf):
        """<a a^T> at inverse temperature beta (inf: the ground state; a zero mode then sits half filled)."""
        f = np.sign(self.lam) if math.isinf(beta) else np.tanh(0.5 * beta * self.lam)
        return np.eye(2 * self.n) + (self.W * f) @ self.W.conj().T

    def energy(self, beta=math.inf):
        return float(np.real(0.25j * np.sum(self.A * self.G(beta)))) + self.const

    def logZ(self, beta):
        lp = np.sort(self.lam)[self.n:]
        return float(np.sum(np.logaddexp(0.5 * beta * lp, -0.5 * beta * lp))) - beta * self.const

    def R(self, t):
        """e^{A t} (real orthogonal)."""
        return np.real((self.W * np.exp(-1j * self.lam * t)) @ self.W.conj().T)

    # -- correlations
    def sz(self, beta=math.inf):
        G = self.G(beta)
        return np.array([np.real(-0.5j * G[2 * i, 2 * i + 1]) for i in range(self.n)])

    def szsz_t(self, t, j, beta=math.inf):
        """<S^z_i(t) S^z_j(0)> for every i (complex)."""
        G = self.G(beta)
        X = self.R(t) @ G
        r, s = 2 * j, 2 * j + 1
        out = np.empty(self.n, dtype=complex)
        for i in range(self.n):
            p, q = 2 * i, 2 * i + 1
            out[i] = -0.25 * (G[p, q] * G[r, s] - X[p, r] * X[q, s] + X[p, s] * X[q, r])
        return out

    def _modes(self, c, beta):
        """(frequencies l_mu + l_nu, amplitudes, elastic weight) of the S^z S^z spectrum of A_c = sum c_j S^z_j."""
        G = self.G(beta)
        W, Y = self.W, self.W.conj().T @ G
        c = np.asarray(c, dtype=float)
        P = (W[0::2, :].T * c) @ W[1::2, :]                       # P_mn = sum_i c_i W_{2i,m} W_{2i+1,n}
        Q = (Y[:, 0::2] * c) @ Y[:, 1::2].T                       # Q_mn = sum_j c_j Y_{m,2j} Y_{n,2j+1}
        amp = 0.25 * P * (Q - Q.T)
        freq = self.lam[:, None] + self.lam[None, :]
        el = float(np.dot(c, self.sz(beta))) ** 2
        return freq.ravel(), amp.ravel(), el

    def szsz_c_t(self, t, c, beta=math.inf):
        """<A_c(t) A_c(0)>, A_c = sum_j c_j S^z_j, from the mode sum (checks szsz_t)."""
        f, a, el = self._modes(c, beta)
        return complex(np.sum(a * np.exp(-1j * f * t))) + el

    def szsz_spectrum(self, omegas, c, beta=math.inf, eta=None, sigma=None, elastic=True):
        """S(omega) = sum amp delta(omega - freq) of A_c, broadened by a Lorentzian of half-width ``eta`` (DDMRG's
        convention) or a Gaussian of width ``sigma``; ``elastic`` adds |<A_c>|^2 delta(omega)."""
        f, a, el = self._modes(c, beta)
        w = np.asarray(omegas, dtype=float)[:, None]
        if (eta is None) == (sigma is None):
            raise ValueError("give eta (Lorentzian) or sigma (Gaussian)")
        k = (lambda x: (eta / math.pi) / (x ** 2 + eta ** 2)) if eta is not None else \
            (lambda x: np.exp(-0.5 * (x / sigma) ** 2) / (math.sqrt(2 * math.pi) * sigma))
        S = np.real(k(w - f[None, :]) @ a)
        if elastic:
            S = S + el * k(w[:, 0])
        return S


def xx_chain(L: int, J: float = 1.0, h: float = 0.0) -> ModelSpec:
    """Open XX chain H = J sum_i (S^x_i S^x_{i+1} + S^y_i S^y_{i+1}) - h sum_i S^z_i (free fermions, U(1))."""
    terms = []
    for i in range(L - 1):
        terms += [(0.5 * J, (("Sp", i), ("Sm", i + 1))), (0.5 * J, (("Sm", i), ("Sp", i + 1)))]
    if h:
        terms += [(-h, (("Sz", i),)) for i in range(L)]
    return ModelSpec(N=L, terms=[(complex(c), o) for c, o in terms], symmetry=["U1:Sz"],
                     lattice={"kind": "chain", "boundary": "open", "L": L}, params={"model": "XX", "J": J, "h": h},
                     name=f"xx_chain_L{L}_J{J:g}_h{h:g}")


def tfi_chain(L: int, J: float = 1.0, g: float = 1.0) -> ModelSpec:
    """Open transverse-field Ising chain H = -J sum sigma^x_i sigma^x_{i+1} - g sum sigma^z_i (Pauli matrices,
    sigma = 2 S): -4 J S^x S^x - 2 g S^z. No S^z symmetry (Z2 parity only)."""
    terms = [(complex(-4.0 * J), (("Sx", i), ("Sx", i + 1))) for i in range(L - 1)]
    terms += [(complex(-2.0 * g), (("Sz", i),)) for i in range(L)]
    return ModelSpec(N=L, terms=terms, symmetry=[], lattice={"kind": "chain", "boundary": "open", "L": L},
                     params={"model": "TFI", "J": J, "g": g}, name=f"tfi_chain_L{L}_J{J:g}_g{g:g}")
