"""Small exact diagonalization of a ModelSpec, for the spec gate and the tests (sparse Lanczos; sector dimensions up
to a few million on a workstation). Larger references come from a dedicated ED code (the tier-2 check uses QED_Spin).
Basis states are base-(2S+1) integers, digit m <-> S^z = S - m."""
from __future__ import annotations

import itertools
from math import comb

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from .model import ModelSpec, canonical_terms


def basis(N, d, twoSz=None):
    """Sorted basis codes; twoSz=None gives the full space."""
    S = (d - 1) / 2
    if d == 2 and twoSz is not None:
        nup = (N + twoSz) // 2
        if (N + twoSz) % 2 or not 0 <= nup <= N:
            raise ValueError("no such sector")
        # digit 0 = up; choose the down sites
        codes = np.fromiter((sum(1 << k for k in c) for c in itertools.combinations(range(N), N - nup)),
                            dtype=np.int64, count=comb(N, nup))
        return np.sort(codes)
    codes = np.arange(d ** N, dtype=np.int64)
    if twoSz is None:
        return codes
    digits = (codes[:, None] // d ** np.arange(N)) % d
    tot = np.rint(2 * (S - digits).sum(axis=1)).astype(int)
    return codes[tot == twoSz]


def hamiltonian(spec: ModelSpec, twoSz=None, states=None):
    """Sparse H in the sector (S^z conserving terms only when twoSz is given), or on a given sorted basis ``states``
    (codes as in ``basis``) that the terms must map into itself: a constrained space. On a given basis the purely
    diagonal (S^z-only) terms are summed into one diagonal first."""
    if spec.infinite:
        raise ValueError("ed: tile an infinite spec onto a finite ring first (model.tile)")
    d = int(round(2 * spec.S + 1))
    S = spec.S
    given = states is not None
    if given:
        states = np.asarray(states, dtype=np.int64)
        if np.any(np.diff(states) <= 0):
            raise ValueError("states must be sorted and distinct")
    else:
        states = basis(spec.N, d, twoSz)
    terms, const = canonical_terms(spec)
    pw = d ** np.arange(spec.N, dtype=np.int64)
    rows, cols, vals = [], [], []
    if given:
        diag = np.zeros(len(states), dtype=complex)
        rest = []
        for c, ops in terms:
            if all(o == "Sz" for o, _ in ops):
                amp = np.full(len(states), complex(c))
                for _, s in ops:
                    amp = amp * (S - (states // pw[s]) % d)
                diag += amp
            else:
                rest.append((c, ops))
        terms = rest
        rows.append(np.arange(len(states))), cols.append(np.arange(len(states))), vals.append(diag)
    for c, ops in terms:
        cur = states.copy()
        amp = np.full(len(states), complex(c))
        for o, s in reversed(ops):           # rightmost factor acts first
            m = (cur // pw[s]) % d
            sz = S - m
            if o == "Sz":
                amp = amp * sz
            elif o == "Sp":
                amp = amp * np.sqrt(np.maximum(S * (S + 1) - sz * (sz + 1), 0.0))
                cur = np.where(m > 0, cur - pw[s], cur)
                amp = np.where(m > 0, amp, 0.0)
            elif o == "Sm":
                amp = amp * np.sqrt(np.maximum(S * (S + 1) - sz * (sz - 1), 0.0))
                cur = np.where(m < d - 1, cur + pw[s], cur)
                amp = np.where(m < d - 1, amp, 0.0)
        keep = np.nonzero(np.abs(amp) > 1e-15)[0]
        tgt = np.searchsorted(states, cur[keep])
        if (twoSz is not None or given) and (np.any(tgt >= len(states))
                                             or np.any(states[np.minimum(tgt, len(states) - 1)] != cur[keep])):
            raise ValueError(f"term {c} {ops} leaves the {'given basis' if given else 'S^z sector'}")
        rows.append(tgt), cols.append(keep), vals.append(amp[keep])
    n = len(states)
    H = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    H = H + const * sp.identity(n, format="csr")
    if H.nnz == 0 or abs(H.imag).max() < 1e-15:
        H = H.real
    return H, states


def ground_state(spec: ModelSpec, twoSz=0, k=1, vectors=False):
    H, states = hamiltonian(spec, twoSz)
    if H.shape[0] <= 2000:
        w, v = np.linalg.eigh(H.toarray())
        w, v = w[:k], v[:, :k]
    else:
        w, v = sla.eigsh(H, k=k, which="SA", tol=1e-14, ncv=max(20, 2 * k + 1))
        o = np.argsort(w)
        w, v = w[o], v[:, o]
    return (w, v, states) if vectors else w


def szsz(spec: ModelSpec, vec, states):
    """<S^z_i S^z_j> matrix of one state in the basis ``states``."""
    d = int(round(2 * spec.S + 1))
    p = np.abs(vec) ** 2
    z = np.stack([spec.S - (states // d ** s) % d for s in range(spec.N)])
    return (z * p) @ z.T


def s2_commutator_norm(spec: ModelSpec) -> float:
    """||[H, S_tot^2]|| (Frobenius, dense, full space; N <= 12 at S = 1/2)."""
    from .model import ss_terms
    H, _ = hamiltonian(spec, None)
    s2 = ModelSpec(N=spec.N, terms=[t for i in range(spec.N) for j in range(spec.N) for t in ss_terms(i, j)],
                   sites=spec.sites)
    S2, _ = hamiltonian(s2, None)
    C = (H @ S2 - S2 @ H)
    return float(np.sqrt((abs(C.toarray()) ** 2).sum()))


def translation(states, N, d, perm):
    """Sparse permutation matrix T of the site map i -> perm[i] on a basis closed under it (codes as in ``basis``):
    T|s> = |s'> with s'_{perm[i]} = s_i, i.e. the content of site i moves to site perm[i]."""
    states = np.asarray(states, dtype=np.int64)
    pw = d ** np.arange(N, dtype=np.int64)
    new = np.zeros(len(states), dtype=np.int64)
    for i in range(N):
        new += ((states // pw[i]) % d) * pw[int(perm[i])]
    idx = np.searchsorted(states, new)
    if np.any(idx >= len(states)) or np.any(states[np.minimum(idx, len(states) - 1)] != new):
        raise ValueError("translation: the basis is not closed under the permutation")
    n = len(states)
    return sp.csr_matrix((np.ones(n), (idx, np.arange(n))), shape=(n, n))


def momentum_levels(spec: ModelSpec, twoSz, perm, ks, n=1, penalty=20.0, tol=1e-12) -> dict:
    """Lowest ``n`` levels at each momentum k of the translation ``perm`` (site i -> perm[i]): a plane wave
    sum_x exp(i k x) |x> has T|psi> = exp(-i k)|psi>. Each k is the lowest part of the spectrum of
    H + penalty (T - e^{-ik})^+ (T - e^{-ik}), which equals H on that momentum and lies at least penalty
    (2 - 2 cos(2 pi / order)) higher on every other: choose penalty above the bandwidth of interest. Returns
    {k: [levels]}."""
    H, states = hamiltonian(spec, twoSz)
    d = int(round(2 * spec.S + 1))
    T = translation(states, spec.N, d, perm)
    Id = sp.identity(H.shape[0], format="csr")
    out = {}
    for k in ks:
        P = 2 * Id - np.exp(1j * k) * T - np.exp(-1j * k) * T.T
        if abs(np.sin(k)) < 1e-14:
            P = P.real
        Hk = H + penalty * P
        if Hk.shape[0] <= 2000:
            w = np.linalg.eigvalsh(Hk.toarray())[:n]
        else:
            w = sla.eigsh(Hk, k=n, which="SA", tol=tol, ncv=max(20, 2 * n + 1), return_eigenvectors=False)
        out[float(k)] = sorted(float(np.real(x)) for x in w)
    return out
