r"""Exact diagonalisation resolved into :math:`U(1)` magnetisation sectors.

The dense reference in :mod:`ed_reference` diagonalises the whole
:math:`2^N`-dimensional space, which caps it near :math:`N = 12`.  Splitting on
:math:`S^z_{\rm tot}` turns one :math:`2^N` diagonalisation into
:math:`N+1` diagonalisations of size :math:`\binom{N}{k}`, and since
:math:`\sum_k \binom{N}{k}^3 \ll (2^N)^3` that reaches :math:`N = 16` in minutes
instead of days -- which is what the triangular :math:`J_1`-:math:`J_2` model
needs, because the smallest torus with a non-degenerate next-nearest-neighbour
shell is :math:`4\times4`.

A charge-neutral probe such as :math:`S^z_{\mathbf q}` is block diagonal in the
same sectors, so the Lehmann sum decomposes sector by sector:

.. math::
    I_A(\omega) = \frac1Z \sum_{S}\ \sum_{m,n \in S}
        e^{-\beta E_n}\,|\langle m|A|n\rangle|^2\,
        \delta_\eta\!\big(\omega-(E_m-E_n)\big),

with :math:`Z` summed over all sectors.  Everything runs in one pass, with the
Boltzmann factors shifted by the global ground-state energy (obtained first from
a sparse Lanczos) so nothing overflows.

Scope: spin-1/2 sites whose operators have at most one non-zero per column
(``Id``, ``Sz``, ``Sp``, ``Sm``, ``Sx``, ``Sy``, ``Nup`` all qualify), and terms
acting on at most a handful of sites.
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..parallel import blas_threads

__all__ = ["SectorEDReference"]


def _popcount(a: np.ndarray) -> np.ndarray:
    return np.array([bin(int(x)).count("1") for x in a], dtype=np.int32) \
        if a.size < 1 else _popcount_vec(a)


def _popcount_vec(a: np.ndarray) -> np.ndarray:
    """Vectorised population count for uint32 arrays."""
    x = a.astype(np.uint32)
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = (x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
    return ((x * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.int32)


class SectorEDReference:
    r"""Full spectrum and finite-temperature response, sector by sector.

    Parameters
    ----------
    model : SpinChain
        Any spin-1/2 model whose terms conserve :math:`S^z_{\rm tot}`.
    threads : int
        BLAS threads for the dense per-sector work.  The package pins BLAS to a
        single thread on import because block-sparse tensor contractions issue
        many *small* GEMMs; these are large dense diagonalisations, exactly the
        case where threading pays, so they are run inside a raised limit.
    """

    def __init__(self, model, threads: int = 0, verbose: bool = False):
        self.model = model
        self.N = model.L
        self.verbose = verbose
        self.threads = threads or _cpu_count()
        if any(s.dim != 2 for s in model.sites):
            raise ValueError("SectorEDReference is written for spin-1/2 sites")
        # bit b = 1 means 'up' (index 1 of the site basis), so Sz = b - 1/2
        self.sectors = self._build_sectors()
        self._E0 = None

    # ------------------------------------------------------------------
    def _build_sectors(self):
        states = np.arange(1 << self.N, dtype=np.uint32)
        nup = _popcount_vec(states)
        order = np.argsort(nup, kind="stable")
        nup_sorted = nup[order]
        bounds = np.searchsorted(nup_sorted, np.arange(self.N + 2))
        out = []
        for k in range(self.N + 1):
            out.append(np.ascontiguousarray(order[bounds[k]:bounds[k + 1]]
                                            .astype(np.uint32)))
        return out

    # ------------------------------------------------------------------
    def _term_action(self, ops):
        """Branch a product of single-site operators into (mask, flips, amp) rules.

        Each site contributes either a 'stay' amplitude ``O[b,b]`` or a 'flip'
        amplitude ``O[1-b,b]``; enumerating the branches keeps this general
        without assuming the operators are diagonal or pure flips.
        """
        rules = []
        sites = [j for j, _ in ops]
        mats = [np.asarray(self.model.sites[j].get_dense(name), dtype=complex)
                for j, name in ops]
        for branch in itertools.product((0, 1), repeat=len(ops)):
            # amp_in[b] for input bit b; 0 = stay, 1 = flip
            amps = []
            for m, fl in zip(mats, branch):
                amps.append(np.array([m[0 ^ fl, 0], m[1 ^ fl, 1]], dtype=complex))
            if all(np.all(np.abs(a) < 1e-15) for a in amps):
                continue
            flip_mask = np.uint32(sum((1 << j) for j, fl in zip(sites, branch) if fl))
            rules.append((sites, tuple(branch), amps, flip_mask))
        return rules

    def _build_operator(self, terms, states, index):
        """Assemble a sparse matrix of ``terms`` restricted to one sector."""
        dim = states.shape[0]
        bits = [((states >> np.uint32(j)) & np.uint32(1)).astype(np.intp)
                for j in range(self.N)]
        rows, cols, vals = [], [], []
        for strength, ops in terms:
            if strength == 0:
                continue
            for sites, branch, amps, flip_mask in self._term_action(ops):
                amp = np.full(dim, complex(strength))
                for j, a in zip(sites, amps):
                    amp = amp * a[bits[j]]
                nz = np.nonzero(np.abs(amp) > 1e-15)[0]
                if nz.size == 0:
                    continue
                out = states[nz] ^ flip_mask
                r = index[out]
                keep = r >= 0
                rows.append(r[keep])
                cols.append(nz[keep])
                vals.append(amp[nz][keep])
        if not rows:
            return sp.csr_matrix((dim, dim), dtype=complex)
        M = sp.coo_matrix((np.concatenate(vals),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(dim, dim), dtype=complex).tocsr()
        M.sum_duplicates()
        return M

    def _index_map(self, states):
        idx = np.full(1 << self.N, -1, dtype=np.int64)
        idx[states] = np.arange(states.shape[0])
        return idx

    # ------------------------------------------------------------------
    def ground_state_energy(self) -> float:
        """Lowest eigenvalue over all sectors, from a sparse Lanczos."""
        if self._E0 is not None:
            return self._E0
        best = np.inf
        for k, states in enumerate(self.sectors):
            if states.size == 0:
                continue
            H = self._build_operator(self.model.terms, states,
                                     self._index_map(states))
            if states.size <= 8:
                w = np.linalg.eigvalsh(H.toarray())
                best = min(best, float(w[0]))
            else:
                w = spla.eigsh(H.real if np.abs(H.imag).max() < 1e-12 else H,
                               k=1, which="SA", return_eigenvectors=False,
                               tol=1e-10, maxiter=20000)
                best = min(best, float(np.min(w)))
        self._E0 = best
        return best

    # ------------------------------------------------------------------
    def run(self, betas, coeffs=None, opname: str = "Sz", omegas=None,
            eta: float = 0.25) -> dict:
        r"""One diagonalisation pass; thermodynamics and, optionally, :math:`I_A(\omega)`.

        Several temperatures are handled in the *same* pass, because the
        per-sector ``eigh`` is what costs -- reusing it across ``betas`` is free.

        Returns ``{'betas', 'logZ', 'energy', 'omegas', 'I', 'm0', 'm1'}`` with
        one row per temperature.
        """
        betas = np.atleast_1d(np.asarray(betas, dtype=float))
        E0 = self.ground_state_energy()
        want_spec = coeffs is not None and omegas is not None
        omegas = np.asarray(omegas, dtype=float) if want_spec else np.zeros(0)
        Aterms = ([(complex(c), [(j, opname)]) for j, c in enumerate(coeffs)
                   if abs(c) > 0] if want_spec else [])

        nb = len(betas)
        Zsum = np.zeros(nb)
        Esum = np.zeros(nb)
        I = np.zeros((nb, len(omegas)))
        m0 = np.zeros(nb)
        m1 = np.zeros(nb)
        qfi = np.zeros(nb)
        with blas_threads(self.threads):
            for k, states in enumerate(self.sectors):
                if states.size == 0:
                    continue
                t0 = time.time()
                index = self._index_map(states)
                H = self._build_operator(self.model.terms, states, index)
                Hd = H.toarray()
                if np.abs(Hd.imag).max() < 1e-12:
                    Hd = Hd.real
                E, V = np.linalg.eigh(Hd)
                del Hd, H
                w = np.exp(-betas[:, None] * (E - E0)[None, :])   # (nb, dim)
                Zsum += w.sum(axis=1)
                Esum += (w * E[None, :]).sum(axis=1)
                if self.verbose:
                    print(f"    [ed] n_up={k:2d}  dim={states.size:6d}  "
                          f"E_min={E[0]:+.8f}  ({time.time() - t0:.1f}s)", flush=True)
                if want_spec:
                    A = self._build_operator(Aterms, states, index).toarray()
                    Amn2 = np.abs(V.conj().T @ (A @ V)) ** 2
                    del A
                    dE = E[:, None] - E[None, :]
                    for b in range(nb):
                        wgt = Amn2 * w[b][None, :]
                        m0[b] += float(wgt.sum())
                        m1[b] += float((wgt * dE).sum())
                        thresh = 1e-14 * wgt.max() if wgt.size else 0.0
                        sel = wgt > thresh
                        ww, dd = wgt[sel], dE[sel]
                        for i, om in enumerate(omegas):
                            x = om - dd
                            I[b, i] += float(np.sum(ww * (eta / np.pi)
                                                    / (x * x + eta * eta)))
                        del wgt, ww, dd
                        qfi[b] += _qfi_block(Amn2, w[b])
                    del Amn2, dE
                del V, E, w

        return {"betas": betas, "logZ": np.log(Zsum) - betas * E0,
                "energy": Esum / Zsum, "omegas": omegas,
                "I": I / Zsum[:, None], "m0": m0 / Zsum, "m1": m1 / Zsum,
                "qfi": qfi / Zsum, "E0": E0, "eta": eta}


def _qfi_block(Amn2: np.ndarray, w: np.ndarray, rows: int = 1024) -> float:
    r"""Braunstein-Caves QFI for one symmetry sector, up to the global :math:`Z`.

    .. math::
        F_Q = 2\sum_{nm} \frac{(p_n-p_m)^2}{p_n+p_m}|A_{nm}|^2 ,
        \qquad p_n = w_n / Z ,

    and since :math:`(p_n-p_m)^2/(p_n+p_m) = (w_n-w_m)^2/[Z(w_n+w_m)]`, the
    partition function is a single overall factor: each sector can be summed
    with unnormalised Boltzmann weights and divided by :math:`Z` at the end.
    That matters because :math:`Z` is only known once every sector is done.

    Blocked over rows -- the full ``(dim, dim)`` temporaries would be several
    gigabytes at 16 sites.
    """
    total = 0.0
    n = w.size
    for i in range(0, n, rows):
        wi = w[i:i + rows, None]
        num = (wi - w[None, :]) ** 2
        den = wi + w[None, :]
        np.divide(num, den, out=num, where=den > 0.0)
        num[den <= 0.0] = 0.0
        total += float(np.sum(num * Amn2[i:i + rows]))
    return 2.0 * total


def _cpu_count() -> int:
    import os
    return max(1, (os.cpu_count() or 2))
