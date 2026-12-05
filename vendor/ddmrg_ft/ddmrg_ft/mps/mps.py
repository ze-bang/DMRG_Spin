r"""Matrix product states in mixed-canonical form.

Tensors carry the labels ``['vL', 'p', 'vR']`` with leg directions
``qconj = (+1, +1, -1)``, so that ``vR`` of site :math:`i` is the conjugate of
``vL`` of site :math:`i+1` and the charge rule reads
:math:`c_{vR} = c_{vL} + q_p`.

The state is kept in *mixed canonical form* around an explicit orthogonality
centre: tensors left of ``center`` are left-isometric, tensors right of it are
right-isometric.  This makes norms, expectation values and DMRG-style local
updates exact and cheap.
"""

from __future__ import annotations

import numpy as np

from ..linalg.charges import QTYPE, LegCharge
from ..linalg.symtensor import SymTensor, inner, qr, svd, tensordot, concat_legs

__all__ = ["MPS"]


class MPS:
    """Finite matrix product state.

    Parameters
    ----------
    sites : list of Site
    tensors : list of SymTensor
        Labelled ``['vL', 'p', 'vR']``.
    S : list of ndarray or None
        Singular values on bond ``i`` (left of site ``i``); ``len == L + 1``.
    center : int or None
        Position of the orthogonality centre, or ``None`` if unknown.
    norm : float
        Overall scalar factor kept outside the tensors.
    """

    def __init__(self, sites, tensors, S=None, center=None, norm: float = 1.0):
        self.sites = list(sites)
        self._T = [t.copy(deep=False) for t in tensors]
        self.L = len(self._T)
        self._S = list(S) if S is not None else [None] * (self.L + 1)
        self.center = center
        self.norm = float(norm)
        for t in self._T:
            if t.labels != ["vL", "p", "vR"]:
                t.iset_leg_labels(["vL", "p", "vR"])

    # ------------------------------------------------------------------
    # constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_product_state(cls, sites, vectors, tol: float = 1e-12) -> "MPS":
        """Bond-dimension-one MPS.  Each ``vectors[i]`` must lie in one charge sector."""
        chinfo = sites[0].leg.chinfo
        L = len(sites)
        q_acc = chinfo.make_valid(None)
        tensors, legL = [], LegCharge.from_degeneracies(chinfo, q_acc[None, :], [1], qconj=+1)
        for i, (site, v) in enumerate(zip(sites, vectors)):
            v = np.asarray(v, dtype=float).reshape(-1)
            qf = site.leg.to_qflat()
            nz = np.nonzero(np.abs(v) > tol)[0]
            if len(nz) == 0:
                raise ValueError(f"site {i}: zero vector")
            qs = np.unique(qf[nz], axis=0)
            if len(qs) != 1:
                raise ValueError(f"site {i}: product state spans several charge sectors "
                                 f"({qs.tolist()}); use from_charge_resolved_product_state")
            q_acc = chinfo.make_valid(q_acc + qs[0])
            legR = LegCharge.from_degeneracies(chinfo, q_acc[None, :], [1], qconj=-1)
            dense = v.reshape(1, -1, 1)
            t = SymTensor.from_ndarray(dense, [legL, site.leg, legR], qtotal=None,
                                       labels=["vL", "p", "vR"])
            tensors.append(t)
            legL = legR.conj()
        psi = cls(sites, tensors, center=0)
        psi.canonical_form()
        return psi

    @classmethod
    def from_charge_resolved_product_state(cls, sites, vectors, target_charge,
                                           tol: float = 1e-12) -> "MPS":
        """Project a product state onto a fixed total charge.

        Used to build the *canonical-ensemble* infinite-temperature purification,
        where :math:`|\\Psi_\\infty\\rangle` restricted to fixed magnetisation is
        no longer a product state.
        """
        chinfo = sites[0].leg.chinfo
        L = len(sites)
        target = chinfo.make_valid(target_charge)
        # forward pass: reachable accumulated charges on each bond
        reach = [{tuple(chinfo.make_valid(None).tolist())}]
        site_qs = []
        for i, (site, v) in enumerate(zip(sites, vectors)):
            v = np.asarray(v, dtype=float).reshape(-1)
            qf = site.leg.to_qflat()
            nz = np.nonzero(np.abs(v) > tol)[0]
            qs = {tuple(chinfo.make_valid(qf[k]).tolist()) for k in nz}
            site_qs.append(sorted(qs))
            reach.append({tuple(chinfo.make_valid(np.array(a) + np.array(q)).tolist())
                          for a in reach[-1] for q in qs})
        # backward pass: keep only charges that can still reach the target
        keep = [None] * (L + 1)
        keep[L] = {tuple(target.tolist())} & reach[L]
        if not keep[L]:
            raise ValueError(f"target charge {target.tolist()} unreachable")
        for i in range(L - 1, -1, -1):
            keep[i] = {a for a in reach[i]
                       if any(tuple(chinfo.make_valid(np.array(a) + np.array(q)).tolist())
                              in keep[i + 1] for q in site_qs[i])}
        legs = []
        for i in range(L + 1):
            ch = sorted(keep[i])
            arr = np.array(ch, dtype=QTYPE).reshape(len(ch), chinfo.qnumber)
            legs.append(LegCharge.from_degeneracies(chinfo, arr, [1] * len(ch), qconj=+1))
        tensors = []
        for i, (site, v) in enumerate(zip(sites, vectors)):
            v = np.asarray(v, dtype=float).reshape(-1)
            qf = site.leg.to_qflat()
            legL, legR = legs[i], legs[i + 1].conj()
            dense = np.zeros((legL.ind_len, site.dim, legR.ind_len))
            chL = [tuple(c.tolist()) for c in legL.charges]
            chR = [tuple(c.tolist()) for c in legs[i + 1].charges]
            for a, ca in enumerate(chL):
                for s in range(site.dim):
                    if abs(v[s]) <= tol:
                        continue
                    cb = tuple(chinfo.make_valid(np.array(ca) + qf[s]).tolist())
                    if cb in chR:
                        dense[a, s, chR.index(cb)] = v[s]
            tensors.append(SymTensor.from_ndarray(dense, [legL, site.leg, legR],
                                                  labels=["vL", "p", "vR"]))
        psi = cls(sites, tensors, center=0)
        psi.canonical_form()
        return psi

    # ------------------------------------------------------------------
    # basic accessors
    # ------------------------------------------------------------------
    def copy(self) -> "MPS":
        return MPS(self.sites, [t.copy() for t in self._T],
                   [None if s is None else s.copy() for s in self._S],
                   self.center, self.norm)

    def get_T(self, i: int) -> SymTensor:
        return self._T[i]

    def set_T(self, i: int, t: SymTensor) -> None:
        self._T[i] = t.copy(deep=False)
        if self._T[i].labels != ["vL", "p", "vR"]:
            self._T[i].iset_leg_labels(["vL", "p", "vR"])

    @property
    def chi(self) -> list[int]:
        return [self._T[i].get_leg("vL").ind_len for i in range(self.L)] + \
               [self._T[-1].get_leg("vR").ind_len]

    @property
    def max_chi(self) -> int:
        return max(self.chi)

    @property
    def total_charge(self):
        leg = self._T[-1].get_leg("vR")
        if leg.ind_len != 1:
            return None
        return self.sites[0].leg.chinfo.make_valid(leg.charges[0])

    def __mul__(self, c) -> "MPS":
        """Scale the state.  Real factors go into ``norm``, complex ones into the
        orthogonality centre (``norm`` stays real by construction)."""
        res = self.copy()
        if np.isrealobj(np.asarray(c)):
            res.norm = res.norm * float(np.real(c))
        else:
            i = res.center if res.center is not None else 0
            res._T[i] = res._T[i] * c
        return res

    __rmul__ = __mul__

    def __repr__(self):
        return f"MPS(L={self.L}, chi_max={self.max_chi}, center={self.center}, norm={self.norm:.6g})"

    # ------------------------------------------------------------------
    # canonicalisation
    # ------------------------------------------------------------------
    def _move_right(self, i: int, chi_max=None, cutoff=0.0, use_svd=True):
        """Make site ``i`` left-isometric, pushing the centre to ``i+1``."""
        t = self._T[i]
        m = t.combine_legs([["vL", "p"]])
        if use_svd:
            U, S, V, err, rn = svd(m, chi_max=chi_max, cutoff=cutoff)
            self._S[i + 1] = S / max(np.linalg.norm(S), 1e-300)
            V = V.copy()
            V.iscale_axis(S, 0)
            R = V
        else:
            U, R, err = (*qr(m), 0.0)
        self._T[i] = U.split_legs([0]).iset_leg_labels(["vL", "p", "vR"])
        nxt = tensordot(R, self._T[i + 1], (["vR"], ["vL"]))
        self._T[i + 1] = nxt.iset_leg_labels(["vL", "p", "vR"])
        return err

    def _move_left(self, i: int, chi_max=None, cutoff=0.0, use_svd=True):
        """Make site ``i`` right-isometric, pushing the centre to ``i-1``."""
        t = self._T[i]
        m = t.combine_legs([["p", "vR"]])
        m = m.transpose([1, 0]) if m.labels[0] != "vL" else m
        if use_svd:
            U, S, V, err, rn = svd(m, chi_max=chi_max, cutoff=cutoff)
            self._S[i] = S / max(np.linalg.norm(S), 1e-300)
            U = U.copy()
            U.iscale_axis(S, 1)
            L_ = U
        else:
            Q, R = qr(m.transpose([1, 0]).conj())
            raise NotImplementedError
        self._T[i] = V.split_legs([1]).iset_leg_labels(["vL", "p", "vR"])
        prv = tensordot(self._T[i - 1], L_, (["vR"], ["vL"]))
        self._T[i - 1] = prv.iset_leg_labels(["vL", "p", "vR"])
        return err

    def move_center_to(self, j: int, chi_max=None, cutoff=0.0, use_svd=True) -> float:
        """Shift the orthogonality centre to site ``j``."""
        if self.center is None:
            self.canonical_form(chi_max=chi_max, cutoff=cutoff)
        err = 0.0
        while self.center < j:
            err += self._move_right(self.center, chi_max, cutoff, use_svd)
            self.center += 1
        while self.center > j:
            err += self._move_left(self.center, chi_max, cutoff, use_svd)
            self.center -= 1
        return err

    def canonical_form(self, chi_max=None, cutoff=0.0, normalize: bool = True) -> float:
        """Bring the state into canonical form with the centre at site 0."""
        # sweep right with QR (cheap, exact), then left with SVD (records S)
        for i in range(self.L - 1):
            t = self._T[i]
            m = t.combine_legs([["vL", "p"]])
            Q, R = qr(m)
            self._T[i] = Q.split_legs([0]).iset_leg_labels(["vL", "p", "vR"])
            self._T[i + 1] = tensordot(R, self._T[i + 1], (["vR"], ["vL"])) \
                .iset_leg_labels(["vL", "p", "vR"])
        self.center = self.L - 1
        err = 0.0
        for i in range(self.L - 1, 0, -1):
            err += self._move_left(i, chi_max, cutoff)
            self.center -= 1
        n = self._T[0].norm()
        self._S[0] = np.ones(1)
        self._S[self.L] = np.ones(1)
        if normalize and n > 0:
            self._T[0] = self._T[0] / n
            self.norm *= n
        return err

    def astype_complex(self) -> "MPS":
        """Return a copy with complex tensors (for the complex correction vector)."""
        res = self.copy()
        res._T = [t.astype(np.complex128) for t in res._T]
        return res

    def normalize(self) -> "MPS":
        """Rescale so that ``<psi|psi> == 1`` and ``norm`` absorbs the factor."""
        if self.center is None:
            self.canonical_form()
        n = self._T[self.center].norm()
        if n > 0:
            self._T[self.center] = self._T[self.center] / n
            self.norm *= n
        return self

    # ------------------------------------------------------------------
    # contractions
    # ------------------------------------------------------------------
    def _boundary_L(self, other: "MPS" = None) -> SymTensor:
        other = self if other is None else other
        legb = self._T[0].get_leg("vL")
        legk = other._T[0].get_leg("vL")
        E = SymTensor.from_ndarray(np.ones((legb.ind_len, legk.ind_len)),
                                   [legb, legk.conj()], labels=["a*", "a"])
        return E

    def overlap(self, other: "MPS", include_norm: bool = True) -> complex:
        r"""``<self|other>`` (complex conjugating ``self``)."""
        E = self._boundary_L(other)
        for i in range(self.L):
            E = tensordot(E, other._T[i], (["a"], ["vL"]))
            E = tensordot(self._T[i].conj(), E, (["vL*", "p*"], ["a*", "p"]))
            E.iset_leg_labels(["a*", "a"])
        val = complex(np.sum(E.to_ndarray()))
        if include_norm:
            val *= np.conj(self.norm) * other.norm
        return val

    def norm_full(self) -> float:
        return float(np.sqrt(abs(self.overlap(self))))

    def expectation_value(self, op, i: int) -> complex:
        """Single-site expectation value ``<psi| op_i |psi> / <psi|psi>``."""
        if isinstance(op, str):
            op = self.sites[i].get_op(op)
        self.move_center_to(i)
        t = self._T[i]
        opt = tensordot(op, t, (["p*"], ["p"]))          # p, vL, vR
        val = inner(t, opt.transpose(["vL", "p", "vR"]))
        return val / inner(t, t)

    def entanglement_entropy(self, n: int = 1) -> np.ndarray:
        """Von Neumann (``n=1``) or Renyi-``n`` entropy on every internal bond."""
        if any(s is None for s in self._S[1:self.L]):
            self.canonical_form()
        out = []
        for i in range(1, self.L):
            s = np.asarray(self._S[i], dtype=float)
            p = s ** 2
            p = p[p > 1e-30]
            p = p / p.sum()
            out.append(float(-np.sum(p * np.log(p))) if n == 1
                       else float(np.log(np.sum(p ** n)) / (1 - n)))
        return np.array(out)

    def to_dense(self) -> np.ndarray:
        """Full state vector; only for tiny systems (used in tests/benchmarks)."""
        t = self._T[0].to_ndarray()
        psi = t.reshape(t.shape[1], t.shape[2])
        for i in range(1, self.L):
            w = self._T[i].to_ndarray()
            psi = np.tensordot(psi, w, axes=(psi.ndim - 1, 0)).reshape(-1, w.shape[2])
        return psi.reshape(-1) * self.norm

    # ------------------------------------------------------------------
    # algebra
    # ------------------------------------------------------------------
    def apply_local_op(self, i: int, op, renormalize: bool = False) -> "MPS":
        """Apply a single-site operator in place (state is no longer normalised)."""
        if isinstance(op, str):
            op = self.sites[i].get_op(op)
        self.move_center_to(i)
        t = tensordot(op, self._T[i], (["p*"], ["p"]))
        self._T[i] = t.transpose(["vL", "p", "vR"]).iset_leg_labels(["vL", "p", "vR"])
        if renormalize:
            self.normalize()
        self.center = i
        return self

    def add(self, other: "MPS", a: float = 1.0, b: float = 1.0,
            chi_max=None, cutoff=1e-14) -> "MPS":
        """Direct-sum addition ``a*self + b*other`` followed by compression."""
        L = self.L
        if other.L != L:
            raise ValueError("MPS.add: length mismatch")
        if self.center != 0:
            self.canonical_form()
        if other.center != 0:
            other = other.copy()
            other.canonical_form()
        tensors = []
        for i in range(L):
            t1 = self._T[i] * (a * self.norm if i == 0 else 1.0)
            t2 = other._T[i] * (b * other.norm if i == 0 else 1.0)
            tensors.append(_direct_sum(t1, t2, first=(i == 0), last=(i == L - 1)))
        res = MPS(self.sites, tensors, center=None)
        res.canonical_form(chi_max=chi_max, cutoff=cutoff)
        return res


def _direct_sum(t1: SymTensor, t2: SymTensor, first: bool, last: bool) -> SymTensor:
    """Block-diagonal sum on the virtual legs of two MPS tensors."""
    legp = t1.get_leg("p")
    l1L, l1R = t1.get_leg("vL"), t1.get_leg("vR")
    l2L, l2R = t2.get_leg("vL"), t2.get_leg("vR")
    chinfo = legp.chinfo

    legL = l1L if first else concat_legs(l1L, l2L)
    legR = l1R if last else concat_legs(l1R, l2R)
    res = SymTensor([legL, legp, legR], np.result_type(t1.dtype, t2.dtype),
                    t1.qtotal, ["vL", "p", "vR"])
    blocks, qdata = [], []
    offL = 0 if first else l1L.block_number
    offR = 0 if last else l1R.block_number
    for blk, qi in zip(t1._blocks, t1._qdata):
        blocks.append(blk)
        qdata.append((int(qi[0]), int(qi[1]), int(qi[2])))
    for blk, qi in zip(t2._blocks, t2._qdata):
        blocks.append(blk)
        qdata.append((int(qi[0]) + offL, int(qi[1]), int(qi[2]) + offR))
    if first or last:
        # overlapping qindices must be summed rather than duplicated
        merged: dict[tuple, np.ndarray] = {}
        for blk, key in zip(blocks, qdata):
            if key in merged:
                a, b = merged[key], blk
                if a.shape == b.shape:
                    merged[key] = a + b
                else:  # pad along the non-shared virtual axis
                    sh = tuple(max(x, y) for x, y in zip(a.shape, b.shape))
                    c = np.zeros(sh, dtype=np.result_type(a.dtype, b.dtype))
                    c[tuple(slice(0, s) for s in a.shape)] += a
                    c[tuple(slice(0, s) for s in b.shape)] += b
                    merged[key] = c
            else:
                merged[key] = blk
        blocks, qdata = list(merged.values()), list(merged.keys())
    return res._set_blocks(blocks, qdata)
