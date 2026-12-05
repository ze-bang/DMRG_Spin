r"""Abelian charge bookkeeping for block-sparse symmetric tensors.

This module implements the three objects every abelian-symmetric tensor
library needs:

``ChargeInfo``
    The symmetry group itself, as a product :math:`U(1)^{n} \times
    \prod_i \mathbb{Z}_{N_i}`.  A charge is an integer vector; ``mod[i] == 1``
    flags a :math:`U(1)` factor (no wrapping), ``mod[i] == N > 1`` a
    :math:`\mathbb{Z}_N` factor (charges reduced to ``[0, N)``).

``LegCharge``
    One tensor leg: a partition of ``0..ind_len`` into *charge blocks*, plus a
    direction ``qconj = +1/-1`` saying whether the leg contributes ``+q`` or
    ``-q`` to the total charge of a tensor.

``LegPipe``
    Several legs fused into one, together with the index map needed to
    reshape block data back and forth.  Fusing is what turns a rank-3
    contraction into a small number of *large* ``GEMM`` calls instead of many
    tiny ones, and it is the single most important ingredient for making a
    symmetric-tensor code fast.

Charge rule
-----------
A tensor ``T`` with legs :math:`l = 0 \dots r-1` stores a block at
qindices :math:`(i_0, \dots, i_{r-1})` only if

.. math::
    \sum_l \mathrm{qconj}_l \, q_l[i_l] \equiv q_{\mathrm{total}}
    \pmod{\mathrm{mod}} .

Everything else in the package rests on that one identity.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

__all__ = ["ChargeInfo", "LegCharge", "LegPipe", "make_pipe", "clear_pipe_cache"]

QTYPE = np.int64


class ChargeInfo:
    """Description of the abelian symmetry group :math:`U(1)^n \\times \\prod \\mathbb{Z}_{N_i}`.

    Parameters
    ----------
    mod : sequence of int
        One entry per conserved charge.  ``1`` means :math:`U(1)`;
        ``N > 1`` means :math:`\\mathbb{Z}_N`.
    names : sequence of str, optional
        Human-readable labels, used only for error messages and ``repr``.
    """

    def __init__(self, mod: Sequence[int] = (), names: Sequence[str] | None = None):
        self.mod = np.asarray(mod, dtype=QTYPE).reshape(-1)
        if np.any(self.mod < 1):
            raise ValueError("ChargeInfo.mod entries must be >= 1")
        self.qnumber = int(self.mod.shape[0])
        if names is None:
            names = [f"q{i}" for i in range(self.qnumber)]
        self.names = [str(n) for n in names]
        if len(self.names) != self.qnumber:
            raise ValueError("len(names) != qnumber")
        self._wrap = self.mod > 1
        self._any_wrap = bool(np.any(self._wrap))

    # -- constructors -----------------------------------------------------
    @classmethod
    def trivial(cls) -> "ChargeInfo":
        """The group with no conserved charge (dense tensors)."""
        return cls([], [])

    @classmethod
    def add(cls, chinfos: Iterable["ChargeInfo"]) -> "ChargeInfo":
        """Direct product of several ``ChargeInfo`` objects."""
        chinfos = list(chinfos)
        mod = np.concatenate([c.mod for c in chinfos]) if chinfos else np.zeros(0, QTYPE)
        names: list[str] = []
        for c in chinfos:
            names.extend(c.names)
        return cls(mod, names)

    # -- charge arithmetic ------------------------------------------------
    def make_valid(self, charges=None) -> np.ndarray:
        """Bring ``charges`` into the canonical representative range."""
        if charges is None:
            return np.zeros(self.qnumber, dtype=QTYPE)
        q = np.array(charges, dtype=QTYPE)
        if q.shape[-1] != self.qnumber:
            raise ValueError(f"charge has last dim {q.shape[-1]}, expected {self.qnumber}")
        if self._any_wrap:
            q[..., self._wrap] = np.mod(q[..., self._wrap], self.mod[self._wrap])
        return q

    def check_valid(self, charges) -> bool:
        q = np.asarray(charges, dtype=QTYPE)
        if not self._any_wrap:
            return True
        sub = q[..., self._wrap]
        return bool(np.all((0 <= sub) & (sub < self.mod[self._wrap])))

    def __eq__(self, other) -> bool:
        return isinstance(other, ChargeInfo) and np.array_equal(self.mod, other.mod)

    def __ne__(self, other) -> bool:
        return not self.__eq__(other)

    def __hash__(self):
        return hash(self.mod.tobytes())

    def __repr__(self) -> str:
        return f"ChargeInfo({self.mod.tolist()}, {self.names})"


class LegCharge:
    """A single tensor leg, split into contiguous blocks of equal charge.

    Attributes
    ----------
    slices : ndarray, shape (block_number + 1,)
        ``slices[b]:slices[b+1]`` are the indices belonging to block ``b``.
    charges : ndarray, shape (block_number, qnumber)
        The (already valid) charge of each block.
    qconj : {+1, -1}
        Direction of the leg.
    """

    __slots__ = ("chinfo", "slices", "charges", "qconj", "_sorted", "_bunched",
                 "_block_sizes", "_key")

    def __init__(self, chinfo: ChargeInfo, slices, charges, qconj: int = 1):
        self.chinfo = chinfo
        self.slices = np.asarray(slices, dtype=np.intp).reshape(-1)
        self.charges = np.asarray(charges, dtype=QTYPE).reshape(len(self.slices) - 1, chinfo.qnumber)
        if qconj not in (1, -1):
            raise ValueError("qconj must be +1 or -1")
        self.qconj = int(qconj)
        self._sorted = None
        self._bunched = None
        self._block_sizes = None
        self._key = None

    # -- constructors -----------------------------------------------------
    @classmethod
    def from_qflat(cls, chinfo: ChargeInfo, qflat, qconj: int = 1) -> "LegCharge":
        """Build from a per-index list of charges (consecutive equal charges are bunched)."""
        qflat = np.asarray(qflat, dtype=QTYPE)
        if chinfo.qnumber == 0:
            n = qflat.shape[0] if qflat.ndim >= 1 else 0
            return cls(chinfo, [0, n], np.zeros((1, 0), QTYPE) if n else np.zeros((0, 0), QTYPE),
                       qconj)
        qflat = chinfo.make_valid(qflat.reshape(-1, chinfo.qnumber))
        n = qflat.shape[0]
        if n == 0:
            return cls(chinfo, [0], np.zeros((0, chinfo.qnumber), QTYPE), qconj)
        if chinfo.qnumber == 0:
            return cls(chinfo, [0, n], np.zeros((1, 0), QTYPE), qconj)
        diff = np.any(qflat[1:] != qflat[:-1], axis=1)
        cuts = np.nonzero(diff)[0] + 1
        slices = np.concatenate([[0], cuts, [n]])
        charges = qflat[slices[:-1]]
        return cls(chinfo, slices, charges, qconj)

    @classmethod
    def from_degeneracies(cls, chinfo: ChargeInfo, charges, degeneracies, qconj: int = 1) -> "LegCharge":
        """Build directly from a list of ``(charge, degeneracy)`` pairs."""
        charges = np.asarray(charges, dtype=QTYPE)
        if chinfo.qnumber == 0:
            charges = np.zeros((len(np.atleast_1d(degeneracies)), 0), QTYPE)
        else:
            charges = chinfo.make_valid(charges.reshape(-1, chinfo.qnumber))
        degeneracies = np.asarray(degeneracies, dtype=np.intp).reshape(-1)
        slices = np.concatenate([[0], np.cumsum(degeneracies)])
        return cls(chinfo, slices, charges, qconj)

    @classmethod
    def from_trivial(cls, chinfo: ChargeInfo, ind_len: int, qconj: int = 1) -> "LegCharge":
        """A leg carrying zero charge on all ``ind_len`` indices."""
        return cls(chinfo, [0, ind_len], np.zeros((1, chinfo.qnumber), QTYPE), qconj)

    # -- basic properties -------------------------------------------------
    @property
    def ind_len(self) -> int:
        return int(self.slices[-1])

    @property
    def block_number(self) -> int:
        return int(self.charges.shape[0])

    @property
    def block_sizes(self) -> np.ndarray:
        """Degeneracy of each charge block (cached: this is a very hot path)."""
        if self._block_sizes is None:
            self._block_sizes = np.diff(self.slices)
        return self._block_sizes

    def hash_key(self):
        """Hashable fingerprint identifying this leg (used to memoise LegPipes)."""
        if self._key is None:
            self._key = (self.chinfo.mod.tobytes(), self.slices.tobytes(),
                         self.charges.tobytes(), self.qconj)
        return self._key

    def get_charge(self, qindex: int) -> np.ndarray:
        """Signed charge contribution ``qconj * charges[qindex]`` (valid representative)."""
        return self.chinfo.make_valid(self.qconj * self.charges[qindex])

    def to_qflat(self) -> np.ndarray:
        return np.repeat(self.charges, self.block_sizes, axis=0)

    def conj(self) -> "LegCharge":
        """The conjugate leg: same charge blocks, opposite direction."""
        res = LegCharge(self.chinfo, self.slices, self.charges, -self.qconj)
        res._sorted, res._bunched = self._sorted, self._bunched
        res._block_sizes = self._block_sizes
        return res

    def flip_charges_qconj(self) -> "LegCharge":
        """Same physical leg, expressed with ``-charges`` and ``-qconj``.

        This leaves the signed charge ``qconj * charges`` invariant, so the
        leg describes the same index set; only the internal convention flips.
        """
        return LegCharge(self.chinfo, self.slices, self.chinfo.make_valid(-self.charges), -self.qconj)

    # -- sorting / bunching -----------------------------------------------
    def is_sorted(self) -> bool:
        if self._sorted is None:
            if self.chinfo.qnumber == 0 or self.block_number <= 1:
                self._sorted = True
            else:
                c = self.charges
                keys = tuple(c[:, i] for i in reversed(range(c.shape[1])))
                self._sorted = bool(np.array_equal(np.lexsort(keys), np.arange(len(c))))
        return self._sorted

    def is_bunched(self) -> bool:
        if self._bunched is None:
            c = self.charges
            self._bunched = bool(len(c) <= 1 or np.all(np.any(c[1:] != c[:-1], axis=1)))
        return self._bunched

    def sort(self, bunch: bool = True):
        """Return ``(perm, sorted_leg)`` with charge blocks in lexicographic order.

        ``perm`` is the permutation of *qindices* (not of flat indices).
        """
        c = self.charges
        if self.chinfo.qnumber == 0:
            perm = np.arange(self.block_number)
        else:
            keys = tuple(c[:, i] for i in reversed(range(c.shape[1])))
            perm = np.lexsort(keys)
        leg = LegCharge.from_degeneracies(self.chinfo, c[perm], self.block_sizes[perm], self.qconj)
        if bunch:
            idx, leg = leg.bunch()
            return perm, leg
        return perm, leg

    def bunch(self):
        """Merge adjacent blocks with equal charge.  Returns ``(idx, leg)``."""
        c = self.charges
        if self.block_number == 0:
            return np.zeros(0, np.intp), self
        if self.chinfo.qnumber == 0:
            keep = np.array([0])
        else:
            keep = np.concatenate([[0], np.nonzero(np.any(c[1:] != c[:-1], axis=1))[0] + 1])
        slices = np.concatenate([self.slices[keep], [self.ind_len]])
        return keep, LegCharge(self.chinfo, slices, c[keep], self.qconj)

    def perm_flat_from_perm_qind(self, perm_qind) -> np.ndarray:
        """Flat-index permutation corresponding to a permutation of qindices."""
        return np.concatenate([np.arange(self.slices[q], self.slices[q + 1]) for q in perm_qind]) \
            if self.block_number else np.zeros(0, np.intp)

    # -- contraction checks ------------------------------------------------
    def test_contractible(self, other: "LegCharge") -> None:
        """Raise unless ``self`` can be contracted with ``other``."""
        if self.chinfo != other.chinfo:
            raise ValueError("incompatible ChargeInfo")
        if self.qconj != -other.qconj:
            raise ValueError("legs have equal qconj: contract a leg with its conjugate")
        if not np.array_equal(self.slices, other.slices) or not np.array_equal(self.charges, other.charges):
            raise ValueError("legs have different charge structure and cannot be contracted")

    def test_equal(self, other: "LegCharge") -> None:
        if self.chinfo != other.chinfo or self.qconj != other.qconj:
            raise ValueError("legs differ in chinfo/qconj")
        if not np.array_equal(self.slices, other.slices) or not np.array_equal(self.charges, other.charges):
            raise ValueError("legs differ in charge structure")

    def __eq__(self, other) -> bool:
        return (isinstance(other, LegCharge) and self.chinfo == other.chinfo
                and self.qconj == other.qconj and np.array_equal(self.slices, other.slices)
                and np.array_equal(self.charges, other.charges))

    def __ne__(self, other):
        return not self.__eq__(other)

    def __repr__(self) -> str:
        return (f"LegCharge(ind_len={self.ind_len}, blocks={self.block_number}, "
                f"qconj={self.qconj:+d})")


class LegPipe(LegCharge):
    """Several legs fused into a single leg.

    The fused index runs over all combinations of the sub-leg qindices, sorted
    and bunched by *total* charge.  ``q_map`` records where each combination
    landed, which is what ``combine_legs`` / ``split_legs`` need.

    Layout convention: within one combination, the sub-indices are laid out in
    C order (last sub-leg fastest).  That is exactly what ``ndarray.reshape``
    produces, so no data permutation is needed inside a block.

    Attributes
    ----------
    legs : tuple of LegCharge
        The fused legs, in order.
    q_map : ndarray, shape (ncomb, 3 + nlegs)
        Row ``r`` is ``[beg, end, pipe_qindex, qi_0, ..., qi_{nlegs-1}]`` where
        ``beg:end`` is the slice *inside* block ``pipe_qindex``.
    """

    __slots__ = ("legs", "nlegs", "q_map", "q_map_slices", "_grid_to_row", "_block_shape",
                 "_conj_cache")

    def __init__(self, legs: Sequence[LegCharge], qconj: int = 1):
        legs = tuple(legs)
        if len(legs) == 0:
            raise ValueError("LegPipe needs at least one leg")
        chinfo = legs[0].chinfo
        for l in legs:
            if l.chinfo != chinfo:
                raise ValueError("all fused legs must share a ChargeInfo")
        self.legs = legs
        self.nlegs = len(legs)

        nblocks = np.array([l.block_number for l in legs], dtype=np.intp)
        ncomb = int(np.prod(nblocks)) if self.nlegs else 1
        # grid[:, r] = qindices of combination r, C order (last leg fastest)
        grid = np.indices(tuple(nblocks)).reshape(self.nlegs, -1).T.copy()  # (ncomb, nlegs)

        # total charge and degeneracy of each combination
        q = np.zeros((ncomb, chinfo.qnumber), dtype=QTYPE)
        deg = np.ones(ncomb, dtype=np.intp)
        for i, l in enumerate(legs):
            q += l.qconj * l.charges[grid[:, i]]
            deg *= l.block_sizes[grid[:, i]]
        q = chinfo.make_valid(qconj * q)

        # sort combinations by charge (stable, so C order is preserved within a charge)
        if chinfo.qnumber == 0:
            perm = np.arange(ncomb)
        else:
            perm = np.lexsort(tuple(q[:, i] for i in reversed(range(chinfo.qnumber))))
        qs, degs, grids = q[perm], deg[perm], grid[perm]

        # bunch equal charges into pipe blocks
        if ncomb == 0:
            starts = np.zeros(0, np.intp)
        elif chinfo.qnumber == 0:
            starts = np.array([0], dtype=np.intp)
        else:
            starts = np.concatenate([[0], np.nonzero(np.any(qs[1:] != qs[:-1], axis=1))[0] + 1])
        pipe_qi = np.zeros(ncomb, dtype=np.intp)
        pipe_qi[starts] = 1
        pipe_qi = np.cumsum(pipe_qi) - 1

        # offset of each combination inside its pipe block
        cum = np.cumsum(degs)
        block_start = np.concatenate([[0], cum])[starts]          # global start of each block
        beg = np.concatenate([[0], cum[:-1]]) - block_start[pipe_qi]
        end = beg + degs

        block_charges = qs[starts]
        block_sizes = np.add.reduceat(degs, starts) if ncomb else np.zeros(0, np.intp)

        LegCharge.__init__(self, chinfo, np.concatenate([[0], np.cumsum(block_sizes)]),
                           block_charges, qconj)
        self._block_sizes = np.asarray(block_sizes, dtype=np.intp)
        self._bunched = True

        self._conj_cache = None
        self.q_map = np.column_stack([beg, end, pipe_qi, grids]).astype(np.intp)
        # rows of q_map are grouped by pipe_qindex; record the group boundaries
        self.q_map_slices = np.concatenate([starts, [ncomb]]).astype(np.intp)
        # reverse lookup: flat C-order grid index -> row in q_map
        strides = np.concatenate([np.cumprod(nblocks[::-1])[::-1][1:], [1]]).astype(np.intp)
        flat = grids @ strides
        self._grid_to_row = np.empty(ncomb, dtype=np.intp)
        self._grid_to_row[flat] = np.arange(ncomb)
        self._block_shape = strides

    def hash_key(self):
        """Fingerprint that distinguishes a pipe from a plain leg with the same charges.

        Without this, ``make_pipe`` could hand back a cached pipe whose sub-legs
        differ, and ``split_legs`` would then restore the wrong leg structure.
        """
        if self._key is None:
            self._key = ("pipe", tuple(l.hash_key() for l in self.legs), self.qconj)
        return self._key

    def map_incoming_qind(self, qindices) -> np.ndarray:
        """``qindices`` (..., nlegs) -> rows of ``q_map``."""
        qindices = np.asarray(qindices, dtype=np.intp).reshape(-1, self.nlegs)
        return self._grid_to_row[qindices @ self._block_shape]

    def conj(self) -> "LegPipe":
        """Conjugate pipe: every sub-leg conjugated and the pipe direction flipped."""
        if self._conj_cache is not None:
            return self._conj_cache
        res = LegPipe.__new__(LegPipe)
        LegCharge.__init__(res, self.chinfo, self.slices, self.charges, -self.qconj)
        res._conj_cache = None
        res.legs = tuple(l.conj() for l in self.legs)
        res.nlegs = self.nlegs
        res.q_map = self.q_map
        res.q_map_slices = self.q_map_slices
        res._grid_to_row = self._grid_to_row
        res._block_shape = self._block_shape
        res._block_sizes = self._block_sizes
        res._key = None
        res._conj_cache = self
        self._conj_cache = res
        return res

    def as_leg_charge(self) -> LegCharge:
        """Drop the fusion information, keeping only the charge structure."""
        return LegCharge(self.chinfo, self.slices, self.charges, self.qconj)

    def __repr__(self) -> str:
        return (f"LegPipe({self.nlegs} legs, ind_len={self.ind_len}, "
                f"blocks={self.block_number}, qconj={self.qconj:+d})")


# ----------------------------------------------------------------------
# memoised pipe construction
# ----------------------------------------------------------------------
_PIPE_CACHE: dict = {}
_PIPE_CACHE_MAX = 4096


def make_pipe(legs, qconj: int = 1) -> LegPipe:
    """Cached :class:`LegPipe` construction.

    The same fusions recur thousands of times during a DMRG sweep (the charge
    structure of the bonds is fixed between truncations), so memoising them
    removes most of the Python overhead from :func:`tensordot`.
    """
    key = (tuple(l.hash_key() for l in legs), qconj)
    pipe = _PIPE_CACHE.get(key)
    if pipe is None:
        if len(_PIPE_CACHE) >= _PIPE_CACHE_MAX:
            _PIPE_CACHE.clear()
        pipe = LegPipe(legs, qconj)
        _PIPE_CACHE[key] = pipe
    return pipe


def clear_pipe_cache() -> None:
    _PIPE_CACHE.clear()
