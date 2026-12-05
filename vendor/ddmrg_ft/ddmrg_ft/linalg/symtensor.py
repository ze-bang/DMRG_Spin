r"""``SymTensor``: block-sparse tensors with abelian symmetry.

Only blocks allowed by the charge rule

.. math::
    \sum_l \mathrm{qconj}_l \, q_l[i_l] \equiv q_{\mathrm{total}}

are stored.  Contractions are performed by *fusing* legs into
:class:`~ddmrg_ft.linalg.charges.LegPipe`\ s, which turns the contraction into
one dense ``GEMM`` per charge sector -- the sectors are as large as the
symmetry allows, so BLAS stays efficient instead of drowning in tiny blocks.

The public surface deliberately mirrors ``numpy``: :func:`tensordot`,
:func:`svd`, :func:`qr`, :func:`eigh`, ``+``, ``*``, ``.conj()``,
``.transpose()``.
"""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np

from .charges import QTYPE, LegCharge, LegPipe, make_pipe

__all__ = ["SymTensor", "tensordot", "svd", "qr", "eigh", "outer", "inner", "norm", "zeros",
           "diag", "eye_like", "add_trivial_leg", "squeeze_leg", "concat_legs",
           "FlatSpace", "clear_plan_caches", "plan_cache_stats"]


class SymTensor:
    """A tensor block-diagonal with respect to an abelian symmetry.

    Parameters
    ----------
    legs : list of LegCharge
        One per axis.
    dtype : np.dtype
    qtotal : ndarray, optional
        Total charge; defaults to zero.
    labels : list of str or None, optional
        Optional per-axis names (``'vL'``, ``'p'``, ...) used by the MPS layer.
    """

    __slots__ = ("legs", "chinfo", "dtype", "qtotal", "_blocks", "_qdata", "_qdata_sorted",
                 "labels")

    def __init__(self, legs: Sequence[LegCharge], dtype=np.float64, qtotal=None,
                 labels: Sequence[str] | None = None):
        self.legs = list(legs)
        if not self.legs:
            raise ValueError("SymTensor needs at least one leg")
        self.chinfo = self.legs[0].chinfo
        self.dtype = np.dtype(dtype)
        self.qtotal = self.chinfo.make_valid(qtotal)
        self._blocks: list[np.ndarray] = []
        self._qdata = np.zeros((0, len(self.legs)), dtype=np.intp)
        self._qdata_sorted = True
        self.labels = list(labels) if labels is not None else [None] * len(self.legs)

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    @classmethod
    def zeros(cls, legs, dtype=np.float64, qtotal=None, labels=None) -> "SymTensor":
        return cls(legs, dtype, qtotal, labels)

    @classmethod
    def from_ndarray(cls, dense, legs, qtotal=None, labels=None, cutoff=1e-14) -> "SymTensor":
        """Project a dense array onto the symmetric blocks.

        Entries violating the charge rule are silently dropped; pass through
        :meth:`check_dense_consistency` if you want them flagged.
        """
        dense = np.asarray(dense)
        legs = list(legs)
        res = cls(legs, dense.dtype, qtotal, labels)
        blocks, qdata = [], []
        for qi in itertools.product(*[range(l.block_number) for l in legs]):
            if not res._charge_ok(qi):
                continue
            sl = tuple(slice(l.slices[q], l.slices[q + 1]) for l, q in zip(legs, qi))
            blk = dense[sl]
            if blk.size == 0 or np.max(np.abs(blk)) < cutoff:
                continue
            blocks.append(np.ascontiguousarray(blk))
            qdata.append(qi)
        res._set_blocks(blocks, qdata)
        return res

    @classmethod
    def from_func(cls, func, legs, dtype=np.float64, qtotal=None, labels=None,
                  shape_kw=None) -> "SymTensor":
        """Fill every allowed block with ``func(shape)`` (e.g. ``np.random.standard_normal``)."""
        res = cls(legs, dtype, qtotal, labels)
        blocks, qdata = [], []
        for qi in itertools.product(*[range(l.block_number) for l in legs]):
            if not res._charge_ok(qi):
                continue
            shape = tuple(int(l.block_sizes[q]) for l, q in zip(legs, qi))
            if 0 in shape:
                continue
            blk = func(shape) if shape_kw is None else func(**{shape_kw: shape})
            blocks.append(np.asarray(blk, dtype=dtype))
            qdata.append(qi)
        res._set_blocks(blocks, qdata)
        return res

    def _charge_ok(self, qi) -> bool:
        if self.chinfo.qnumber == 0:
            return True
        q = np.zeros(self.chinfo.qnumber, dtype=QTYPE)
        for l, i in zip(self.legs, qi):
            q += l.qconj * l.charges[i]
        return bool(np.all(self.chinfo.make_valid(q) == self.qtotal))

    def _set_blocks(self, blocks, qdata):
        self._blocks = list(blocks)
        n = len(self._blocks)
        self._qdata = (np.array(qdata, dtype=np.intp).reshape(n, self.rank) if n
                       else np.zeros((0, self.rank), dtype=np.intp))
        self._qdata_sorted = False
        if n:
            self.dtype = np.result_type(*[b.dtype for b in self._blocks])
        return self

    # ------------------------------------------------------------------
    # basic properties
    # ------------------------------------------------------------------
    @property
    def rank(self) -> int:
        return len(self.legs)

    @property
    def shape(self) -> tuple:
        return tuple(l.ind_len for l in self.legs)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape)) if self.rank else 1

    @property
    def stored_blocks(self) -> int:
        return len(self._blocks)

    @property
    def stored_size(self) -> int:
        return int(sum(b.size for b in self._blocks))

    @property
    def sparsity(self) -> float:
        return self.stored_size / max(self.size, 1)

    def copy(self, deep: bool = True) -> "SymTensor":
        res = SymTensor(self.legs, self.dtype, self.qtotal, self.labels)
        res._blocks = [b.copy() for b in self._blocks] if deep else list(self._blocks)
        res._qdata = self._qdata.copy()
        res._qdata_sorted = self._qdata_sorted
        return res

    def astype(self, dtype) -> "SymTensor":
        res = self.copy(deep=False)
        res.dtype = np.dtype(dtype)
        res._blocks = [np.asarray(b, dtype=dtype) for b in self._blocks]
        return res

    # -- labels ---------------------------------------------------------
    def iset_leg_labels(self, labels) -> "SymTensor":
        labels = list(labels)
        if len(labels) != self.rank:
            raise ValueError(f"got {len(labels)} labels for rank {self.rank}")
        self.labels = labels
        return self

    def set_leg_labels(self, labels) -> "SymTensor":
        return self.copy(deep=False).iset_leg_labels(labels)

    def get_leg_index(self, label) -> int:
        if isinstance(label, (int, np.integer)):
            return int(label) % self.rank
        try:
            return self.labels.index(label)
        except ValueError:
            raise KeyError(f"no leg labelled {label!r}; have {self.labels}") from None

    def get_leg_indices(self, labels) -> list[int]:
        return [self.get_leg_index(l) for l in labels]

    def get_leg(self, label) -> LegCharge:
        return self.legs[self.get_leg_index(label)]

    def replace_label(self, old, new) -> "SymTensor":
        res = self.copy(deep=False)
        res.labels = list(self.labels)
        res.labels[self.get_leg_index(old)] = new
        return res

    def replace_labels(self, olds, news) -> "SymTensor":
        res = self.copy(deep=False)
        res.labels = list(self.labels)
        for o, n in zip(olds, news):
            res.labels[self.get_leg_index(o)] = n
        return res

    # ------------------------------------------------------------------
    # dense conversion
    # ------------------------------------------------------------------
    def to_ndarray(self) -> np.ndarray:
        out = np.zeros(self.shape, dtype=self.dtype)
        for blk, qi in zip(self._blocks, self._qdata):
            sl = tuple(slice(l.slices[q], l.slices[q + 1]) for l, q in zip(self.legs, qi))
            out[sl] = blk
        return out

    # ------------------------------------------------------------------
    # element-wise algebra
    # ------------------------------------------------------------------
    def _block_dict(self) -> dict:
        return {tuple(qi): i for i, qi in enumerate(self._qdata)}

    def __add__(self, other):
        return self._add(other, 1.0)

    def __sub__(self, other):
        return self._add(other, -1.0)

    def _add(self, other: "SymTensor", factor) -> "SymTensor":
        if not isinstance(other, SymTensor):
            return NotImplemented
        if self.rank != other.rank:
            raise ValueError("rank mismatch in tensor addition")
        if not np.array_equal(self.qtotal, other.qtotal):
            raise ValueError(f"qtotal mismatch: {self.qtotal} vs {other.qtotal}")
        for a, b in zip(self.legs, other.legs):
            a.test_equal(b)
        dtype = np.result_type(self.dtype, other.dtype, np.asarray(factor).dtype)
        res = SymTensor(self.legs, dtype, self.qtotal, self.labels)
        blocks = [b.astype(dtype, copy=True) for b in self._blocks]
        qdata = [tuple(q) for q in self._qdata]
        index = {q: i for i, q in enumerate(qdata)}
        for blk, qi in zip(other._blocks, other._qdata):
            key = tuple(qi)
            j = index.get(key)
            if j is None:
                index[key] = len(blocks)
                qdata.append(key)
                blocks.append(factor * blk.astype(dtype))
            else:
                blocks[j] = blocks[j] + factor * blk
        return res._set_blocks(blocks, qdata)

    def iadd_prefactor_other(self, prefactor, other: "SymTensor") -> "SymTensor":
        """In-place ``self += prefactor * other`` (legs must match)."""
        res = self._add(other, prefactor)
        self._blocks, self._qdata, self.dtype = res._blocks, res._qdata, res.dtype
        self._qdata_sorted = False
        return self

    def __mul__(self, factor):
        if isinstance(factor, SymTensor):
            return NotImplemented
        res = self.copy(deep=False)
        res.dtype = np.result_type(self.dtype, np.asarray(factor).dtype)
        res._blocks = [factor * b for b in self._blocks]
        return res

    __rmul__ = __mul__

    def __truediv__(self, factor):
        return self.__mul__(1.0 / factor)

    def __neg__(self):
        return self.__mul__(-1.0)

    def iscale(self, factor) -> "SymTensor":
        self._blocks = [b * factor for b in self._blocks]
        self.dtype = np.result_type(self.dtype, np.asarray(factor).dtype)
        return self

    def conj(self, complex_conj: bool = True) -> "SymTensor":
        """Conjugate: flip all leg directions, negate ``qtotal``, conjugate data."""
        res = SymTensor([l.conj() for l in self.legs], self.dtype,
                        self.chinfo.make_valid(-self.qtotal),
                        [_conj_label(l) for l in self.labels])
        res._blocks = [b.conj() for b in self._blocks] if complex_conj else list(self._blocks)
        res._qdata = self._qdata.copy()
        res._qdata_sorted = self._qdata_sorted
        return res

    def norm(self, ord=2) -> float:
        if not self._blocks:
            return 0.0
        if ord == 2:
            return float(np.sqrt(sum(float(np.vdot(b, b).real) for b in self._blocks)))
        if ord == np.inf:
            return float(max(np.max(np.abs(b)) for b in self._blocks))
        raise NotImplementedError(f"norm order {ord}")

    def inormalize(self) -> "SymTensor":
        n = self.norm()
        if n > 0:
            self.iscale(1.0 / n)
        return self

    def max_abs(self) -> float:
        return float(max((np.max(np.abs(b)) for b in self._blocks), default=0.0))

    def is_zero(self, tol=1e-14) -> bool:
        return self.max_abs() <= tol

    def drop_small_blocks(self, tol=1e-14) -> "SymTensor":
        keep = [i for i, b in enumerate(self._blocks) if np.max(np.abs(b)) > tol]
        return self._set_blocks([self._blocks[i] for i in keep], [self._qdata[i] for i in keep])

    # ------------------------------------------------------------------
    # transpose / combine / split
    # ------------------------------------------------------------------
    def transpose(self, perm=None) -> "SymTensor":
        if perm is None:
            perm = list(reversed(range(self.rank)))
        perm = [self.get_leg_index(p) for p in perm]
        if perm == list(range(self.rank)):
            return self.copy(deep=False)
        res = SymTensor([self.legs[p] for p in perm], self.dtype, self.qtotal,
                        [self.labels[p] for p in perm])
        res._blocks = [np.ascontiguousarray(b.transpose(perm)) for b in self._blocks]
        res._qdata = self._qdata[:, perm].copy()
        res._qdata_sorted = False
        return res

    def itranspose(self, perm=None) -> "SymTensor":
        res = self.transpose(perm)
        self.legs, self.labels = res.legs, res.labels
        self._blocks, self._qdata, self._qdata_sorted = res._blocks, res._qdata, False
        return self

    def combine_legs(self, combine, pipes=None, qconj=None, new_labels=None,
                     force_order: bool = False) -> "SymTensor":
        """Fuse groups of legs into :class:`LegPipe`\\ s.

        Parameters
        ----------
        combine : list of list of (int or str)
            Groups of axes to fuse.  A group is placed at the position of its
            first (smallest) axis; ungrouped axes keep their relative order.
        pipes : list of LegPipe or None
            Reuse precomputed pipes (must match the legs).
        qconj : list of {+1,-1} or None
            Direction of each new pipe; default ``+1``.

        The index bookkeeping is memoised (see :func:`_combine_plan`): DMRG
        repeats the *same* fusion thousands of times while only the block data
        changes, so the plan is computed once and replayed.
        """
        groups = [tuple(self.get_leg_index(a) for a in g) for g in combine]
        flat = [a for g in groups for a in g]
        if len(set(flat)) != len(flat):
            raise ValueError("combine_legs: axes must be distinct")
        if qconj is None:
            qconj = [1] * len(groups)
        if pipes is None:
            pipes = [make_pipe([self.legs[a] for a in g], qconj=qc)
                     for g, qc in zip(groups, qconj)]

        if force_order and len(flat) != self.rank:
            raise ValueError("force_order requires the groups to cover every axis")
        plan = _combine_plan(tuple(l.hash_key() for l in self.legs), tuple(groups),
                             tuple(p.hash_key() for p in pipes), self._qdata,
                             self.legs, pipes, force_order)

        labels = list(plan.labels_from(self.labels))
        if new_labels is not None:
            labels = list(new_labels)
        res = SymTensor(plan.new_legs, self.dtype, self.qtotal, labels)

        blocks = self._blocks
        if blocks and plan.flat_idx is not None and all(b.flags.c_contiguous
                                                        for b in blocks):
            # fast path: one concatenate + one scatter for the whole tensor
            src = (blocks[0].reshape(-1) if len(blocks) == 1
                   else np.concatenate([b.reshape(-1) for b in blocks]))
            buf = np.zeros(plan.total, dtype=self.dtype)
            buf[plan.flat_idx] = src
            out = [buf[o:o + n].reshape(sh) for o, n, sh in plan.out_layout]
        else:
            out = [np.zeros(sh, dtype=self.dtype) for sh in plan.out_shapes]
            perm, need_t = plan.perm, plan.need_transpose
            dest, slices, sub_shapes = plan.dest, plan.slices, plan.sub_shapes
            for i, blk in enumerate(blocks):
                b = blk.transpose(perm) if need_t else blk
                out[dest[i]][slices[i]] += b.reshape(sub_shapes[i])
        return res._set_blocks(out, plan.out_keys)

    def split_legs(self, axes=None) -> "SymTensor":
        """Undo :meth:`combine_legs` on the given axes (default: all pipes)."""
        if axes is None:
            axes = tuple(a for a in range(self.rank) if isinstance(self.legs[a], LegPipe))
        else:
            axes = tuple(sorted(self.get_leg_index(a) for a in axes))
            for a in axes:
                if not isinstance(self.legs[a], LegPipe):
                    raise ValueError(f"axis {a} is not a LegPipe")
        if not axes:
            return self.copy(deep=False)

        plan = _split_plan(tuple(l.hash_key() for l in self.legs), axes,
                           self._qdata, self.legs)
        res = SymTensor(plan.new_legs, self.dtype, self.qtotal,
                        plan.labels_from(self.labels))
        blocks = self._blocks
        if blocks and plan.flat_idx is not None and all(b.flags.c_contiguous
                                                        for b in blocks):
            src = (blocks[0].reshape(-1) if len(blocks) == 1
                   else np.concatenate([b.reshape(-1) for b in blocks]))
            buf = src[plan.flat_idx]
            out = [buf[o:o + n].reshape(sh) for o, n, sh in plan.out_layout]
        else:
            out = [np.ascontiguousarray(blocks[src][sl]).reshape(shape)
                   for src, sl, shape in plan.moves]
        return res._set_blocks(out, plan.out_keys)

    # ------------------------------------------------------------------
    # misc
    # ------------------------------------------------------------------
    def iscale_axis(self, s, axis=0) -> "SymTensor":
        """Multiply along ``axis`` by the flat vector ``s``."""
        axis = self.get_leg_index(axis)
        leg = self.legs[axis]
        s = np.asarray(s)
        for i, (blk, qi) in enumerate(zip(self._blocks, self._qdata)):
            q = int(qi[axis])
            sub = s[leg.slices[q]:leg.slices[q + 1]]
            shape = [1] * self.rank
            shape[axis] = len(sub)
            self._blocks[i] = blk * sub.reshape(shape)
        self.dtype = np.result_type(self.dtype, s.dtype)
        return self

    def gauge_total_charge(self, axis, new_qtotal=None) -> "SymTensor":
        """Shift charge between ``qtotal`` and one leg (used to keep MPS tensors tidy)."""
        axis = self.get_leg_index(axis)
        new_qtotal = self.chinfo.make_valid(new_qtotal)
        leg = self.legs[axis]
        shift = self.chinfo.make_valid(leg.qconj * (self.qtotal - new_qtotal))
        new_leg = LegCharge(self.chinfo, leg.slices,
                            self.chinfo.make_valid(leg.charges + shift), leg.qconj)
        res = SymTensor(list(self.legs), self.dtype, new_qtotal, self.labels)
        res.legs[axis] = new_leg
        res._blocks = list(self._blocks)
        res._qdata = self._qdata.copy()
        return res

    def __repr__(self) -> str:
        return (f"SymTensor(shape={self.shape}, labels={self.labels}, "
                f"qtotal={self.qtotal.tolist()}, blocks={self.stored_blocks}, "
                f"dtype={self.dtype})")


def _conj_label(lbl):
    if lbl is None:
        return None
    return lbl[:-1] if lbl.endswith("*") else lbl + "*"


def _split_label(base, n):
    if base is None or not (base.startswith("(") and base.endswith(")")):
        return [None] * n
    parts = base[1:-1].split(".")
    return parts if len(parts) == n else [None] * n


# ======================================================================
# module-level operations
# ======================================================================
def zeros(legs, dtype=np.float64, qtotal=None, labels=None) -> SymTensor:
    return SymTensor(legs, dtype, qtotal, labels)


def norm(a: SymTensor) -> float:
    return a.norm()


def inner(a: SymTensor, b: SymTensor, do_conj: bool = True) -> complex:
    """``<a|b>`` for tensors with identical leg structure (full contraction)."""
    if a.rank != b.rank:
        raise ValueError("rank mismatch in inner")
    res = 0.0
    index = b._block_dict()
    for blk, qi in zip(a._blocks, a._qdata):
        j = index.get(tuple(qi))
        if j is None:
            continue
        res += np.vdot(blk, b._blocks[j]) if do_conj else np.sum(blk * b._blocks[j])
    return res


def outer(a: SymTensor, b: SymTensor) -> SymTensor:
    """Tensor (outer) product; legs of ``a`` come first."""
    res = SymTensor(a.legs + b.legs, np.result_type(a.dtype, b.dtype),
                    a.chinfo.make_valid(a.qtotal + b.qtotal), a.labels + b.labels)
    blocks, qdata = [], []
    for ba, qa in zip(a._blocks, a._qdata):
        for bb, qb in zip(b._blocks, b._qdata):
            blocks.append(np.multiply.outer(ba, bb))
            qdata.append(tuple(qa) + tuple(qb))
    return res._set_blocks(blocks, qdata)


def tensordot(a: SymTensor, b: SymTensor, axes=2) -> SymTensor:
    """Contract ``a`` and ``b`` over the given axes (numpy-like signature).

    ``axes`` may be an integer (contract the last ``n`` of ``a`` with the first
    ``n`` of ``b``), or a pair of axis lists (integers or leg labels).
    """
    if isinstance(axes, (int, np.integer)):
        n = int(axes)
        ax_a = list(range(a.rank - n, a.rank))
        ax_b = list(range(n))
    else:
        ax_a, ax_b = axes
        if isinstance(ax_a, (int, np.integer, str)):
            ax_a = [ax_a]
        if isinstance(ax_b, (int, np.integer, str)):
            ax_b = [ax_b]
        ax_a = a.get_leg_indices(ax_a)
        ax_b = b.get_leg_indices(ax_b)
    if len(ax_a) != len(ax_b):
        raise ValueError("tensordot: axes lists have different lengths")
    for i, j in zip(ax_a, ax_b):
        a.legs[i].test_contractible(b.legs[j])

    keep_a = [i for i in range(a.rank) if i not in ax_a]
    keep_b = [j for j in range(b.rank) if j not in ax_b]

    if not ax_a:
        return outer(a, b)

    dtype = np.result_type(a.dtype, b.dtype)

    # -- pure inner product: nothing left over -> scalar-like rank-0 not supported,
    #    return a 1x1 tensor is awkward; handle by returning python scalar
    if not keep_a and not keep_b:
        at = a.transpose(ax_a)
        bt = b.transpose(ax_b)
        return inner(at.conj(), bt, do_conj=False)

    # a fully-contracted side gets a dummy leg so the matrix form always exists
    squeeze_a = squeeze_b = False
    if not keep_a:
        a = add_trivial_leg(a, 0)
        ax_a = [i + 1 for i in ax_a]
        keep_a = [0]
        squeeze_a = True
    if not keep_b:
        b = add_trivial_leg(b, b.rank)
        keep_b = [b.rank - 1]
        squeeze_b = True

    pipe_a_cont = make_pipe([a.legs[i] for i in ax_a], qconj=+1)
    pipe_b_cont = make_pipe([b.legs[j] for j in ax_b], qconj=-1)

    a2 = _to_matrix(a, keep_a, ax_a, col_pipe=pipe_a_cont)
    b2 = _to_matrix(b, ax_b, keep_b, row_pipe=pipe_b_cont)

    # block-sparse matmul: charge rule makes the contracted qindex a unique key
    a_by_c = {int(qi[1]): (int(qi[0]), blk) for blk, qi in zip(a2._blocks, a2._qdata)}
    b_by_c = {int(qi[0]): (int(qi[1]), blk) for blk, qi in zip(b2._blocks, b2._qdata)}

    out_legs = [a2.legs[0], b2.legs[1]]
    res2 = SymTensor(out_legs, dtype, a.chinfo.make_valid(a.qtotal + b.qtotal),
                     [a2.labels[0], b2.labels[1]])
    acc: dict[tuple, np.ndarray] = {}
    for c, (ra, blk_a) in a_by_c.items():
        hit = b_by_c.get(c)
        if hit is None:
            continue
        cb, blk_b = hit
        prod = np.dot(blk_a.astype(dtype, copy=False), blk_b.astype(dtype, copy=False))
        key = (ra, cb)
        if key in acc:
            acc[key] += prod
        else:
            acc[key] = prod
    res2._set_blocks(list(acc.values()), list(acc.keys()))

    res = res2.split_legs([0, 1])
    res.labels = [a.labels[i] for i in keep_a] + [b.labels[j] for j in keep_b]
    if squeeze_b:
        res = squeeze_leg(res, res.rank - 1)
    if squeeze_a:
        res = squeeze_leg(res, 0)
    return res


def _to_matrix(t: SymTensor, rows, cols, row_pipe=None, col_pipe=None) -> SymTensor:
    """Reshape ``t`` into a rank-2 ``SymTensor`` with legs ``[fused(rows), fused(cols)]``."""
    if not rows or not cols:
        raise ValueError("_to_matrix needs non-empty row and column groups")
    if row_pipe is None:
        row_pipe = make_pipe([t.legs[a] for a in rows], qconj=+1)
    if col_pipe is None:
        col_pipe = make_pipe([t.legs[a] for a in cols], qconj=+1)
    # `force_order` fuses straight into [rows | cols] order, so the transpose
    # happens once inside combine_legs instead of twice.
    return t.combine_legs([list(rows), list(cols)], pipes=[row_pipe, col_pipe],
                          force_order=True)


def add_trivial_leg(t: SymTensor, pos: int = 0, label=None, qconj: int = 1) -> SymTensor:
    """Insert a length-1, charge-0 leg at position ``pos``."""
    leg = LegCharge.from_trivial(t.chinfo, 1, qconj=qconj)
    legs = list(t.legs)
    legs.insert(pos, leg)
    labels = list(t.labels)
    labels.insert(pos, label)
    res = SymTensor(legs, t.dtype, t.qtotal, labels)
    blocks = [np.expand_dims(b, pos) for b in t._blocks]
    qdata = [tuple(q[:pos]) + (0,) + tuple(q[pos:]) for q in t._qdata]
    return res._set_blocks(blocks, qdata)


def squeeze_leg(t: SymTensor, pos: int = 0) -> SymTensor:
    """Remove a length-1 leg (inverse of :func:`add_trivial_leg`)."""
    if t.legs[pos].ind_len != 1:
        raise ValueError("squeeze_leg: leg is not of length 1")
    legs = [l for i, l in enumerate(t.legs) if i != pos]
    labels = [l for i, l in enumerate(t.labels) if i != pos]
    shift = t.legs[pos].qconj * t.legs[pos].charges[0]
    res = SymTensor(legs, t.dtype, t.chinfo.make_valid(t.qtotal - shift), labels)
    blocks = [np.squeeze(b, axis=pos) for b in t._blocks]
    qdata = [tuple(q[:pos]) + tuple(q[pos + 1:]) for q in t._qdata]
    return res._set_blocks(blocks, qdata)


def svd(a: SymTensor, cutoff: float = 0.0, chi_max: int | None = None,
        svd_min: float = 0.0, inner_labels=("vR", "vL"), normalize_to: float | None = None):
    """Block-wise SVD of a rank-2 ``SymTensor``.

    Returns
    -------
    U, S, Vh : SymTensor, ndarray, SymTensor
        ``a ~ U @ diag(S) @ Vh``.  ``S`` is a flat vector ordered like the new
        inner leg.
    err : float
        Sum of discarded squared singular values (relative to the total).
    renorm : float
        Norm of the kept part (before optional renormalisation).
    """
    if a.rank != 2:
        raise ValueError("svd expects a rank-2 SymTensor (combine_legs first)")
    Us, Ss, Vs, qis = [], [], [], []
    for blk, qi in zip(a._blocks, a._qdata):
        try:
            u, s, vh = np.linalg.svd(blk, full_matrices=False)
        except np.linalg.LinAlgError:
            u, s, vh = np.linalg.svd(blk + 1e-14 * np.max(np.abs(blk)) *
                                     np.random.standard_normal(blk.shape), full_matrices=False)
        Us.append(u)
        Ss.append(s)
        Vs.append(vh)
        qis.append((int(qi[0]), int(qi[1])))

    if not Ss:
        raise ValueError("svd of an empty tensor")
    all_s = np.concatenate(Ss)
    total = float(np.sum(all_s ** 2))
    keep_counts = _truncate(Ss, total, cutoff, chi_max, svd_min)

    new_charges, new_degs, blocks_u, blocks_v, qd_u, qd_v, s_out = [], [], [], [], [], [], []
    kept_sq = 0.0
    k_new = 0
    for idx, ((r, c), u, s, vh, keep) in enumerate(zip(qis, Us, Ss, Vs, keep_counts)):
        if keep == 0:
            continue
        blocks_u.append(np.ascontiguousarray(u[:, :keep]))
        blocks_v.append(np.ascontiguousarray(vh[:keep, :]))
        s_out.append(s[:keep])
        kept_sq += float(np.sum(s[:keep] ** 2))
        ch = a.chinfo.make_valid(-a.legs[0].qconj * a.legs[0].charges[r])
        new_charges.append(ch)
        new_degs.append(keep)
        qd_u.append((r, k_new))
        qd_v.append((k_new, c))
        k_new += 1

    leg_new = LegCharge.from_degeneracies(a.chinfo, np.array(new_charges, dtype=QTYPE).reshape(
        len(new_charges), a.chinfo.qnumber), new_degs, qconj=+1)
    U = SymTensor([a.legs[0], leg_new], a.dtype, None, [a.labels[0], inner_labels[0]])
    U._set_blocks(blocks_u, qd_u)
    V = SymTensor([leg_new.conj(), a.legs[1]], a.dtype, a.qtotal, [inner_labels[1], a.labels[1]])
    V._set_blocks(blocks_v, qd_v)
    S = np.concatenate(s_out) if s_out else np.zeros(0)

    err = max(total - kept_sq, 0.0) / max(total, 1e-300)
    renorm = float(np.sqrt(kept_sq))
    if normalize_to is not None and renorm > 0:
        S = S * (normalize_to / renorm)
    return U, S, V, err, renorm


def _truncate(Ss, total, cutoff, chi_max, svd_min):
    """Decide how many singular values to keep in each block."""
    flat = np.concatenate(Ss) if Ss else np.zeros(0)
    if flat.size == 0:
        return [0] * len(Ss)
    order = np.argsort(flat)[::-1]
    sorted_s = flat[order]
    n = len(sorted_s)
    keep_mask = np.ones(n, dtype=bool)
    if svd_min > 0:
        keep_mask &= sorted_s >= svd_min
    if cutoff > 0:
        # discard the smallest values whose cumulative weight stays below `cutoff`
        tail = np.cumsum((sorted_s ** 2)[::-1])[::-1]
        keep_mask &= tail > cutoff * max(total, 1e-300)
    n_keep = int(np.sum(keep_mask))
    if chi_max is not None:
        n_keep = min(n_keep, int(chi_max))
    n_keep = max(n_keep, 1)
    thresh_idx = order[:n_keep]
    counts, off = [], 0
    for s in Ss:
        sel = thresh_idx[(thresh_idx >= off) & (thresh_idx < off + len(s))] - off
        counts.append(int(np.max(sel) + 1) if len(sel) else 0)
        off += len(s)
    return counts


def qr(a: SymTensor, mode: str = "reduced", inner_labels=("vR", "vL"), pos_diag_r: bool = True):
    """Block-wise QR of a rank-2 ``SymTensor``."""
    if a.rank != 2:
        raise ValueError("qr expects a rank-2 SymTensor")
    new_charges, new_degs, bq, br, qdq, qdr = [], [], [], [], [], []
    k_new = 0
    for blk, qi in zip(a._blocks, a._qdata):
        q, r = np.linalg.qr(blk, mode="reduced")
        if pos_diag_r:
            d = np.diagonal(r).copy()
            d[np.abs(d) < 1e-300] = 1.0
            phase = d / np.abs(d)
            q = q * phase[np.newaxis, :]
            r = r * (phase.conj())[:, np.newaxis]
        k = q.shape[1]
        if k == 0:
            continue
        bq.append(np.ascontiguousarray(q))
        br.append(np.ascontiguousarray(r))
        row = int(qi[0])
        new_charges.append(a.chinfo.make_valid(-a.legs[0].qconj * a.legs[0].charges[row]))
        new_degs.append(k)
        qdq.append((row, k_new))
        qdr.append((k_new, int(qi[1])))
        k_new += 1
    leg_new = LegCharge.from_degeneracies(a.chinfo, np.array(new_charges, dtype=QTYPE).reshape(
        len(new_charges), a.chinfo.qnumber), new_degs, qconj=+1)
    Q = SymTensor([a.legs[0], leg_new], a.dtype, None, [a.labels[0], inner_labels[0]])
    Q._set_blocks(bq, qdq)
    R = SymTensor([leg_new.conj(), a.legs[1]], a.dtype, a.qtotal, [inner_labels[1], a.labels[1]])
    R._set_blocks(br, qdr)
    return Q, R


def eigh(a: SymTensor, sort: str | None = None):
    """Block-wise Hermitian eigendecomposition of a rank-2 charge-neutral tensor."""
    if a.rank != 2:
        raise ValueError("eigh expects a rank-2 SymTensor")
    if np.any(a.qtotal != 0):
        raise ValueError("eigh requires qtotal == 0")
    leg = a.legs[0]
    if not leg.is_bunched():
        raise ValueError("eigh requires a bunched leg (sort/bunch it first): repeated charges "
                         "on different qindices make the matrix non-block-diagonal")
    W = np.zeros(leg.ind_len, dtype=np.float64)
    V = SymTensor([leg, a.legs[1]], a.dtype, None, list(a.labels))
    blocks, qdata = [], []
    for blk, qi in zip(a._blocks, a._qdata):
        w, v = np.linalg.eigh(blk)
        r = int(qi[0])
        W[leg.slices[r]:leg.slices[r + 1]] = w
        blocks.append(np.ascontiguousarray(v))
        qdata.append((r, int(qi[1])))
    V._set_blocks(blocks, qdata)
    return W, V


def diag(s, leg: LegCharge, dtype=np.float64, labels=None) -> SymTensor:
    """Diagonal tensor with legs ``[leg, leg.conj()]`` and flat diagonal ``s``."""
    s = np.asarray(s)
    res = SymTensor([leg, leg.conj()], np.result_type(dtype, s.dtype), None, labels)
    blocks, qdata = [], []
    for q in range(leg.block_number):
        sub = s[leg.slices[q]:leg.slices[q + 1]]
        if sub.size == 0:
            continue
        blocks.append(np.diag(sub).astype(res.dtype))
        qdata.append((q, q))
    return res._set_blocks(blocks, qdata)


def eye_like(leg: LegCharge, dtype=np.float64, labels=None) -> SymTensor:
    return diag(np.ones(leg.ind_len), leg, dtype, labels)


def concat_legs(la: LegCharge, lb: LegCharge) -> LegCharge:
    """Concatenate two legs into one, respecting a possible ``qconj`` mismatch.

    ``svd``/``qr`` hand back bonds with ``qconj = +1`` on the right, whereas
    hand-built MPS/MPO bonds use ``qconj = -1`` there.  Both describe the same
    physical leg, so a direct sum must re-express ``lb``'s charges in ``la``'s
    convention rather than blindly concatenating them.
    """
    chinfo = la.chinfo
    sign = la.qconj * lb.qconj
    charges = np.concatenate([la.charges, chinfo.make_valid(sign * lb.charges)], axis=0)
    sizes = np.concatenate([la.block_sizes, lb.block_sizes])
    return LegCharge.from_degeneracies(chinfo, charges, sizes, la.qconj)


# ======================================================================
# memoised index plans for combine_legs / split_legs
# ======================================================================
class _CombinePlan:
    __slots__ = ("new_legs", "perm", "need_transpose", "dest", "slices", "sub_shapes",
                 "out_keys", "out_shapes", "_label_src", "flat_idx", "out_layout", "total")

    def labels_from(self, labels):
        out = []
        for kind, idx in self._label_src:
            if kind == "s":
                out.append(labels[idx])
            else:
                out.append("(" + ".".join(str(labels[a]) for a in idx) + ")")
        return out


class _SplitPlan:
    __slots__ = ("new_legs", "moves", "out_keys", "_label_src", "flat_idx", "out_layout",
                 "total")

    def labels_from(self, labels):
        out = []
        for kind, idx in self._label_src:
            if kind == "s":
                out.append(labels[idx])
            else:
                out.extend(_split_label(labels[idx[0]], idx[1]))
        return out


_COMBINE_CACHE: dict = {}
_SPLIT_CACHE: dict = {}
_PLAN_CACHE_MAX = 2048
# The flat scatter/gather maps are the size of the tensor, so the cache has to be
# bounded by *memory*, not entry count.  DMRG at fixed chi reuses a handful of
# plans, but TDVP changes the bond dimensions every step and would otherwise
# accumulate one index map per shape it ever sees.
_PLAN_CACHE_BYTES_MAX = 512 * 1024 * 1024
_plan_cache_bytes = 0


def _plan_cache_admit(nbytes: int) -> None:
    """Account for a new plan, flushing the caches if the budget is exceeded."""
    global _plan_cache_bytes
    if _plan_cache_bytes + nbytes > _PLAN_CACHE_BYTES_MAX:
        clear_plan_caches()
    _plan_cache_bytes += nbytes


def plan_cache_stats() -> dict:
    return {"combine": len(_COMBINE_CACHE), "split": len(_SPLIT_CACHE),
            "bytes": _plan_cache_bytes}


def _combine_plan(leg_keys, groups, pipe_keys, qdata, legs, pipes,
                  force_order: bool = False) -> _CombinePlan:
    key = (leg_keys, groups, pipe_keys, qdata.tobytes(), qdata.shape, force_order)
    plan = _COMBINE_CACHE.get(key)
    if plan is not None:
        return plan
    if len(_COMBINE_CACHE) >= _PLAN_CACHE_MAX:
        _COMBINE_CACHE.clear()

    rank = len(legs)
    flat = {a for g in groups for a in g}
    singles = [a for a in range(rank) if a not in flat]
    if force_order:
        items = [(k, "g", k) for k in range(len(groups))]
    else:
        items = sorted([(min(g), "g", k) for k, g in enumerate(groups)]
                       + [(a, "s", a) for a in singles])

    new_legs, perm, kinds, label_src = [], [], [], []
    for _, kind, idx in items:
        if kind == "g":
            new_legs.append(pipes[idx])
            perm.extend(groups[idx])
            kinds.append((1, idx))
            label_src.append(("g", groups[idx]))
        else:
            new_legs.append(legs[idx])
            perm.append(idx)
            kinds.append((0, idx))
            label_src.append(("s", idx))

    nb = qdata.shape[0]
    out_sizes = [np.asarray(l.block_sizes) for l in new_legs]
    # vectorised key / slice / shape computation over all stored blocks
    cols, begs, ends = [], [], []
    for isg, idx in kinds:
        if isg:
            rows = pipes[idx].q_map[pipes[idx].map_incoming_qind(qdata[:, groups[idx]])] \
                if nb else np.zeros((0, 3 + len(groups[idx])), dtype=np.intp)
            begs.append(rows[:, 0])
            ends.append(rows[:, 1])
            cols.append(rows[:, 2])
        else:
            col = qdata[:, idx]
            cols.append(col)
            begs.append(None)
            ends.append(None)
    keymat = np.stack(cols, axis=1) if nb else np.zeros((0, len(kinds)), dtype=np.intp)

    out_keys, out_shapes, index = [], [], {}
    dest = np.empty(nb, dtype=np.intp)
    slices, sub_shapes = [], []
    for i in range(nb):
        k = tuple(int(x) for x in keymat[i])
        j = index.get(k)
        if j is None:
            j = len(out_keys)
            index[k] = j
            out_keys.append(k)
            out_shapes.append(tuple(int(out_sizes[ax][k[ax]]) for ax in range(len(kinds))))
        dest[i] = j
        sl, sh = [], []
        for ax in range(len(kinds)):
            if begs[ax] is None:
                sl.append(slice(None))
                sh.append(int(out_sizes[ax][k[ax]]))
            else:
                b, e = int(begs[ax][i]), int(ends[ax][i])
                sl.append(slice(b, e))
                sh.append(e - b)
        slices.append(tuple(sl))
        sub_shapes.append(tuple(sh))

    plan = _CombinePlan()
    plan.new_legs = new_legs
    plan.perm = tuple(perm)
    plan.need_transpose = plan.perm != tuple(range(rank))
    plan.dest = dest
    plan.slices = slices
    plan.sub_shapes = sub_shapes
    plan.out_keys = out_keys
    plan.out_shapes = out_shapes
    plan._label_src = label_src
    _build_flat_scatter(plan, legs, qdata, plan.perm)
    _plan_cache_admit(plan.flat_idx.nbytes if plan.flat_idx is not None else 0)
    _COMBINE_CACHE[key] = plan
    return plan


def _split_plan(leg_keys, axes, qdata, legs) -> _SplitPlan:
    key = (leg_keys, axes, qdata.tobytes(), qdata.shape)
    plan = _SPLIT_CACHE.get(key)
    if plan is not None:
        return plan
    if len(_SPLIT_CACHE) >= _PLAN_CACHE_MAX:
        _SPLIT_CACHE.clear()

    rank = len(legs)
    axset = set(axes)
    new_legs, label_src = [], []
    for a in range(rank):
        if a in axset:
            pipe = legs[a]
            new_legs.extend(pipe.legs)
            label_src.append(("g", (a, pipe.nlegs)))
        else:
            new_legs.append(legs[a])
            label_src.append(("s", a))

    pipes = [legs[a] if a in axset else None for a in range(rank)]
    sub_sizes = [[np.asarray(l.block_sizes) for l in pipes[a].legs] if a in axset else None
                 for a in range(rank)]
    qmaps = [pipes[a].q_map if a in axset else None for a in range(rank)]
    qslices = [pipes[a].q_map_slices if a in axset else None for a in range(rank)]

    moves, out_keys = [], []
    for bi in range(qdata.shape[0]):
        qi = qdata[bi]
        rowsets = []
        for a in axes:
            pq = qi[a]
            rowsets.append(qmaps[a][qslices[a][pq]:qslices[a][pq + 1]])
        for combo in itertools.product(*rowsets):
            k, sl, shape = [], [], []
            ci = 0
            for a in range(rank):
                if pipes[a] is None:
                    k.append(int(qi[a]))
                    sl.append(slice(None))
                    shape.append(int(legs[a].block_sizes[qi[a]]))
                else:
                    row = combo[ci]
                    ci += 1
                    sl.append(slice(int(row[0]), int(row[1])))
                    ss = sub_sizes[a]
                    for j in range(pipes[a].nlegs):
                        q = int(row[3 + j])
                        k.append(q)
                        shape.append(int(ss[j][q]))
            if 0 in shape:
                continue
            moves.append((bi, tuple(sl), tuple(shape)))
            out_keys.append(tuple(k))

    plan = _SplitPlan()
    plan.new_legs = new_legs
    plan.moves = moves
    plan.out_keys = out_keys
    plan._label_src = label_src
    _build_flat_gather(plan, legs, qdata)
    _plan_cache_admit(plan.flat_idx.nbytes if plan.flat_idx is not None else 0)
    _SPLIT_CACHE[key] = plan
    return plan


def clear_plan_caches() -> None:
    """Drop the memoised combine/split plans (call if memory is tight)."""
    global _plan_cache_bytes
    _COMBINE_CACHE.clear()
    _SPLIT_CACHE.clear()
    _plan_cache_bytes = 0


_FLAT_PLAN_MAX_ELEMENTS = 8_000_000


def _layout(shapes):
    """``[(offset, size, shape)]`` and the total size of a concatenated buffer."""
    out, off = [], 0
    for sh in shapes:
        n = int(np.prod(sh)) if sh else 1
        out.append((off, n, tuple(sh)))
        off += n
    return out, off


def _build_flat_scatter(plan: "_CombinePlan", legs, qdata, perm) -> None:
    r"""Precompute ``buf[flat_idx] = concat(block.ravel())`` for :meth:`combine_legs`.

    Turns one Python-level operation *per block* into two vectorised passes over
    the whole tensor.  The map folds in the transpose, so the source blocks are
    read in their stored C order.
    """
    plan.flat_idx = None
    plan.out_layout, plan.total = _layout(plan.out_shapes)
    if plan.total > _FLAT_PLAN_MAX_ELEMENTS:
        return
    nb = qdata.shape[0]
    src_sizes = [int(np.prod(sh)) if sh else 1 for sh in plan.sub_shapes]
    if sum(src_sizes) > _FLAT_PLAN_MAX_ELEMENTS:
        return
    dtype = np.int32 if plan.total < 2 ** 31 else np.int64
    pos = np.arange(plan.total, dtype=dtype)
    dest_views = [pos[o:o + n].reshape(sh) for o, n, sh in plan.out_layout]
    inv = np.argsort(np.asarray(perm))
    rank = len(legs)
    pieces = []
    for i in range(nb):
        # destination positions of this block, shaped like the *transposed* block ...
        D = np.ascontiguousarray(dest_views[plan.dest[i]][plan.slices[i]])
        T = tuple(int(legs[perm[a]].block_sizes[qdata[i, perm[a]]]) for a in range(rank))
        # ... then re-ordered back to the block's stored (untransposed) C order
        pieces.append(np.ascontiguousarray(D.reshape(T).transpose(inv)).reshape(-1))
    plan.flat_idx = (np.concatenate(pieces) if pieces
                     else np.zeros(0, dtype=dtype))


def _build_flat_gather(plan: "_SplitPlan", legs, qdata) -> None:
    """Precompute ``concat(out_blocks) = src[flat_idx]`` for :meth:`split_legs`."""
    plan.flat_idx = None
    shapes = [m[2] for m in plan.moves]
    plan.out_layout, plan.total = _layout(shapes)
    src_shapes = [tuple(int(legs[a].block_sizes[qdata[b, a]]) for a in range(len(legs)))
                  for b in range(qdata.shape[0])]
    src_layout, src_total = _layout(src_shapes)
    if max(plan.total, src_total) > _FLAT_PLAN_MAX_ELEMENTS:
        return
    dtype = np.int32 if src_total < 2 ** 31 else np.int64
    pos = np.arange(src_total, dtype=dtype)
    views = [pos[o:o + n].reshape(sh) for o, n, sh in src_layout]
    pieces = [np.ascontiguousarray(views[src][sl]).reshape(-1)
              for src, sl, _ in plan.moves]
    plan.flat_idx = np.concatenate(pieces) if pieces else np.zeros(0, dtype=dtype)


# ======================================================================
# flat (dense-vector) view of a fixed symmetry sector
# ======================================================================
class FlatSpace:
    """A fixed enumeration of every symmetry-allowed block of a tensor shape.

    Krylov methods spend most of their time on vector arithmetic -- inner
    products, ``axpy``, reorthogonalisation -- which is pure BLAS on a dense
    vector but a Python loop over blocks on a :class:`SymTensor`.  ``FlatSpace``
    freezes the block layout of one symmetry sector so those operations can run
    on plain ``numpy`` arrays, with the tensor structure restored only around
    the matrix-vector product.

    Blocks that happen to be zero are still given slots, so the layout does not
    change as vectors are generated.
    """

    __slots__ = ("legs", "qtotal", "labels", "keys", "shapes", "offsets", "size",
                 "_index", "chinfo")

    def __init__(self, legs, qtotal, labels=None):
        self.legs = list(legs)
        self.chinfo = self.legs[0].chinfo
        self.qtotal = self.chinfo.make_valid(qtotal)
        self.labels = list(labels) if labels is not None else [None] * len(self.legs)
        keys, shapes, offsets, off = [], [], [], 0
        ranges = [range(l.block_number) for l in self.legs]
        for qi in itertools.product(*ranges):
            if self.chinfo.qnumber:
                q = np.zeros(self.chinfo.qnumber, dtype=QTYPE)
                for l, i in zip(self.legs, qi):
                    q += l.qconj * l.charges[i]
                if np.any(self.chinfo.make_valid(q) != self.qtotal):
                    continue
            shape = tuple(int(l.block_sizes[i]) for l, i in zip(self.legs, qi))
            n = int(np.prod(shape)) if shape else 1
            if n == 0:
                continue
            keys.append(qi)
            shapes.append(shape)
            offsets.append(off)
            off += n
        self.keys = keys
        self.shapes = shapes
        self.offsets = offsets
        self.size = off
        self._index = {k: i for i, k in enumerate(keys)}

    @classmethod
    def of(cls, t: SymTensor) -> "FlatSpace":
        return cls(t.legs, t.qtotal, t.labels)

    def to_flat(self, t: SymTensor, out=None) -> np.ndarray:
        if out is None:
            out = np.zeros(self.size, dtype=t.dtype)
        else:
            out[:] = 0
        for blk, qi in zip(t._blocks, t._qdata):
            j = self._index.get(tuple(int(x) for x in qi))
            if j is None:                                   # pragma: no cover
                raise KeyError("block outside the flat space (wrong sector?)")
            o = self.offsets[j]
            out[o:o + blk.size] = blk.reshape(-1)
        return out

    def from_flat(self, flat: np.ndarray) -> SymTensor:
        """Rebuild a :class:`SymTensor`, keeping *every* slot -- including the
        currently-zero ones.

        Emitting a constant block pattern is what lets the memoised contraction
        plans stay valid across Krylov iterations; dropping zero blocks would
        change ``qdata`` at every step and invalidate the cache.
        """
        res = SymTensor(self.legs, flat.dtype, self.qtotal, self.labels)
        blocks = [np.ascontiguousarray(flat[o:o + int(np.prod(sh))]).reshape(sh)
                  for o, sh in zip(self.offsets, self.shapes)]
        return res._set_blocks(blocks, list(self.keys))
