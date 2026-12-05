r"""Matrix product operators, their algebra, and DMRG environments.

Tensors carry labels ``['wL', 'p', 'p*', 'wR']`` with directions
``qconj = (+1, +1, -1, -1)``.  The charge rule

.. math::  c_{wR} = c_{wL} + q(\hat O)

means the virtual MPO index literally tracks the charge injected so far, which
is why a symmetric MPO needs no extra bookkeeping.

:class:`MPOGraph` turns a plain list of Hamiltonian terms into an MPO through a
finite-state machine.  States are keyed by the *future* of a term -- the ops
still to be applied, measured relative to the current bond, together with the
charge accumulated so far -- so distinct terms that continue identically share
a state.  For a nearest-neighbour XXZ chain this yields the optimal
:math:`D = 5` automatically.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..linalg.charges import QTYPE, LegCharge, LegPipe, make_pipe
from ..linalg.symtensor import SymTensor, qr, svd, tensordot, concat_legs
from .mps import MPS

__all__ = ["MPO", "MPOGraph", "MPOEnvironment", "identity_mpo", "TwoSiteEffH", "OneSiteEffH", "OverlapEnvironment", "variational_compress",
           "split_two_site", "mpo_add", "mpo_multiply"]


class MPO:
    """Finite matrix product operator with trivial (dimension one) boundaries."""

    def __init__(self, sites, Ws, name: str = ""):
        self.sites = list(sites)
        self._W = [w.copy(deep=False) for w in Ws]
        for w in self._W:
            if w.labels != ["wL", "p", "p*", "wR"]:
                w.iset_leg_labels(["wL", "p", "p*", "wR"])
        self.L = len(self._W)
        self.name = name

    # ------------------------------------------------------------------
    def __repr__(self):
        return f"MPO({self.name!r}, L={self.L}, D={self.bond_dims})"

    @property
    def chinfo(self):
        return self.sites[0].leg.chinfo

    @property
    def total_charge(self):
        """Net charge the operator injects (zero for a Hamiltonian)."""
        leg = self._W[-1].get_leg("wR")
        return self.chinfo.make_valid(-leg.qconj * leg.charges[0])

    @property
    def bond_dims(self) -> list[int]:
        return [self._W[0].get_leg("wL").ind_len] + \
               [w.get_leg("wR").ind_len for w in self._W]

    @property
    def max_bond(self) -> int:
        return max(self.bond_dims)

    def get_W(self, i: int) -> SymTensor:
        return self._W[i]

    def copy(self) -> "MPO":
        return MPO(self.sites, [w.copy() for w in self._W], self.name)

    # ------------------------------------------------------------------
    # algebra
    # ------------------------------------------------------------------
    def __mul__(self, c) -> "MPO":
        Ws = [w.copy(deep=False) for w in self._W]
        Ws[0] = Ws[0] * c
        return MPO(self.sites, Ws, f"{c}*{self.name}")

    __rmul__ = __mul__

    def __add__(self, other: "MPO") -> "MPO":
        return mpo_add(self, other)

    def __sub__(self, other: "MPO") -> "MPO":
        return mpo_add(self, other * (-1.0))

    def __matmul__(self, other):
        if isinstance(other, MPO):
            return mpo_multiply(self, other)
        return NotImplemented

    # ------------------------------------------------------------------
    def expectation_value(self, psi: MPS, normalize: bool = True) -> complex:
        """``<psi|W|psi>`` (divided by ``<psi|psi>`` if ``normalize``)."""
        env = MPOEnvironment(psi, self, psi)
        val = env.full_contraction()
        if normalize:
            val = val / psi.overlap(psi, include_norm=False)
        else:
            val = val * abs(psi.norm) ** 2
        return val

    def compress(self, tol: float = 1e-13, chi_max=None) -> "MPO":
        r"""Remove linear dependencies from the MPO bond spaces (in place).

        Operator products such as :math:`\mathcal L^2` come out with bond
        dimension :math:`D^2`, but their true MPO rank is much smaller.  One
        QR sweep followed by one SVD sweep recovers it exactly (up to ``tol``),
        which directly speeds up every effective-operator contraction.
        """
        L = self.L
        for i in range(L - 1):
            m = self._W[i].combine_legs([["wL", "p", "p*"]])
            m = m.transpose([1, 0]) if m.labels[0] == "wR" else m
            Q, R = qr(m, inner_labels=("wR", "wL"))
            self._W[i] = Q.split_legs([0]).transpose(["wL", "p", "p*", "wR"]) \
                .iset_leg_labels(["wL", "p", "p*", "wR"])
            self._W[i + 1] = tensordot(R, self._W[i + 1], (["wR"], ["wL"])) \
                .transpose(["wL", "p", "p*", "wR"]).iset_leg_labels(
                    ["wL", "p", "p*", "wR"])
        for i in range(L - 1, 0, -1):
            m = self._W[i].combine_legs([["p", "p*", "wR"]])
            m = m.transpose([1, 0]) if m.labels[0] != "wL" else m
            U, S, V, err, rn = svd(m, cutoff=tol, chi_max=chi_max,
                                   inner_labels=("wR", "wL"))
            U = U.copy()
            U.iscale_axis(S, 1)
            self._W[i] = V.split_legs([1]).transpose(["wL", "p", "p*", "wR"]) \
                .iset_leg_labels(["wL", "p", "p*", "wR"])
            self._W[i - 1] = tensordot(self._W[i - 1], U, (["wR"], ["wL"])) \
                .transpose(["wL", "p", "p*", "wR"]).iset_leg_labels(
                    ["wL", "p", "p*", "wR"])
        return self

    def to_dense(self) -> np.ndarray:
        """Full :math:`d^L \\times d^L` matrix; tiny systems only (tests/benchmarks)."""
        M = self._W[0].to_ndarray()[0]                      # p, p*, wR
        for i in range(1, self.L):
            Wi = self._W[i].to_ndarray()
            M = np.tensordot(M, Wi, axes=([M.ndim - 1], [0]))
        M = M[..., 0]
        r = self.L
        perm = list(range(0, 2 * r, 2)) + list(range(1, 2 * r, 2))
        d = [self.sites[i].dim for i in range(r)]
        return M.transpose(perm).reshape(int(np.prod(d)), int(np.prod(d)))

    def apply(self, psi: MPS, chi_max=None, cutoff: float = 1e-12,
              compress: str = "svd", n_sweeps: int = 2) -> MPS:
        """Return ``W|psi>`` as an MPS, truncated to ``chi_max``.

        ``compress='svd'`` does one exact contraction followed by an SVD sweep;
        ``compress='variational'`` refines with two-site sweeps, which is more
        accurate at a given bond dimension.
        """
        exact = self._apply_exact(psi)
        big = exact.copy()
        big.canonical_form(chi_max=chi_max, cutoff=cutoff, normalize=False)
        if compress == "variational" and chi_max is not None:
            big = variational_compress(exact, big, n_sweeps=n_sweeps,
                                       chi_max=chi_max, cutoff=cutoff)
        return big

    def _apply_exact(self, psi: MPS) -> MPS:
        """Exact ``W|psi>`` with bond dimension ``chi * D`` (no truncation)."""
        tensors = []
        pipesL = None
        for i in range(self.L):
            t = tensordot(self._W[i], psi.get_T(i), (["p*"], ["p"]))
            # legs: wL, p, wR, vL, vR
            t = t.transpose(["wL", "vL", "p", "wR", "vR"])
            pL = make_pipe([t.get_leg("wL"), t.get_leg("vL")], qconj=+1)
            pR = make_pipe([t.get_leg("wR"), t.get_leg("vR")], qconj=-1)
            t = t.combine_legs([["wL", "vL"], ["wR", "vR"]], pipes=[pL, pR])
            t.iset_leg_labels(["vL", "p", "vR"])
            t.legs = [l.as_leg_charge() if isinstance(l, LegPipe) else l for l in t.legs]
            tensors.append(t)
        res = MPS(psi.sites, tensors, center=None, norm=psi.norm)
        return res


# ======================================================================
# MPO construction from Hamiltonian terms
# ======================================================================
class MPOGraph:
    """Finite-state-machine construction of an MPO from a list of terms.

    A term is ``(strength, [(site, op_name), ...])`` with strictly increasing
    site indices.  Strings of ``Id`` (or ``JW`` for fermions) are inserted
    automatically between the operators of a term.
    """

    IDL = "IdL"
    IDR = "IdR"

    def __init__(self, sites, jw_string: str | None = None):
        self.sites = list(sites)
        self.L = len(sites)
        self.chinfo = sites[0].leg.chinfo
        self.jw = jw_string
        zero = self.chinfo.make_valid(None)
        self.total_charge = None          # net charge carried by the operator
        self.states = [dict() for _ in range(self.L + 1)]
        for b in range(self.L):
            self.states[b][self.IDL] = zero
        for b in range(1, self.L + 1):
            self.states[b][self.IDR] = zero
        self.edges = [defaultdict(list) for _ in range(self.L)]
        # Continuation edges leaving a *shared* state must be registered once,
        # not once per term: two terms that merge onto the same state have --
        # by construction of the key -- identical futures, so re-adding their
        # common edges would double-count the operators downstream.
        self._continuations: set = set()
        for i in range(self.L):
            self.edges[i][(self.IDL, self.IDL)].append(("Id", 1.0))
            self.edges[i][(self.IDR, self.IDR)].append(("Id", 1.0))

    def _add_continuation(self, site: int, kL, kR, opname: str) -> None:
        """Add an amplitude-one edge out of a non-initial state, at most once."""
        tag = (site, kL, kR, opname)
        if tag in self._continuations:
            return
        self._continuations.add(tag)
        self.edges[site][(kL, kR)].append((opname, 1.0))

    # ------------------------------------------------------------------
    def _op_charge(self, i: int, name: str):
        return self.sites[i].get_op(name).qtotal

    def _key(self, bond: int, remaining, charge):
        return (tuple((j - bond, op) for j, op in remaining), tuple(int(c) for c in charge))

    def _set_total_charge(self, q) -> None:
        """All terms of one MPO must carry the same net charge (e.g. ``S^+_k``)."""
        q = self.chinfo.make_valid(q)
        if self.total_charge is None:
            self.total_charge = q
            for b in range(1, self.L + 1):
                self.states[b][self.IDR] = q
        elif np.any(self.total_charge != q):
            raise ValueError(
                f"MPO terms carry different charges ({self.total_charge.tolist()} vs "
                f"{q.tolist()}); split the operator into charge-homogeneous pieces")

    def add_term(self, strength, ops) -> None:
        """``strength * prod_k op_k(site_k)`` with ``site_k`` strictly increasing."""
        if strength == 0:
            return
        ops = sorted(ops, key=lambda x: x[0])
        js = [j for j, _ in ops]
        if len(set(js)) != len(js):
            raise ValueError("add_term: sites must be distinct (multiply on-site ops first)")
        if len(ops) == 1:
            j, name = ops[0]
            self._set_total_charge(self._op_charge(j, name))
            self.edges[j][(self.IDL, self.IDR)].append((name, strength))
            return
        zero = self.chinfo.make_valid(None)
        charge = zero
        # first operator
        j0, name0 = ops[0]
        charge = self.chinfo.make_valid(charge + self._op_charge(j0, name0))
        key = self._key(j0 + 1, ops[1:], charge)
        self.edges[j0][(self.IDL, key)].append((name0, strength))
        self._register(j0 + 1, key, charge)
        prev = j0
        for m in range(1, len(ops)):
            jm, namem = ops[m]
            # identity / Jordan-Wigner string between prev and jm
            for x in range(prev + 1, jm):
                kx = self._key(x, ops[m:], charge)
                kx1 = self._key(x + 1, ops[m:], charge)
                self._register(x, kx, charge)
                self._register(x + 1, kx1, charge)
                fill = self.jw if self.jw is not None else "Id"
                self._add_continuation(x, kx, kx1, fill)
            key_in = self._key(jm, ops[m:], charge)
            self._register(jm, key_in, charge)
            charge = self.chinfo.make_valid(charge + self._op_charge(jm, namem))
            if m == len(ops) - 1:
                self._set_total_charge(charge)
                self._add_continuation(jm, key_in, self.IDR, namem)
            else:
                key_out = self._key(jm + 1, ops[m + 1:], charge)
                self._register(jm + 1, key_out, charge)
                self._add_continuation(jm, key_in, key_out, namem)
            prev = jm

    def _register(self, bond: int, key, charge) -> None:
        old = self.states[bond].get(key)
        if old is None:
            self.states[bond][key] = self.chinfo.make_valid(charge)
        elif np.any(old != self.chinfo.make_valid(charge)):
            raise RuntimeError(f"charge clash for MPO state {key} on bond {bond}")

    # ------------------------------------------------------------------
    def build(self, name: str = "") -> MPO:
        """Assemble the ``W`` tensors."""
        order, legs = [], []
        for b in range(self.L + 1):
            keys = list(self.states[b])
            keys.sort(key=lambda k: (k != self.IDL, k != self.IDR, str(k)))
            order.append({k: i for i, k in enumerate(keys)})
            charges = np.array([self.states[b][k] for k in keys],
                               dtype=QTYPE).reshape(len(keys), self.chinfo.qnumber)
            legs.append(LegCharge.from_degeneracies(self.chinfo, charges, [1] * len(keys),
                                                    qconj=+1))
        Ws = []
        for i in range(self.L):
            site = self.sites[i]
            DL, DR = len(order[i]), len(order[i + 1])
            dense = np.zeros((DL, site.dim, site.dim, DR), dtype=np.complex128)
            for (kL, kR), oplist in self.edges[i].items():
                if kL not in order[i] or kR not in order[i + 1]:
                    continue
                a, b = order[i][kL], order[i + 1][kR]
                for opname, strength in oplist:
                    dense[a, :, :, b] += strength * site.get_dense(opname)
            if np.max(np.abs(dense.imag)) < 1e-14:
                dense = dense.real.copy()
            W = SymTensor.from_ndarray(dense, [legs[i], site.leg, site.leg.conj(),
                                               legs[i + 1].conj()],
                                       labels=["wL", "p", "p*", "wR"])
            lost = np.linalg.norm(dense - W.to_ndarray())
            if lost > 1e-10 * max(np.linalg.norm(dense), 1.0):
                raise RuntimeError(f"MPO site {i}: charge projection lost weight {lost:.3e}")
            Ws.append(W)
        return MPO(self.sites, Ws, name)

    # ------------------------------------------------------------------
    @classmethod
    def from_terms(cls, sites, terms, jw_string=None, name: str = "") -> MPO:
        g = cls(sites, jw_string)
        for strength, ops in terms:
            g.add_term(strength, ops)
        return g.build(name)


def identity_mpo(sites, name: str = "Id") -> MPO:
    """The identity operator as an MPO of bond dimension one."""
    chinfo = sites[0].leg.chinfo
    leg = LegCharge.from_degeneracies(chinfo, chinfo.make_valid(None)[None, :], [1], qconj=+1)
    Ws = []
    for s in sites:
        dense = np.eye(s.dim).reshape(1, s.dim, s.dim, 1)
        Ws.append(SymTensor.from_ndarray(dense, [leg, s.leg, s.leg.conj(), leg.conj()],
                                         labels=["wL", "p", "p*", "wR"]))
    return MPO(sites, Ws, name)


# ======================================================================
# MPO arithmetic
# ======================================================================
def mpo_multiply(A: MPO, B: MPO, name: str = "") -> MPO:
    """Operator product ``A @ B`` (bond dimensions multiply)."""
    Ws = []
    for i in range(A.L):
        wa = A.get_W(i).replace_labels(["wL", "wR"], ["waL", "waR"])
        wb = B.get_W(i).replace_labels(["wL", "wR"], ["wbL", "wbR"])
        t = tensordot(wa, wb, (["p*"], ["p"]))       # waL, p, waR, wbL, p*, wbR
        t = t.transpose(["waL", "wbL", "p", "p*", "waR", "wbR"])
        pL = make_pipe([t.get_leg("waL"), t.get_leg("wbL")], qconj=+1)
        pR = make_pipe([t.get_leg("waR"), t.get_leg("wbR")], qconj=-1)
        t = t.combine_legs([["waL", "wbL"], ["waR", "wbR"]], pipes=[pL, pR])
        t.iset_leg_labels(["wL", "p", "p*", "wR"])
        t.legs = [l.as_leg_charge() if isinstance(l, LegPipe) else l for l in t.legs]
        Ws.append(t)
    return MPO(A.sites, Ws, name or f"({A.name})({B.name})")


def mpo_add(A: MPO, B: MPO, name: str = "") -> MPO:
    """Operator sum ``A + B`` (bond dimensions add)."""
    qa = A.get_W(A.L - 1).get_leg("wR")
    qb = B.get_W(B.L - 1).get_leg("wR")
    if not np.array_equal(A.chinfo.make_valid(qa.qconj * qa.charges),
                          A.chinfo.make_valid(qb.qconj * qb.charges)):
        raise ValueError("cannot add MPOs carrying different total charges")
    Ws = []
    for i in range(A.L):
        Ws.append(_direct_sum_W(A.get_W(i), B.get_W(i), first=(i == 0), last=(i == A.L - 1)))
    return MPO(A.sites, Ws, name or f"({A.name})+({B.name})")


def _direct_sum_W(w1: SymTensor, w2: SymTensor, first: bool, last: bool) -> SymTensor:
    chinfo = w1.chinfo
    lp, lpc = w1.get_leg("p"), w1.get_leg("p*")
    l1L, l1R = w1.get_leg("wL"), w1.get_leg("wR")
    l2L, l2R = w2.get_leg("wL"), w2.get_leg("wR")

    legL = l1L if first else concat_legs(l1L, l2L)
    legR = l1R if last else concat_legs(l1R, l2R)
    res = SymTensor([legL, lp, lpc, legR], np.result_type(w1.dtype, w2.dtype),
                    w1.qtotal, ["wL", "p", "p*", "wR"])
    offL = 0 if first else l1L.block_number
    offR = 0 if last else l1R.block_number
    acc: dict[tuple, np.ndarray] = {}
    for blk, qi in zip(w1._blocks, w1._qdata):
        key = (int(qi[0]), int(qi[1]), int(qi[2]), int(qi[3]))
        acc[key] = acc[key] + blk if key in acc else blk.copy()
    for blk, qi in zip(w2._blocks, w2._qdata):
        key = (int(qi[0]) + offL, int(qi[1]), int(qi[2]), int(qi[3]) + offR)
        acc[key] = acc[key] + blk if key in acc else blk.copy()
    return res._set_blocks(list(acc.values()), list(acc.keys()))


# ======================================================================
# environments and effective operators
# ======================================================================
def _unit_boundary(legs, labels) -> SymTensor:
    """Rank-3 tensor of all-ones on dimension-one legs."""
    chinfo = legs[0].chinfo
    q = chinfo.make_valid(sum(l.qconj * l.charges[0] for l in legs))
    shape = tuple(l.ind_len for l in legs)
    return SymTensor.from_ndarray(np.ones(shape), legs, qtotal=q, labels=labels)


class MPOEnvironment:
    """Cached left/right environments of ``<bra|W|ket>``."""

    def __init__(self, bra: MPS, H: MPO, ket: MPS):
        self.bra, self.H, self.ket = bra, H, ket
        self.L = H.L
        self._LP: list[SymTensor | None] = [None] * (self.L + 1)
        self._RP: list[SymTensor | None] = [None] * (self.L + 1)
        self._LP[0] = _unit_boundary(
            [bra.get_T(0).get_leg("vL"), H.get_W(0).get_leg("wL").conj(),
             ket.get_T(0).get_leg("vL").conj()], ["vR*", "wR", "vR"])
        self._RP[self.L] = _unit_boundary(
            [bra.get_T(self.L - 1).get_leg("vR"), H.get_W(self.L - 1).get_leg("wR").conj(),
             ket.get_T(self.L - 1).get_leg("vR").conj()], ["vL*", "wL", "vL"])

    # ------------------------------------------------------------------
    def get_LP(self, i: int) -> SymTensor:
        if self._LP[i] is None:
            self._LP[i] = self._build_LP(i)
        return self._LP[i]

    def get_RP(self, i: int) -> SymTensor:
        if self._RP[i] is None:
            self._RP[i] = self._build_RP(i)
        return self._RP[i]

    def _build_LP(self, i: int) -> SymTensor:
        return self.attach_L(self.get_LP(i - 1), i - 1)

    def _build_RP(self, i: int) -> SymTensor:
        return self.attach_R(self.get_RP(i + 1), i)

    def attach_L(self, LP: SymTensor, i: int) -> SymTensor:
        x = tensordot(LP, self.ket.get_T(i), (["vR"], ["vL"]))          # vR*, wR, p, vR
        x = tensordot(self.H.get_W(i), x, (["wL", "p*"], ["wR", "p"]))  # p, wR, vR*, vR
        x = tensordot(self.bra.get_T(i).conj(), x, (["vL*", "p*"], ["vR*", "p"]))
        return x.iset_leg_labels(["vR*", "wR", "vR"])

    def attach_R(self, RP: SymTensor, i: int) -> SymTensor:
        x = tensordot(self.ket.get_T(i), RP, (["vR"], ["vL"]))          # vL, p, vL*, wL
        x = tensordot(self.H.get_W(i), x, (["wR", "p*"], ["wL", "p"]))  # wL, p, vL, vL*
        x = tensordot(x, self.bra.get_T(i).conj(), (["p", "vL*"], ["p*", "vR*"]))
        return x.transpose(["vL*", "wL", "vL"]).iset_leg_labels(["vL*", "wL", "vL"])

    def del_LP(self, i: int) -> None:
        for j in range(i, self.L + 1):
            self._LP[j] = None

    def del_RP(self, i: int) -> None:
        for j in range(0, i + 1):
            self._RP[j] = None

    def full_contraction(self, i: int = 0) -> complex:
        LP, RP = self.get_LP(i), self.get_RP(i)
        val = tensordot(LP, RP, (["vR*", "wR", "vR"], ["vL*", "wL", "vL"]))
        return complex(val)


class TwoSiteEffH:
    """Effective two-site operator ``LP - W_i - W_{i+1} - RP``."""

    def __init__(self, env: MPOEnvironment, i: int):
        self.LP = env.get_LP(i)
        self.RP = env.get_RP(i + 2)
        self.W0 = env.H.get_W(i)
        self.W1 = env.H.get_W(i + 1)

    def matvec(self, theta: SymTensor) -> SymTensor:
        x = tensordot(self.LP, theta, (["vR"], ["vL"]))                  # vR*,wR,p0,p1,vR
        x = tensordot(self.W0, x, (["wL", "p*"], ["wR", "p0"]))          # p,wR,vR*,p1,vR
        x = x.replace_label("p", "p0")
        x = tensordot(self.W1, x, (["wL", "p*"], ["wR", "p1"]))          # p,wR,p0,vR*,vR
        x = x.replace_label("p", "p1")
        x = tensordot(x, self.RP, (["wR", "vR"], ["wL", "vL"]))          # p1,p0,vR*,vL*
        return x.transpose(["vR*", "p0", "p1", "vL*"]).iset_leg_labels(
            ["vL", "p0", "p1", "vR"])


class OneSiteEffH:
    """Effective single-site operator ``LP - W_i - RP``."""

    def __init__(self, env: MPOEnvironment, i: int):
        self.LP = env.get_LP(i)
        self.RP = env.get_RP(i + 1)
        self.W = env.H.get_W(i)

    def matvec(self, t: SymTensor) -> SymTensor:
        x = tensordot(self.LP, t, (["vR"], ["vL"]))                     # vR*,wR,p,vR
        x = tensordot(self.W, x, (["wL", "p*"], ["wR", "p"]))           # p,wR,vR*,vR
        x = tensordot(x, self.RP, (["wR", "vR"], ["wL", "vL"]))         # p,vR*,vL*
        return x.transpose(["vR*", "p", "vL*"]).iset_leg_labels(["vL", "p", "vR"])


# ======================================================================
class OverlapEnvironment:
    """Cached environments of ``<bra|ket>`` (no operator in between)."""

    def __init__(self, bra: MPS, ket: MPS):
        self.bra, self.ket = bra, ket
        self.L = bra.L
        self._LP = [None] * (self.L + 1)
        self._RP = [None] * (self.L + 1)
        self._LP[0] = _unit_boundary2(bra.get_T(0).get_leg("vL"),
                                      ket.get_T(0).get_leg("vL").conj(), ["vR*", "vR"])
        self._RP[self.L] = _unit_boundary2(bra.get_T(self.L - 1).get_leg("vR"),
                                           ket.get_T(self.L - 1).get_leg("vR").conj(),
                                           ["vL*", "vL"])

    def get_LP(self, i):
        if self._LP[i] is None:
            x = tensordot(self.get_LP(i - 1), self.ket.get_T(i - 1), (["vR"], ["vL"]))
            x = tensordot(self.bra.get_T(i - 1).conj(), x, (["vL*", "p*"], ["vR*", "p"]))
            self._LP[i] = x.iset_leg_labels(["vR*", "vR"])
        return self._LP[i]

    def get_RP(self, i):
        if self._RP[i] is None:
            x = tensordot(self.ket.get_T(i), self.get_RP(i + 1), (["vR"], ["vL"]))
            x = tensordot(x, self.bra.get_T(i).conj(), (["p", "vL*"], ["p*", "vR*"]))
            self._RP[i] = x.iset_leg_labels(["vL", "vL*"]).transpose(["vL*", "vL"])
        return self._RP[i]

    def project_two_site(self, i) -> SymTensor:
        """The two-site tensor of ``ket`` projected into ``bra``'s environment."""
        x = tensordot(self.get_LP(i), self.ket.get_T(i), (["vR"], ["vL"]))
        x = x.replace_label("p", "p0")
        x = tensordot(x, self.ket.get_T(i + 1), (["vR"], ["vL"]))
        x = x.replace_label("p", "p1")
        x = tensordot(x, self.get_RP(i + 2), (["vR"], ["vL"]))
        return x.transpose(["vR*", "p0", "p1", "vL*"]).iset_leg_labels(["vL", "p0", "p1", "vR"])

    def invalidate(self, i):
        """Drop every environment that depends on sites ``i`` or ``i+1``."""
        for j in range(i + 1, self.L + 1):
            self._LP[j] = None
        for j in range(0, i + 2):
            self._RP[j] = None


def _unit_boundary2(l0, l1, labels) -> SymTensor:
    chinfo = l0.chinfo
    q = chinfo.make_valid(l0.qconj * l0.charges[0] + l1.qconj * l1.charges[0])
    return SymTensor.from_ndarray(np.ones((l0.ind_len, l1.ind_len)), [l0, l1],
                                  qtotal=q, labels=labels)


def split_two_site(psi: MPS, i: int, theta: SymTensor, direction: str = "right",
                   chi_max=None, cutoff: float = 1e-14) -> float:
    """SVD a two-site tensor back into ``psi``; the centre ends up on the far side."""
    m = theta.combine_legs([["vL", "p0"], ["p1", "vR"]])
    U, S, V, err, rn = svd(m, chi_max=chi_max, cutoff=cutoff)
    psi._S[i + 1] = S / max(np.linalg.norm(S), 1e-300)
    # absorb the singular values on the side the orthogonality centre moves to,
    # while the tensors are still rank-2 (so axis 0/1 unambiguously means the bond)
    if direction == "right":
        V = V.copy()
        V.iscale_axis(S, 0)
        psi.center = i + 1
    else:
        U = U.copy()
        U.iscale_axis(S, 1)
        psi.center = i
    A = U.split_legs([0]).iset_leg_labels(["vL", "p", "vR"])
    B = V.split_legs([1]).iset_leg_labels(["vL", "p", "vR"])
    psi.set_T(i, A)
    psi.set_T(i + 1, B)
    return err


def variational_compress(target: MPS, guess: MPS, n_sweeps: int = 2, chi_max=None,
                         cutoff: float = 1e-14, tol: float = 1e-12) -> MPS:
    """Variationally fit ``guess`` to ``target`` with two-site sweeps.

    Far more accurate than a single SVD pass at the same bond dimension, because
    the truncation on each bond is optimised in the presence of all the others.
    """
    guess = guess.copy()
    guess.canonical_form(chi_max=chi_max, cutoff=cutoff, normalize=False)
    env = OverlapEnvironment(guess, target)
    L = guess.L
    prev = None
    for sweep in range(n_sweeps):
        for i in range(L - 1):
            theta = env.project_two_site(i)
            split_two_site(guess, i, theta, "right", chi_max, cutoff)
            env.invalidate(i)
        for i in range(L - 2, -1, -1):
            theta = env.project_two_site(i)
            split_two_site(guess, i, theta, "left", chi_max, cutoff)
            env.invalidate(i)
        cur = abs(complex(tensordot(env.get_LP(0), env.get_RP(0), (["vR*", "vR"], ["vL*", "vL"]))))
        if prev is not None and abs(cur - prev) < tol * max(abs(cur), 1e-30):
            break
        prev = cur
    guess.norm = target.norm
    return guess
