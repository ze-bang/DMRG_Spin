r"""Local Hilbert spaces, their operators, and the purification doubling.

A :class:`Site` bundles a physical leg with a dictionary of local operators
stored as charge-conserving :class:`~ddmrg_ft.linalg.symtensor.SymTensor`\ s
with legs ``['p', 'p*']``.

Purification
------------
For finite temperature we double every site, :math:`\mathcal H_P \otimes
\mathcal H_Q`, and *fuse* the pair into one site of dimension :math:`d^2`.
Everything downstream (MPS, MPO, DMRG, TEBD) then works unchanged on a chain
of :math:`L` fused sites -- no interleaved ancilla sites, no rank-6 MPOs.

Two charge conventions are available, and they are not equivalent:

``'diff'`` (grand canonical, default)
    The ancilla carries the *conjugate* charge :math:`-q`.  The infinite
    temperature state :math:`|\Psi_\infty\rangle = \bigotimes_i d^{-1/2}
    \sum_s |s\bar s\rangle` then sits entirely in the charge-zero sector, so
    one :math:`U(1)` is exploitable and all magnetisation sectors are summed
    over (grand canonical ensemble).

``'both'`` (canonical, fixed magnetisation)
    Physical and ancilla charges are kept as *independent* quantum numbers.
    :math:`H_P` conserves the first, :math:`H_Q` the second, so the symmetry
    group is :math:`U(1)\times U(1)` -- twice the block structure.  The price
    is that :math:`|\Psi_\infty\rangle` restricted to a sector is no longer a
    product state (bond dimension :math:`\sim L/2`), and the ensemble is
    canonical at fixed magnetisation.

Ancilla operators
-----------------
With :math:`|\Psi_\infty\rangle = \sum_s |s\rangle|\bar s\rangle` one has the
transpose identity :math:`(X_P \otimes I)|\Psi_\infty\rangle = (I \otimes
X^T_Q)|\Psi_\infty\rangle`.  Consequently the auxiliary Hamiltonian entering
the Liouvillian :math:`\mathcal L = H_P - H_Q` is built from the *transposed*
local operators, which is what :meth:`PurificationSite.op_Q` returns.
"""

from __future__ import annotations

import numpy as np

from ..linalg.charges import QTYPE, ChargeInfo, LegCharge, LegPipe
from ..linalg.symtensor import SymTensor

__all__ = ["Site", "SpinHalfSite", "SpinSite", "IsingSite", "FermionSite",
           "PurificationSite", "kron_op", "as_plain_legs"]


def as_plain_legs(t: SymTensor) -> SymTensor:
    """Replace any :class:`LegPipe` by an equivalent plain :class:`LegCharge`.

    Keeps the data identical; only drops the fusion metadata so that a later
    ``split_legs()`` cannot accidentally undo a deliberate fusion.
    """
    res = t.copy(deep=False)
    res.legs = [l.as_leg_charge() if isinstance(l, LegPipe) else l for l in t.legs]
    return res


class Site:
    """A local Hilbert space plus its operators.

    Parameters
    ----------
    leg : LegCharge
        The physical leg (``qconj = +1``).
    state_labels : dict, optional
        ``name -> index`` for readable state selection.
    ops : dict
        ``name -> (d, d) ndarray``.  ``'Id'`` is added automatically.
    """

    def __init__(self, leg: LegCharge, state_labels=None, **ops):
        self.leg = leg
        self.dim = leg.ind_len
        self.state_labels = dict(state_labels or {})
        self.opnames: dict[str, SymTensor] = {}
        self.op_dense: dict[str, np.ndarray] = {}
        self.add_op("Id", np.eye(self.dim))
        for name, op in ops.items():
            self.add_op(name, op)

    # ------------------------------------------------------------------
    def add_op(self, name: str, op, qtotal=None) -> None:
        op = np.asarray(op)
        if op.shape != (self.dim, self.dim):
            raise ValueError(f"operator {name!r} has shape {op.shape}, expected {(self.dim,)*2}")
        if qtotal is None:
            qtotal = self._detect_qtotal(op)
        t = SymTensor.from_ndarray(op, [self.leg, self.leg.conj()], qtotal=qtotal,
                                   labels=["p", "p*"])
        lost = np.linalg.norm(op - t.to_ndarray())
        if lost > 1e-10 * max(np.linalg.norm(op), 1.0):
            raise ValueError(f"operator {name!r} does not conserve the charge "
                             f"(residual {lost:.2e}); relax `conserve`")
        self.opnames[name] = t
        self.op_dense[name] = op

    def _detect_qtotal(self, op):
        """Infer the charge carried by a dense operator from its largest entry."""
        idx = np.unravel_index(np.argmax(np.abs(op)), op.shape)
        qf = self.leg.to_qflat()
        return self.leg.chinfo.make_valid(qf[idx[0]] - qf[idx[1]])

    def get_op(self, name: str) -> SymTensor:
        if name in self.opnames:
            return self.opnames[name]
        # allow products written as 'A B'
        parts = name.split()
        if len(parts) > 1:
            dense = np.eye(self.dim)
            for p in parts:
                dense = dense @ self.op_dense[p]
            self.add_op(name, dense)
            return self.opnames[name]
        raise KeyError(f"unknown operator {name!r}; have {sorted(self.opnames)}")

    def get_dense(self, name: str) -> np.ndarray:
        self.get_op(name)
        return self.op_dense[name]

    @property
    def chinfo(self) -> ChargeInfo:
        return self.leg.chinfo

    def __repr__(self):
        return f"{type(self).__name__}(dim={self.dim}, ops={sorted(self.opnames)})"


# ======================================================================
# concrete physical sites
# ======================================================================
class SpinHalfSite(Site):
    """Spin-1/2.  Basis is charge-ordered: index 0 = down, index 1 = up.

    Parameters
    ----------
    conserve : {'Sz', 'parity', None}
        ``'Sz'``   -> one :math:`U(1)` charge equal to :math:`2S^z`.
        ``'parity'`` -> :math:`\\mathbb{Z}_2` charge :math:`n_\\uparrow \\bmod 2`
        (keeps a symmetry even when :math:`S^\\pm S^\\pm` terms break U(1)).
        ``None`` -> no symmetry.
    """

    def __init__(self, conserve: str | None = "Sz"):
        self.conserve = conserve
        if conserve == "Sz":
            chinfo = ChargeInfo([1], ["2*Sz"])
            leg = LegCharge.from_qflat(chinfo, [[-1], [1]])
        elif conserve == "parity":
            chinfo = ChargeInfo([2], ["parity"])
            leg = LegCharge.from_qflat(chinfo, [[0], [1]])
        elif conserve is None:
            chinfo = ChargeInfo.trivial()
            leg = LegCharge.from_trivial(chinfo, 2)
        else:
            raise ValueError(f"unknown conserve={conserve!r}")
        Sz = np.diag([-0.5, 0.5])
        Sp = np.array([[0.0, 0.0], [1.0, 0.0]])      # |up><down|
        Sm = Sp.T.copy()
        ops = dict(Sz=Sz, Sp=Sp, Sm=Sm, Nup=np.diag([0.0, 1.0]))
        if conserve != "Sz":            # Sx, Sy break U(1) but survive Z2 parity
            ops["Sx"] = 0.5 * (Sp + Sm)
            ops["Sy"] = (Sp - Sm) / (2.0j)
        super().__init__(leg, {"down": 0, "up": 1}, **ops)


class SpinSite(Site):
    """General spin ``S`` with :math:`U(1)` charge :math:`2S^z` (or none)."""

    def __init__(self, S=0.5, conserve: str | None = "Sz"):
        self.S = S
        d = int(round(2 * S + 1))
        if abs(2 * S + 1 - d) > 1e-9:
            raise ValueError("2S+1 must be an integer")
        self.conserve = conserve
        m = np.arange(-S, S + 1)                       # ascending Sz
        if conserve == "Sz":
            chinfo = ChargeInfo([1], ["2*Sz"])
            leg = LegCharge.from_qflat(chinfo, np.rint(2 * m).astype(QTYPE)[:, None])
        elif conserve is None:
            chinfo = ChargeInfo.trivial()
            leg = LegCharge.from_trivial(chinfo, d)
        else:
            raise ValueError(f"unknown conserve={conserve!r}")
        Sz = np.diag(m)
        Sp = np.zeros((d, d))
        for i in range(d - 1):                          # Sp |m> = c |m+1>
            Sp[i + 1, i] = np.sqrt(S * (S + 1) - m[i] * (m[i] + 1))
        Sm = Sp.T.copy()
        ops = dict(Sz=Sz, Sp=Sp, Sm=Sm)
        if conserve is None:
            ops["Sx"] = 0.5 * (Sp + Sm)
            ops["Sy"] = (Sp - Sm) / (2.0j)
        super().__init__(leg, {f"m={mm}": i for i, mm in enumerate(m)}, **ops)


class IsingSite(Site):
    r"""Spin-1/2 written in the :math:`\sigma^x` eigenbasis.

    The Ising :math:`\mathbb{Z}_2` symmetry is the global spin flip
    :math:`P=\prod_i\sigma^x_i`.  To use it as a *charge* it must be diagonal,
    which it is only in the :math:`\sigma^x` basis -- in the usual
    :math:`\sigma^z` basis, ``n_up mod 2`` is **not** conserved by a transverse
    field, so a naive ``SpinHalfSite('parity')`` would silently build a
    charge-inhomogeneous Hamiltonian.

    Here index 0/1 are :math:`\sigma^x=\pm1`; ``Sx`` is diagonal (charge 0) and
    ``Sz`` flips (charge 1), so :math:`-J\sum S^zS^z - g\sum S^x` is
    charge-homogeneous.
    """

    def __init__(self, conserve: str | None = "parity"):
        self.conserve = conserve
        if conserve == "parity":
            chinfo = ChargeInfo([2], ["Z2(flip)"])
            leg = LegCharge.from_qflat(chinfo, [[0], [1]])
        elif conserve is None:
            chinfo = ChargeInfo.trivial()
            leg = LegCharge.from_trivial(chinfo, 2)
        else:
            raise ValueError(f"unknown conserve={conserve!r}")
        # (x, y, z) -> (z, -y, x) relative to the standard z-basis matrices
        Sx = np.diag([-0.5, 0.5])
        Sz = 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]])
        ops = dict(Sx=Sx, Sz=Sz)
        if conserve is None:
            ops["Sy"] = -0.5 * np.array([[0.0, -1.0j], [1.0j, 0.0]])
        super().__init__(leg, {"+x": 0, "-x": 1}, **ops)


class FermionSite(Site):
    """Spinless fermion with :math:`U(1)` particle number (Jordan-Wigner ready).

    Basis: index 0 = empty, index 1 = occupied.  ``'JW'`` is the on-site
    Jordan-Wigner sign :math:`(-1)^n`.
    """

    def __init__(self, conserve: str | None = "N"):
        self.conserve = conserve
        if conserve == "N":
            chinfo = ChargeInfo([1], ["N"])
            leg = LegCharge.from_qflat(chinfo, [[0], [1]])
        elif conserve == "parity":
            chinfo = ChargeInfo([2], ["parity"])
            leg = LegCharge.from_qflat(chinfo, [[0], [1]])
        elif conserve is None:
            chinfo = ChargeInfo.trivial()
            leg = LegCharge.from_trivial(chinfo, 2)
        else:
            raise ValueError(f"unknown conserve={conserve!r}")
        Cd = np.array([[0.0, 0.0], [1.0, 0.0]])
        C = Cd.T.copy()
        N = np.diag([0.0, 1.0])
        JW = np.diag([1.0, -1.0])
        super().__init__(leg, {"empty": 0, "full": 1},
                         C=C, Cd=Cd, N=N, JW=JW, dN=np.diag([-0.5, 0.5]))


# ======================================================================
# purification: fuse physical + ancilla into one site
# ======================================================================
def kron_op(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Kronecker product in the (physical, ancilla) index order."""
    return np.kron(a, b)


class PurificationSite(Site):
    """Physical site :math:`\\otimes` ancilla site, fused into one leg.

    Attributes
    ----------
    phys : Site
        The underlying physical site.
    mode : {'diff', 'both'}
        Charge convention (see the module docstring).
    pipe : LegPipe
        The fusion ``(p, q) -> P`` used to build every operator.
    leg_p, leg_q : LegCharge
        The physical / ancilla legs in the *fused* charge convention.

    Operators are registered under two prefixes:
    ``'P:name'`` acts on the physical factor, ``'Q:name'`` acts on the ancilla
    factor with the operator *transposed* (as required by :math:`\\mathcal L`).
    """

    def __init__(self, phys: Site, mode: str = "diff", ops=None):
        self.phys = phys
        self.mode = mode
        d = phys.dim
        ci_p = phys.leg.chinfo
        qf = phys.leg.to_qflat()

        if mode == "diff":
            chinfo = ci_p
            leg_p = LegCharge.from_qflat(chinfo, qf, qconj=+1)
            leg_q = LegCharge.from_qflat(chinfo, chinfo.make_valid(-qf), qconj=+1)
        elif mode == "both":
            chinfo = ChargeInfo(np.concatenate([ci_p.mod, ci_p.mod]),
                                [n + "_P" for n in ci_p.names] + [n + "_Q" for n in ci_p.names])
            z = np.zeros_like(qf)
            leg_p = LegCharge.from_qflat(chinfo, np.concatenate([qf, z], axis=1), qconj=+1)
            leg_q = LegCharge.from_qflat(chinfo, np.concatenate([z, qf], axis=1), qconj=+1)
        else:
            raise ValueError(f"unknown purification mode {mode!r}")

        self.chinfo_fused = chinfo
        self.leg_p, self.leg_q = leg_p, leg_q
        pipe = LegPipe([leg_p, leg_q], qconj=+1)
        self.pipe = pipe
        leg = pipe.as_leg_charge()

        self._d = d
        # index permutation between naive kron order and the charge-sorted fused order
        self._perm = self._build_perm(pipe, leg_p, leg_q)

        names = ops if ops is not None else list(phys.opnames)
        fused_ops = {}
        idd = np.eye(d)
        for name in names:
            o = phys.get_dense(name)
            fused_ops["P:" + name] = self._fuse(np.kron(o, idd))
            fused_ops["Q:" + name] = self._fuse(np.kron(idd, o.T))
        super().__init__(leg, None, **fused_ops)

        self.state_labels = {}
        for sp, ip in enumerate(range(d)):
            for sq in range(d):
                self.state_labels[(sp, sq)] = int(self._perm[sp * d + sq])

    # ------------------------------------------------------------------
    @staticmethod
    def _build_perm(pipe: LegPipe, leg_p: LegCharge, leg_q: LegCharge) -> np.ndarray:
        """``perm[naive_kron_index] = fused_index``."""
        dq = leg_q.ind_len
        perm = np.empty(leg_p.ind_len * dq, dtype=np.intp)
        for row in pipe.q_map:
            beg, end, pqi, qip, qiq = (int(row[0]), int(row[1]), int(row[2]),
                                       int(row[3]), int(row[4]))
            p0, p1 = int(leg_p.slices[qip]), int(leg_p.slices[qip + 1])
            q0, q1 = int(leg_q.slices[qiq]), int(leg_q.slices[qiq + 1])
            base = int(pipe.slices[pqi]) + beg
            k = 0
            for ip in range(p0, p1):
                for iq in range(q0, q1):
                    perm[ip * dq + iq] = base + k
                    k += 1
            assert k == end - beg
        return perm

    def _fuse(self, mat: np.ndarray) -> np.ndarray:
        """Reorder a ``(d^2, d^2)`` matrix from kron order to fused-leg order."""
        p = self._perm
        out = np.zeros_like(mat)
        out[np.ix_(p, p)] = mat
        return out

    # ------------------------------------------------------------------
    def op_P(self, name: str) -> SymTensor:
        return self.get_op("P:" + name)

    def op_Q(self, name: str) -> SymTensor:
        return self.get_op("Q:" + name)

    def maximally_entangled_vector(self) -> np.ndarray:
        """:math:`d^{-1/2}\\sum_s |s\\bar s\\rangle` in the fused basis."""
        d = self._d
        v = np.zeros(d * d)
        for s in range(d):
            v[s * d + s] = 1.0
        v /= np.sqrt(d)
        out = np.zeros_like(v)
        out[self._perm] = v
        return out

    def __repr__(self):
        return (f"PurificationSite({self.phys!r}, mode={self.mode!r}, "
                f"dim={self.dim}, charges={self.chinfo_fused.names})")
