r"""Spin-chain models, and their purified (doubled) counterparts.

A model owns

* ``sites``   -- the *physical* sites,
* ``terms``   -- ``[(strength, [(site, op_name), ...]), ...]``,

from which the physical Hamiltonian MPO is built.  :meth:`SpinChain.purify`
returns a :class:`PurifiedModel` carrying the fused physical+ancilla sites and
the three MPOs that the finite-temperature workflow needs:

``H_P``  physical Hamiltonian (drives the imaginary-time evolution),
``H_Q``  the same Hamiltonian *transposed* on the ancillas,
``L``    the Liouvillian :math:`\mathcal L = H_P - H_Q`, whose eigenvalues are
         the energy *differences* :math:`E_m - E_n` -- the object whose
         resolvent is the finite-temperature spectral function.
"""

from __future__ import annotations

import numpy as np

from ..mps.mpo import MPO, MPOGraph, identity_mpo, mpo_add
from ..mps.mps import MPS
from ..mps.site import FermionSite, IsingSite, PurificationSite, SpinHalfSite

__all__ = ["SpinChain", "SpinModel", "PurifiedModel", "XXZChain", "HeisenbergChain",
           "XXChain", "StaggeredFieldChain", "TransverseFieldIsing",
           "SpinlessFermionChain"]


class PurifiedModel:
    """Purified model: fused sites plus ``H_P``, ``H_Q`` and the Liouvillian."""

    def __init__(self, phys_model: "SpinChain", mode: str = "diff"):
        self.phys = phys_model
        self.mode = mode
        self.L = phys_model.L
        self.sites = [PurificationSite(s, mode) for s in phys_model.sites]
        pterms = [(c, [(i, "P:" + op) for i, op in ops]) for c, ops in phys_model.terms]
        qterms = [(c, [(i, "Q:" + op) for i, op in ops]) for c, ops in phys_model.terms]
        jw = phys_model.jw_string
        self.H_P = MPOGraph.from_terms(self.sites, pterms,
                                       jw_string=None if jw is None else "P:" + jw,
                                       name="H_P")
        self.H_Q = MPOGraph.from_terms(self.sites, qterms,
                                       jw_string=None if jw is None else "Q:" + jw,
                                       name="H_Q")
        self.L_mpo = mpo_add(self.H_P, self.H_Q * (-1.0), name="Liouvillian")
        self.Id = identity_mpo(self.sites)

    # ------------------------------------------------------------------
    def infinite_temperature_state(self, sector=None) -> MPS:
        r""":math:`|\Psi_\infty\rangle`, optionally projected onto a charge sector.

        With ``mode='diff'`` and ``sector=None`` this is a bond-dimension-one
        product state (grand canonical).  With ``mode='both'`` a sector
        ``[2*M, 2*M]`` selects the canonical ensemble at magnetisation ``M``.
        """
        vecs = [s.maximally_entangled_vector() for s in self.sites]
        if sector is None:
            return MPS.from_product_state(self.sites, vecs)
        return MPS.from_charge_resolved_product_state(self.sites, vecs, sector)

    def op_P(self, name: str, i: int):
        return self.sites[i].op_P(name)

    # ------------------------------------------------------------------
    # total-spin diagnostics (the SU(2) that is present but not exploited)
    # ------------------------------------------------------------------
    def total_spin_operators(self):
        r"""MPOs for the *combined* SU(2) generators of the doubled system.

        The ancilla must transform in the **conjugate** representation, i.e.
        :math:`J^a_Q = -(S^a)^T`, which in terms of the fused operators reads
        :math:`J^a_Q = -\mathrm{op}_Q(S^a)`.  With that choice each maximally
        entangled pair is an SU(2) singlet, and since
        :math:`[\vec S_P + \vec J_Q,\, H_P] = 0` the purified thermal state
        stays a singlet at every temperature.

        Returns ``(Sz_tot, Sp_tot, Sm_tot, S2_tot)`` as MPOs.
        """
        L = self.L
        terms = {}
        for name in ("Sz", "Sp", "Sm"):
            t = []
            for i in range(L):
                t.append((1.0, [(i, "P:" + name)]))
                t.append((-1.0, [(i, "Q:" + name)]))
            terms[name] = MPOGraph.from_terms(self.sites, t, name=f"{name}_tot")
        Sz, Sp, Sm = terms["Sz"], terms["Sp"], terms["Sm"]
        S2 = mpo_add(Sz @ Sz, mpo_add((Sp @ Sm) * 0.5, (Sm @ Sp) * 0.5), name="S^2_tot")
        return Sz, Sp, Sm, S2.compress()

    def total_spin_squared(self, psi: MPS) -> float:
        r""":math:`\langle \vec S_{\rm tot}^2\rangle`; zero for a purification.

        This *certifies* the non-abelian symmetry the package does not exploit:
        the purified thermal state is a global SU(2) singlet, so a reduced-tensor
        (fusion-tree) implementation would gain a further large reduction.
        """
        _, _, _, S2 = self.total_spin_operators()
        return float(S2.expectation_value(psi).real)

    def local_operator_mpo(self, coeffs, opname: str, factor: str = "P") -> MPO:
        """MPO for :math:`\\sum_j c_j\\, O_j` acting on the physical (or ancilla) factor."""
        terms = [(complex(c), [(j, f"{factor}:{opname}")])
                 for j, c in enumerate(coeffs) if abs(c) > 0]
        return MPOGraph.from_terms(self.sites, terms, name=f"{opname}(coeffs)")

    def momentum_operator_mpo(self, opname: str, k: float, boundary: str = None,
                              factor: str = "P") -> MPO:
        """:math:`S^\\alpha_k` with the convention matching the boundary conditions.

        Open chains use the standing-wave basis
        :math:`\\sqrt{2/(L+1)}\\sum_j \\sin(kj)` with :math:`k = \\pi n/(L+1)`
        (the eigenbasis of an open tight-binding chain, as in Benthien *et al.*
        and Tiegel *et al.*); periodic chains use
        :math:`L^{-1/2}\\sum_j e^{ikj}`.
        """
        boundary = boundary or self.phys.boundary
        L = self.L
        if boundary == "open":
            coeffs = np.sqrt(2.0 / (L + 1)) * np.sin(k * (np.arange(L) + 1))
        else:
            coeffs = np.exp(1j * k * np.arange(L)) / np.sqrt(L)
        return self.local_operator_mpo(coeffs, opname, factor)

    @staticmethod
    def allowed_momenta(L: int, boundary: str = "open") -> np.ndarray:
        if boundary == "open":
            return np.pi * np.arange(1, L + 1) / (L + 1)
        return 2 * np.pi * np.arange(L) / L

    def __repr__(self):
        return (f"PurifiedModel(L={self.L}, mode={self.mode!r}, d={self.sites[0].dim}, "
                f"D_L={self.L_mpo.max_bond})")


class SpinChain:
    """Generic spin chain defined by a list of terms."""

    def __init__(self, L: int, sites, terms, boundary: str = "open", name: str = "",
                 jw_string: str | None = None):
        self.L = L
        self.sites = list(sites)
        self.terms = list(terms)
        self.boundary = boundary
        self.name = name
        self.jw_string = jw_string          # 'JW' for fermions, None for spins
        self._H = None

    @property
    def is_nearest_neighbour(self) -> bool:
        """True if every term spans at most one bond of the MPS ordering.

        Only then does a Trotter (TEBD) splitting exist; 2D models mapped onto a
        chain are long-ranged and must use TDVP.
        """
        for _, ops in self.terms:
            js = sorted(j for j, _ in ops)
            if len(js) > 2 or (len(js) == 2 and js[1] - js[0] != 1):
                return False
        return True

    @property
    def max_term_range(self) -> int:
        """Longest term in MPS index distance."""
        return max((max(j for j, _ in ops) - min(j for j, _ in ops)
                    for _, ops in self.terms), default=0)

    @property
    def H(self) -> MPO:
        if self._H is None:
            self._H = MPOGraph.from_terms(self.sites, self.terms,
                                          jw_string=self.jw_string,
                                          name=self.name or "H")
        return self._H

    def purify(self, mode: str = "diff") -> PurifiedModel:
        return PurifiedModel(self, mode)

    def dense_H(self) -> np.ndarray:
        """Full matrix (tiny systems only) -- the ED cross-check.

        Jordan-Wigner strings are inserted between the operators of a term, so
        the dense matrix matches the MPO for fermionic models too.
        """
        d = self.sites[0].dim
        dim = d ** self.L
        H = np.zeros((dim, dim), dtype=complex)
        for strength, ops in self.terms:
            mats = [np.eye(d)] * self.L
            js = sorted(j for j, _ in ops)
            if self.jw_string is not None and len(js) > 1:
                for x in range(js[0] + 1, js[-1]):
                    if x not in js:
                        mats[x] = self.sites[x].get_dense(self.jw_string)
            for j, name in ops:
                mats[j] = mats[j] @ self.sites[j].get_dense(name)
            M = np.array([[1.0]])
            for m in mats:
                M = np.kron(M, m)
            H += strength * M
        if np.max(np.abs(H.imag)) < 1e-13:
            H = H.real.copy()
        return H

    def __repr__(self):
        return f"SpinChain({self.name!r}, L={self.L}, boundary={self.boundary!r})"

    # ------------------------------------------------------------------
    def bond_pairs(self):
        if self.boundary == "open":
            return [(i, i + 1) for i in range(self.L - 1)]
        return [(i, (i + 1) % self.L) for i in range(self.L)]


# ======================================================================
# concrete models
# ======================================================================
def _neighbour_terms(pairs, Jxy, Jz, spin_labels=("Sz", "Sp", "Sm")):
    Sz, Sp, Sm = spin_labels
    terms = []
    for i, j in pairs:
        a, b = (i, j) if i < j else (j, i)
        if Jz != 0:
            terms.append((Jz, [(a, Sz), (b, Sz)]))
        if Jxy != 0:
            terms.append((0.5 * Jxy, [(a, Sp), (b, Sm)]))
            terms.append((0.5 * Jxy, [(a, Sm), (b, Sp)]))
    return terms


def XXZChain(L: int, Jxy: float = 1.0, Jz: float = 1.0, hz: float = 0.0,
             boundary: str = "open", conserve: str = "Sz") -> SpinChain:
    """:math:`\\sum_i J_{xy}(S^x S^x + S^y S^y) + J_z S^z S^z - h_z \\sum_i S^z_i`."""
    site = SpinHalfSite(conserve)
    sites = [site] * L
    chain = SpinChain(L, sites, [], boundary, name=f"XXZ(Jxy={Jxy},Jz={Jz},hz={hz})")
    terms = _neighbour_terms(chain.bond_pairs(), Jxy, Jz)
    if hz != 0:
        terms += [(-hz, [(i, "Sz")]) for i in range(L)]
    chain.terms = terms
    return chain


def HeisenbergChain(L: int, J: float = 1.0, hz: float = 0.0, boundary: str = "open",
                    conserve: str = "Sz") -> SpinChain:
    return XXZChain(L, J, J, hz, boundary, conserve)


def XXChain(L: int, J: float = 1.0, hz: float = 0.0, boundary: str = "open",
            conserve: str = "Sz") -> SpinChain:
    """Free-fermion point: exactly solvable, the sharpest benchmark available."""
    return XXZChain(L, J, 0.0, hz, boundary, conserve)


def StaggeredFieldChain(L: int, J: float = 1.0, hz: float = 1.0, hx: float = 0.3,
                        Jz: float = None, boundary: str = "open") -> SpinChain:
    """Heisenberg chain in a uniform :math:`h_z` plus a staggered transverse
    :math:`h_x` -- the effective model for Dzyaloshinskii-Moriya / alternating
    g-tensor magnets (Cu-PM, copper benzoate) studied by Tiegel *et al.*

    The staggered field breaks :math:`U(1)`, so the site must conserve only the
    :math:`\\mathbb{Z}_2` spin-flip parity.
    """
    Jz = J if Jz is None else Jz
    # A staggered *transverse* field on top of a uniform h_z leaves no on-site
    # abelian symmetry: pi-rotation about z flips the h_x term, pi-rotation
    # about x flips h_z, and the surviving (rotation x translation) operation is
    # non-local.  So this model really does run without a conserved charge.
    site = SpinHalfSite(None if hx != 0 else "Sz")
    sites = [site] * L
    chain = SpinChain(L, sites, [], boundary, name=f"Staggered(hz={hz},hx={hx})")
    terms = _neighbour_terms(chain.bond_pairs(), J, Jz)
    if hz != 0:
        terms += [(-hz, [(i, "Sz")]) for i in range(L)]
    if hx != 0:
        terms += [(hx * (-1) ** i, [(i, "Sx")]) for i in range(L)]
    chain.terms = terms
    return chain


def TransverseFieldIsing(L: int, J: float = 1.0, g: float = 1.0,
                         boundary: str = "open", conserve: str = "parity") -> SpinChain:
    r""":math:`-J\sum\sigma^z\sigma^z - g\sum\sigma^x`.

    Built on :class:`IsingSite` (the :math:`\sigma^x` basis) so the global spin
    flip :math:`\prod_i\sigma^x_i` is an exploitable :math:`\mathbb{Z}_2`
    charge, and the probe :math:`S^z_k` carries charge 1.
    """
    site = IsingSite(conserve)
    sites = [site] * L
    chain = SpinChain(L, sites, [], boundary, name=f"TFI(J={J},g={g})")
    terms = [(-4.0 * J, [(min(i, j), "Sz"), (max(i, j), "Sz")]) for i, j in chain.bond_pairs()]
    terms += [(-2.0 * g, [(i, "Sx")]) for i in range(L)]
    chain.terms = terms
    return chain


def SpinlessFermionChain(L: int, t: float = 1.0, V: float = 0.0, mu: float = 0.0,
                         boundary: str = "open", conserve: str = "N") -> SpinChain:
    r"""Spinless fermions with nearest-neighbour hopping and interaction,

    .. math::
        H = -t\sum_i (c^\dagger_i c_{i+1} + \mathrm{h.c.})
            + V\sum_i n_i n_{i+1} - \mu\sum_i n_i ,

    with Jordan-Wigner strings inserted automatically.  At :math:`V=0` this is
    the free-fermion limit and maps onto the XX chain.
    """
    site = FermionSite(conserve)
    sites = [site] * L
    chain = SpinChain(L, sites, [], boundary, name=f"SpinlessFermions(t={t},V={V})",
                      jw_string="JW")
    terms = []
    for i, j in chain.bond_pairs():
        a, b = (i, j) if i < j else (j, i)
        terms.append((-t, [(a, "Cd"), (b, "C")]))
        terms.append((-t, [(a, "C"), (b, "Cd")]))
        if V != 0:
            terms.append((V, [(a, "N"), (b, "N")]))
    if mu != 0:
        terms += [(-mu, [(i, "N")]) for i in range(L)]
    chain.terms = terms
    return chain


#: ``SpinChain`` is really "a spin model on a one-dimensional ordering of
#: sites" -- 2D lattice models use it too, via
#: :class:`~ddmrg_ft.models.lattice_models.LatticeSpinModel`.
SpinModel = SpinChain
