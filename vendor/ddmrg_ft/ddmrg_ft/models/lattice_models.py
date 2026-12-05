r"""Frustrated spin models on two-dimensional lattices.

A 2D model becomes a :class:`~ddmrg_ft.models.spin_chain.SpinChain` on the MPS
path through the lattice; the couplings are then long-ranged along that path,
which the finite-state-machine MPO builder handles but a Trotter splitting does
not.  ``SpinChain.is_nearest_neighbour`` reports this, and the thermal driver
switches from TEBD to TDVP on its own.

The headline model is the :math:`J_1`-:math:`J_2` triangular antiferromagnet,

.. math::
    H = J_1 \sum_{\langle ij\rangle} \mathbf S_i\cdot\mathbf S_j
      + J_2 \sum_{\langle\langle ij\rangle\rangle} \mathbf S_i\cdot\mathbf S_j ,

whose intermediate window :math:`J_2/J_1 \sim 0.08\!-\!0.16` is the candidate
spin-liquid regime.

A caution about cluster size, which the constructor enforces by default: on a
small torus the next-nearest-neighbour displacements can alias onto each other
modulo the cluster.  A :math:`3\times3` triangular torus leaves each site with
only 2 distinct next-nearest neighbours instead of 6, and :math:`3\times4` and
:math:`4\times3` leave 4 -- so those clusters do *not* realise the
:math:`J_1`-:math:`J_2` model, however tempting their size.  The smallest torus
with the full shell is :math:`4\times4`.
"""

from __future__ import annotations

from collections import Counter

from ..mps.site import SpinHalfSite
from .lattice import Lattice, triangular
from .spin_chain import SpinChain, _neighbour_terms

__all__ = ["LatticeSpinModel", "TriangularJ1J2", "SquareJ1J2", "shell_coordination"]


def shell_coordination(lattice: Lattice, shell: int) -> list[int]:
    """Sorted distinct coordination numbers in a neighbour shell."""
    c = Counter()
    for i, j in lattice.bonds(shell):
        c[i] += 1
        c[j] += 1
    for i in range(lattice.N):
        c.setdefault(i, 0)
    return sorted(set(c.values()))


class LatticeSpinModel(SpinChain):
    """A spin model that remembers the lattice it came from.

    Carries the geometry alongside the term list so that momentum-resolved
    probes can be built from real-space positions rather than a chain index.
    """

    def __init__(self, lattice: Lattice, sites, terms, name: str = ""):
        super().__init__(lattice.N, sites, terms, boundary="lattice", name=name)
        self.lattice = lattice

    def momentum_coeffs(self, q):
        r"""Coefficients of :math:`A_{\mathbf q}` for this lattice's MPS ordering."""
        return self.lattice.momentum_coeffs(q)

    def __repr__(self):
        return f"LatticeSpinModel({self.name!r}, {self.lattice!r})"


def _heisenberg_terms(bonds, J):
    return _neighbour_terms(bonds, J, J)


def TriangularJ1J2(Lx: int, Ly: int, J1: float = 1.0, J2: float = 0.0,
                   hz: float = 0.0, bc="periodic", order: str = "column",
                   conserve: str = "Sz",
                   require_full_shells: bool = True) -> LatticeSpinModel:
    r""":math:`J_1`-:math:`J_2` Heisenberg antiferromagnet on a triangular lattice.

    Parameters
    ----------
    Lx, Ly : int
        Cluster extent.  ``4 x 4`` is the smallest periodic cluster on which
        every site has all 6 nearest *and* all 6 next-nearest neighbours.
    bc : str or (str, str)
        ``'periodic'`` (torus), ``'cylinder'`` (open x, periodic y), or ``'open'``.
    require_full_shells : bool
        Raise if a periodic cluster is too small for a non-degenerate
        next-nearest-neighbour shell.  Set ``False`` to study such a cluster
        deliberately -- it is still a well-defined frustrated model, just not
        *this* one.
    """
    lat = triangular(Lx, Ly, bc, order)
    if require_full_shells and J2 != 0 and lat.bc == ("periodic", "periodic"):
        c1, c2 = shell_coordination(lat, 1), shell_coordination(lat, 2)
        if c1 != [6] or c2 != [6]:
            raise ValueError(
                f"a {Lx}x{Ly} triangular torus gives coordination {c1} (NN) and "
                f"{c2} (NNN): the next-nearest shell aliases onto itself, so this "
                "cluster does not realise the J1-J2 model. The smallest clean "
                "torus is 4x4; pass require_full_shells=False to override.")
    site = SpinHalfSite(conserve)
    sites = [site] * lat.N
    terms = _heisenberg_terms(lat.bonds(1), J1)
    if J2 != 0:
        terms += _heisenberg_terms(lat.bonds(2), J2)
    if hz != 0:
        terms += [(-hz, [(i, "Sz")]) for i in range(lat.N)]
    return LatticeSpinModel(lat, sites, terms,
                            name=f"TriangularJ1J2({Lx}x{Ly},J1={J1},J2={J2})")


def SquareJ1J2(Lx: int, Ly: int, J1: float = 1.0, J2: float = 0.0,
               hz: float = 0.0, bc="periodic", order: str = "column",
               conserve: str = "Sz") -> LatticeSpinModel:
    r""":math:`J_1`-:math:`J_2` Heisenberg model on a square lattice."""
    from .lattice import square
    lat = square(Lx, Ly, bc, order)
    site = SpinHalfSite(conserve)
    sites = [site] * lat.N
    terms = _heisenberg_terms(lat.bonds(1), J1)
    if J2 != 0:
        terms += _heisenberg_terms(lat.bonds(2), J2)
    if hz != 0:
        terms += [(-hz, [(i, "Sz")]) for i in range(lat.N)]
    return LatticeSpinModel(lat, sites, terms,
                            name=f"SquareJ1J2({Lx}x{Ly},J1={J1},J2={J2})")
