r"""Two-dimensional lattices mapped onto the one-dimensional MPS ordering.

An MPS is a chain, so a 2D model is simulated by choosing a path through the
lattice and letting the couplings become long-ranged along that path.  The MPO
builder inserts the identity strings automatically, so nothing downstream
changes -- but a Trotter (TEBD) splitting no longer exists, and the
imaginary-time evolution has to switch to TDVP.  :class:`SpinChain` reports this
through ``is_nearest_neighbour`` and the driver picks the method accordingly.

Geometry conventions
--------------------
Sites carry integer coordinates :math:`(x, y)` and sit at
:math:`\mathbf r = x\,\mathbf a_1 + y\,\mathbf a_2`.  For the triangular lattice

.. math::
    \mathbf a_1 = (1, 0), \qquad \mathbf a_2 = (\tfrac12, \tfrac{\sqrt3}{2}),

so the six nearest neighbours are :math:`\pm\mathbf a_1`, :math:`\pm\mathbf a_2`,
:math:`\pm(\mathbf a_1-\mathbf a_2)` at distance 1, and the six
next-nearest neighbours are :math:`\pm(\mathbf a_1+\mathbf a_2)`,
:math:`\pm(2\mathbf a_2-\mathbf a_1)`, :math:`\pm(2\mathbf a_1-\mathbf a_2)` at
distance :math:`\sqrt3`.

The reciprocal basis satisfies :math:`\mathbf b_i\cdot\mathbf a_j = 2\pi
\delta_{ij}`, which fixes the allowed momenta on a torus and hence the
plane-wave coefficients of a momentum-resolved probe.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Lattice", "triangular", "square", "chain"]

_SQRT3 = np.sqrt(3.0)

# displacement vectors in *lattice* coordinates, by neighbour shell
_NEIGHBOURS = {
    "triangular": {
        1: [(1, 0), (0, 1), (1, -1)],                 # |r| = 1
        2: [(1, 1), (-1, 2), (2, -1)],                # |r| = sqrt(3)
        3: [(2, 0), (0, 2), (2, -2)],                 # |r| = 2
    },
    "square": {
        1: [(1, 0), (0, 1)],
        2: [(1, 1), (1, -1)],
        3: [(2, 0), (0, 2)],
    },
    "chain": {
        1: [(1, 0)],
        2: [(2, 0)],
        3: [(3, 0)],
    },
}

_BASIS = {
    "triangular": (np.array([1.0, 0.0]), np.array([0.5, _SQRT3 / 2])),
    "square": (np.array([1.0, 0.0]), np.array([0.0, 1.0])),
    "chain": (np.array([1.0, 0.0]), np.array([0.0, 1.0])),
}


class Lattice:
    """A finite lattice plus the path that flattens it into an MPS ordering.

    Parameters
    ----------
    Lx, Ly : int
        Extent along :math:`\\mathbf a_1` and :math:`\\mathbf a_2`.
    geometry : {'triangular', 'square', 'chain'}
    bc : str or (str, str)
        ``'periodic'`` or ``'open'``, per direction.  ``'cylinder'`` is shorthand
        for open along x and periodic along y -- the usual DMRG geometry.
    order : {'column', 'snake'}
        ``'column'`` numbers sites ``x*Ly + y`` (right for a cylinder, since a
        whole ring is contiguous); ``'snake'`` reverses every other column, which
        shortens the couplings when y is open.
    """

    def __init__(self, Lx: int, Ly: int = 1, geometry: str = "triangular",
                 bc="cylinder", order: str = "column"):
        if geometry not in _NEIGHBOURS:
            raise ValueError(f"unknown geometry {geometry!r}; "
                             f"have {sorted(_NEIGHBOURS)}")
        self.Lx, self.Ly, self.geometry = int(Lx), int(Ly), geometry
        if isinstance(bc, str):
            bc = ("open", "periodic") if bc == "cylinder" else (bc, bc)
        self.bc = tuple(bc)
        for b in self.bc:
            if b not in ("open", "periodic"):
                raise ValueError(f"bc must be 'open' or 'periodic', got {b!r}")
        if order not in ("column", "snake"):
            raise ValueError("order must be 'column' or 'snake'")
        self.order = order
        self.N = self.Lx * self.Ly
        self.a1, self.a2 = _BASIS[geometry]
        for d, (n, b) in enumerate(zip((self.Lx, self.Ly), self.bc)):
            if b == "periodic" and 1 < n < 3:
                raise ValueError(
                    f"a periodic direction of length {n} would connect a site to "
                    "its neighbour twice; use length >= 3 or open boundaries")

    # ------------------------------------------------------------------
    def index(self, x: int, y: int) -> int:
        """1D MPS index of the site at lattice coordinates ``(x, y)``."""
        yy = y if (self.order == "column" or x % 2 == 0) else self.Ly - 1 - y
        return x * self.Ly + yy

    def coords(self, i: int) -> tuple[int, int]:
        x, yy = divmod(int(i), self.Ly)
        y = yy if (self.order == "column" or x % 2 == 0) else self.Ly - 1 - yy
        return x, y

    def position(self, i: int) -> np.ndarray:
        """Real-space position of site ``i`` (used for momentum probes)."""
        x, y = self.coords(i)
        return x * self.a1 + y * self.a2

    @property
    def positions(self) -> np.ndarray:
        return np.array([self.position(i) for i in range(self.N)])

    # ------------------------------------------------------------------
    def _shift(self, x: int, y: int, dx: int, dy: int):
        nx, ny = x + dx, y + dy
        for n, val, b in ((self.Lx, nx, self.bc[0]), (self.Ly, ny, self.bc[1])):
            if b == "open" and not (0 <= val < n):
                return None
        return nx % self.Lx, ny % self.Ly

    def bonds(self, shell: int = 1) -> list[tuple[int, int]]:
        """Distinct bonds in a neighbour shell, as sorted 1D index pairs.

        Duplicates from wrapping are removed, and a site is never bonded to
        itself, so small periodic clusters stay well defined.
        """
        seen, out = set(), []
        for x in range(self.Lx):
            for y in range(self.Ly):
                i = self.index(x, y)
                for dx, dy in _NEIGHBOURS[self.geometry][shell]:
                    nb = self._shift(x, y, dx, dy)
                    if nb is None:
                        continue
                    j = self.index(*nb)
                    if i == j:
                        continue
                    key = (min(i, j), max(i, j))
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(key)
        return sorted(out)

    def max_range(self, shell: int = 1) -> int:
        """Longest coupling in MPS index distance -- what sets the MPO width."""
        b = self.bonds(shell)
        return max((j - i for i, j in b), default=0)

    # ------------------------------------------------------------------
    @property
    def reciprocal(self):
        r""":math:`(\mathbf b_1, \mathbf b_2)` with
        :math:`\mathbf b_i\cdot\mathbf a_j = 2\pi\delta_{ij}`."""
        A = np.column_stack([self.a1, self.a2])
        B = 2 * np.pi * np.linalg.inv(A).T
        return B[:, 0], B[:, 1]

    def momentum(self, m1: int, m2: int) -> np.ndarray:
        """Allowed momentum ``(m1/Lx) b1 + (m2/Ly) b2`` on the torus."""
        b1, b2 = self.reciprocal
        return (m1 / self.Lx) * b1 + (m2 / self.Ly) * b2

    def allowed_momenta(self) -> list[tuple[tuple[int, int], np.ndarray]]:
        return [((m1, m2), self.momentum(m1, m2))
                for m1 in range(self.Lx) for m2 in range(self.Ly)]

    def momentum_coeffs(self, q) -> np.ndarray:
        r"""Coefficients of :math:`A_{\mathbf q}=N^{-1/2}\sum_j
        e^{-i\mathbf q\cdot\mathbf r_j}A_j`, ordered by MPS index."""
        q = np.asarray(q, dtype=float)
        return np.exp(-1j * (self.positions @ q)) / np.sqrt(self.N)

    # ------------------------------------------------------------------
    def __repr__(self):
        return (f"Lattice({self.geometry}, {self.Lx}x{self.Ly}={self.N} sites, "
                f"bc={self.bc}, order={self.order!r}, "
                f"NN={len(self.bonds(1))} NNN={len(self.bonds(2))}, "
                f"max_range={self.max_range(2)})")


def triangular(Lx: int, Ly: int, bc="cylinder", order: str = "column") -> Lattice:
    return Lattice(Lx, Ly, "triangular", bc, order)


def square(Lx: int, Ly: int, bc="cylinder", order: str = "column") -> Lattice:
    return Lattice(Lx, Ly, "square", bc, order)


def chain(L: int, bc: str = "open") -> Lattice:
    return Lattice(L, 1, "chain", (bc, "open"))
