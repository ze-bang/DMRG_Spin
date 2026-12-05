"""Lattice layer: one geometry used by every backend and by ED.

A lattice is a Bravais lattice (primitive vectors a1, a2) with a basis, cut to Lx x Ly cells. Boundary conditions:
``open`` (strip), ``cylinder`` (periodic along a2, the circumference), ``torus`` (periodic along both). Sites are
numbered along the MPS path: ``column`` order (x outer, then y, then sublattice; the usual cylinder path) or ``row``
order (y outer, then x, then sublattice). The nearest-neighbour distance is 1 for every lattice.

Neighbour shells are the distances of the infinite lattice; a chain's are along the chain (shell k at distance k:
its a2 only spaces the coordinates). A periodic cluster on which a pair of sites (or a site
with itself) is joined by more than one image within the requested shells *aliases*: its couplings would be
double-counted or self-coupled. Such clusters are refused unless ``allow_alias=True`` (then every image is a bond).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

S3 = np.sqrt(3.0)
TOL = 1e-8

# name: (a1, a2, basis, plaquette templates [(kind, centre in cell, radius, size)], note)
_DEFS = {
    "chain": ((1.0, 0.0), (0.0, 1.0), [(0.0, 0.0)], [], "a1 along the chain; one row (Ly = 1), shells along a1"),
    "square": ((1.0, 0.0), (0.0, 1.0), [(0.0, 0.0)], [("square", (0.5, 0.5), np.sqrt(0.5), 4)], ""),
    "triangular": ((S3 / 2, 0.5), (0.0, 1.0), [(0.0, 0.0)],
                   [("triangle", (S3 / 6, 0.5), 1 / S3, 3), ("triangle", (S3 / 3, 1.0), 1 / S3, 3)],
                   "YC orientation: a2 (a bond direction) runs around the cylinder"),
    "honeycomb": ((1.5, S3 / 2), (0.0, S3), [(0.0, 0.0), (1.0, 0.0)], [("hexagon", (0.5, S3 / 2), 1.0, 6)],
                  "sublattices A, B; a2 runs around the cylinder"),
    "kagome": ((2.0, 0.0), (1.0, S3), [(0.0, 0.0), (1.0, 0.0), (0.5, S3 / 2)],
               [("triangle", (0.5, S3 / 6), 1 / S3, 3), ("triangle", (1.5, -S3 / 6), 1 / S3, 3),
                ("hexagon", (1.5, S3 / 2), 1.0, 6)],
               "YC orientation: a2 (a bond direction) runs around the cylinder"),
}
BOUNDARIES = ("open", "cylinder", "torus")
ONE_D = {"chain"}       # one row: neighbour shells along a1 only (shell k at distance k), boundary "open" in build


class AliasError(ValueError):
    """A periodic cluster joins some pair of sites by more than one image within the requested shells."""


@dataclass
class Lattice:
    kind: str
    Lx: int
    Ly: int
    boundary: str
    order: str
    nshells: int
    coords: list            # MPS index -> (x, y, sublattice)
    positions: np.ndarray   # (N, 2) real-space positions (unwrapped, in the home cell)
    radii: list             # shell radii of the infinite lattice
    bonds: dict             # shell (1-based) -> list of (i, j), i < j
    plaquettes: dict = field(default_factory=dict)    # kind -> list of site tuples
    translations: dict = field(default_factory=dict)  # "Tx"/"Ty" -> permutation list (site i -> perm[i])
    aliases: list = field(default_factory=list)
    plaquette_cells: dict = field(default_factory=dict)  # kind -> the cell (x, y) of each plaquette, as in plaquettes

    @property
    def N(self) -> int:
        return len(self.coords)

    def coordination(self, shell: int) -> float:
        return 2.0 * len(self.bonds.get(shell, [])) / self.N

    def momenta(self) -> dict:
        """Allowed momenta k = 2 pi m / L along each periodic direction (phases of T_x, T_y eigenvalues)."""
        out = {}
        if self.boundary in ("cylinder", "torus"):
            out["Ty"] = [2 * np.pi * m / self.Ly for m in range(self.Ly)]
        if self.boundary == "torus":
            out["Tx"] = [2 * np.pi * m / self.Lx for m in range(self.Lx)]
        return out

    def summary(self) -> dict:
        """What a ModelSpec records about its lattice."""
        return {"kind": self.kind, "Lx": self.Lx, "Ly": self.Ly, "boundary": self.boundary, "order": self.order,
                "N": self.N, "nshells": self.nshells, "radii": [round(r, 10) for r in self.radii],
                "nbonds": {str(k): len(v) for k, v in self.bonds.items()}, "aliased": bool(self.aliases)}


def _shell_radii(a1, a2, basis, nshells, one_d=False):
    a1, a2, basis = np.array(a1), np.array(a2), np.array(basis)
    R = nshells + 3
    d = []
    for s in basis:
        for x, y in itertools.product(range(-R, R + 1), [0] if one_d else range(-R, R + 1)):
            for t in basis:
                r = np.linalg.norm(x * a1 + y * a2 + t - s)
                if r > TOL:
                    d.append(r)
    radii = []
    for r in sorted(d):
        if not radii or r - radii[-1] > 1e-6:
            radii.append(r)
        if len(radii) == nshells:
            break
    return radii


def build(kind: str, Lx: int, Ly: int = 1, boundary: str = "open", order: str = "column", nshells: int = 2,
          allow_alias: bool = False) -> Lattice:
    if kind not in _DEFS:
        raise ValueError(f"unknown lattice {kind!r}; have {sorted(_DEFS)}")
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary must be one of {BOUNDARIES}")
    if order not in ("column", "row"):
        raise ValueError("order must be 'column' or 'row'")
    if kind in ONE_D and (Ly != 1 or boundary != "open"):
        raise ValueError(f"{kind}: one row (Ly = 1) with boundary 'open' (a ring: chain(L, 'ring'))")
    a1, a2, basis, plaq, _ = _DEFS[kind]
    a1, a2, basisv = np.array(a1), np.array(a2), np.array(basis)
    nb = len(basis)
    if order == "column":
        coords = [(x, y, s) for x in range(Lx) for y in range(Ly) for s in range(nb)]
    else:
        coords = [(x, y, s) for y in range(Ly) for x in range(Lx) for s in range(nb)]
    index = {c: k for k, c in enumerate(coords)}
    pos = np.array([x * a1 + y * a2 + basisv[s] for x, y, s in coords])
    radii = _shell_radii(a1, a2, basis, nshells, one_d=kind in ONE_D)
    per_y = boundary in ("cylinder", "torus")
    per_x = boundary == "torus"
    imx = range(-2, 3) if per_x else [0]
    imy = range(-2, 3) if per_y else [0]
    shifts = [m * Lx * a1 + n * Ly * a2 for m in imx for n in imy]
    rmax = radii[-1] + 1e-6
    bonds = {k + 1: [] for k in range(nshells)}
    aliases = []
    N = len(coords)
    for i in range(N):
        for j in range(i, N):
            hits = []
            for sh in shifts:
                r = np.linalg.norm(pos[j] + sh - pos[i])
                if TOL < r < rmax:
                    hits.append(next(k for k, rk in enumerate(radii) if abs(r - rk) < 1e-6) + 1)
            if len(hits) > 1 or (i == j and hits):
                aliases.append((i, j, sorted(hits)))
            if i != j:
                for k in hits:
                    bonds[k].append((i, j))
    if aliases and not allow_alias:
        raise AliasError(f"{kind} {Lx}x{Ly} {boundary}: {len(aliases)} site pairs joined by several images within "
                         f"{nshells} shells, e.g. {aliases[:3]} (pass allow_alias=True to keep every image)")
    lat = Lattice(kind, Lx, Ly, boundary, order, nshells, coords, pos, radii, bonds, aliases=aliases)
    # plaquettes: sites at the template radius from each centre, complete ones only
    for pk, centre, rad, size in plaq:
        for x, y in itertools.product(range(Lx), range(Ly)):
            c = x * a1 + y * a2 + np.array(centre)
            members = set()
            for sh in shifts:
                d = np.linalg.norm(pos + sh - c, axis=1)
                members.update(np.nonzero(np.abs(d - rad) < 1e-6)[0].tolist())
            if len(members) == size:
                lat.plaquettes.setdefault(pk, []).append(tuple(sorted(members)))
                lat.plaquette_cells.setdefault(pk, []).append((x, y))
    for name, (dx, dy, on) in {"Ty": (0, 1, per_y), "Tx": (1, 0, per_x)}.items():
        if on:
            lat.translations[name] = [index[((x + dx) % Lx, (y + dy) % Ly, s)] for x, y, s in coords]
    return lat


def chain(L, boundary="open", nshells=2, **kw):
    """Open chain, or a ring (``boundary="ring"``). Shell k joins sites k apart: L - k bonds open, L on a ring."""
    if boundary == "open":
        return build("chain", L, 1, "open", nshells=nshells, **kw)
    if boundary in ("ring", "periodic"):
        return _periodic_chain(L, nshells, **kw)
    raise ValueError("chain boundary must be 'open' or 'ring'")


def _periodic_chain(L, nshells, **kw):
    # a ring is the chain with a1 periodic: the torus with Ly = 1 would alias a2, so build it directly
    lat = build("chain", L, 1, "open", nshells=nshells, **kw)
    bonds = {k: [] for k in lat.bonds}
    aliases = []
    for i in range(L):
        for j in range(i + 1, L):
            hits = [k for k in range(1, nshells + 1) for d in (j - i, L - (j - i)) if d == k]
            if len(hits) > 1:
                aliases.append((i, j, hits))
            for k in hits:
                bonds[k].append((i, j))
    if aliases and not kw.get("allow_alias", False):
        raise AliasError(f"ring of {L}: pairs joined twice within {nshells} shells: {aliases[:3]}")
    lat.bonds, lat.boundary, lat.aliases = bonds, "ring", aliases
    lat.translations["Tx"] = [(i + 1) % L for i in range(L)]
    return lat


def square(Lx, Ly, boundary="open", **kw):
    return build("square", Lx, Ly, boundary, **kw)


def triangular(Lx, Ly, boundary="cylinder", **kw):
    return build("triangular", Lx, Ly, boundary, **kw)


def honeycomb(Lx, Ly, boundary="cylinder", **kw):
    return build("honeycomb", Lx, Ly, boundary, **kw)


def kagome(Lx, Ly, boundary="cylinder", **kw):
    return build("kagome", Lx, Ly, boundary, **kw)


# ---- geometry helpers: orientation, kagome bow-ties and winding cuts, unit cells of infinite cylinders -------------
def displacement(lat: Lattice, i: int, j: int) -> np.ndarray:
    """The shortest vector from site i to site j over the periodic images of the cluster."""
    a1, a2 = np.array(_DEFS[lat.kind][0]), np.array(_DEFS[lat.kind][1])
    mx = (-1, 0, 1) if lat.boundary == "torus" else (0,)
    my = (-1, 0, 1) if lat.boundary in ("cylinder", "torus") else (0,)
    cands = [lat.positions[j] + m * lat.Lx * a1 + n * lat.Ly * a2 - lat.positions[i] for m in mx for n in my]
    return min(cands, key=lambda d: float(np.linalg.norm(d)))


def winding(lat: Lattice, i: int, j: int) -> int:
    """How many times the shortest path from site i to site j crosses the seam of the periodic a2 direction (+1:
    upward, along +a2; 0 for a path that stays inside, or on an open strip)."""
    if lat.boundary not in ("cylinder", "torus"):
        return 0
    a2 = np.array(_DEFS[lat.kind][1])
    mx = (-1, 0, 1) if lat.boundary == "torus" else (0,)
    a1 = np.array(_DEFS[lat.kind][0])
    r0 = lat.positions[j] - lat.positions[i]
    d = sorted((float(np.linalg.norm(r0 + m * lat.Lx * a1 + n * lat.Ly * a2)), n) for m in mx for n in (-1, 0, 1))
    if d[1][0] - d[0][0] < 1e-9 and d[1][1] != d[0][1]:
        raise AliasError(f"winding: sites {i} and {j} are equally far both ways around the cylinder (Ly = {lat.Ly})")
    return d[0][1]


def circumference_coordinate(lat: Lattice) -> list:
    """Each site's coordinate v along a2 in units of |a2| (position = u a1 + v a2), in [0, Ly)."""
    A = np.array([_DEFS[lat.kind][0], _DEFS[lat.kind][1]]).T
    return [float(v) % lat.Ly for v in np.round(np.linalg.solve(A, lat.positions.T)[1], 12)]


def rotation(lat: Lattice, order: int, centre=None) -> list:
    """Rotation of a torus by 2 pi / order about ``centre`` (default: a hexagon centre on the kagome lattice, a site
    otherwise) as a permutation: the spin of site i moves to site perm[i]. Raises if it is not a symmetry."""
    if lat.boundary != "torus":
        raise ValueError("rotation: tori only")
    if centre is None:
        centre = next((c for k, c, _, _ in _DEFS[lat.kind][3] if k == "hexagon"), (0.0, 0.0)) \
            if lat.kind == "kagome" else (0.0, 0.0)
    t = 2 * np.pi / order
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    new = (lat.positions - np.array(centre)) @ R.T + np.array(centre)
    A = np.array([lat.Lx * np.array(_DEFS[lat.kind][0]), lat.Ly * np.array(_DEFS[lat.kind][1])]).T
    perm = []
    for r in new:
        f = np.linalg.solve(A, (r - lat.positions).T).T
        hit = np.nonzero(np.abs(f - np.round(f)).max(axis=1) < 1e-6)[0]
        if len(hit) != 1:
            raise ValueError(f"rotation by 2 pi / {order} is not a symmetry of this {lat.kind} {lat.Lx} x {lat.Ly} torus")
        perm.append(int(hit[0]))
    if sorted(perm) != list(range(lat.N)):
        raise ValueError("rotation: not a permutation")
    return perm


def ccw(lat: Lattice, tri) -> tuple:
    """A triangle of sites written counter-clockwise (by the shortest images)."""
    a, b, c = tri
    u, v = displacement(lat, a, b), displacement(lat, a, c)
    return (a, b, c) if u[0] * v[1] - u[1] * v[0] > 0 else (a, c, b)


def kagome_bowties(lat: Lattice) -> list:
    """Kagome bow-ties (c, a1, b1, a2, b2): a site c with its two complete triangles, each written counter-clockwise
    as (a, b, c). The ring move of the bow-tie is S+_a1 S-_b1 S+_a2 S-_b2 (cylinders and tori: every site has one)."""
    if lat.kind != "kagome":
        raise ValueError("kagome_bowties: kagome lattices only")
    at = [[] for _ in range(lat.N)]
    for t in lat.plaquettes.get("triangle", []):
        t = ccw(lat, t)
        for k in range(3):
            at[t[(k + 2) % 3]].append((t[k], t[(k + 1) % 3]))
    return [(c, at[c][0][0], at[c][0][1], at[c][1][0], at[c][1][1]) for c in range(lat.N) if len(at[c]) == 2]


def _site_hexagon_columns(lat: Lattice) -> list:
    out = [[] for _ in range(lat.N)]
    for (x, _), ids in zip(lat.plaquette_cells.get("hexagon", []), lat.plaquettes.get("hexagon", [])):
        for s in ids:
            out[s].append(x)
    return out


def kagome_cut_in_column(lat: Lattice, x: int) -> list:
    """Sites of column x (column order) whose two hexagons lie in different hexagon columns: a cut around the
    cylinder between hexagon columns x - 1 and x. With hexagons holding fixed S^z, prod(2 S^z) over the cut is a
    winding parity, conserved by every bow-tie ring move. Hexagon column = the cell x of the hexagon's centre."""
    if lat.order != "column":
        raise ValueError("column order only")
    hc = _site_hexagon_columns(lat)
    return [s for s in range(lat.N) if lat.coords[s][0] == x and len(hc[s]) == 2 and hc[s][0] != hc[s][1]]


def kagome_cut_between(lat: Lattice, ic: int) -> list:
    """Sites whose two hexagons lie on opposite sides of the boundary between hexagon columns ic and ic + 1."""
    hc = _site_hexagon_columns(lat)
    return sorted(s for s in range(lat.N) if len(hc[s]) == 2 and (hc[s][0] <= ic) != (hc[s][1] <= ic)
                  and abs(hc[s][0] - hc[s][1]) == 1)


def window_plaquettes(lat: Lattice, kind: str, start: int, cell: int) -> list:
    """Plaquettes of a long strip whose smallest site lies in [start, start + cell), shifted by -start: the
    plaquettes of one unit cell of an infinite MPS cut from the strip (sites may extend into later cells)."""
    return [tuple(s - start for s in p) for p in lat.plaquettes.get(kind, []) if start <= min(p) < start + cell]


def kagome_hexagons(lat: Lattice, partial: bool = True) -> list:
    """Kagome hexagons as sorted site tuples. ``partial``: also the hexagons cut by an open edge (centres one cell
    beyond the cluster on each open side), as the sites of the hexagon that the cluster holds (2 to 5 of them);
    ``lat.plaquettes["hexagon"]`` has the complete ones only. Every pair of sites of a kagome lattice that shares a
    hexagon (nearest, second and hexagon-diagonal neighbours) lies in exactly one hexagon of the infinite lattice,
    so the partial hexagons are what keeps the edge pairs of a hexagon-sum Hamiltonian on an open cluster."""
    if lat.kind != "kagome":
        raise ValueError("kagome_hexagons: kagome lattices only")
    a1, a2, _, plaq, _ = _DEFS["kagome"]
    a1, a2 = np.array(a1), np.array(a2)
    centre, rad = next((np.array(c), r) for k, c, r, _ in plaq if k == "hexagon")
    per_x = lat.boundary == "torus"
    per_y = lat.boundary in ("cylinder", "torus")
    xs = range(lat.Lx) if per_x or not partial else range(-1, lat.Lx + 1)
    ys = range(lat.Ly) if per_y or not partial else range(-1, lat.Ly + 1)
    shifts = [m * lat.Lx * a1 + n * lat.Ly * a2 for m in ((-1, 0, 1) if per_x else (0,))
              for n in ((-1, 0, 1) if per_y else (0,))]
    out = []
    for x, y in itertools.product(xs, ys):
        c = x * a1 + y * a2 + centre
        members = set()
        for sh in shifts:
            d = np.linalg.norm(lat.positions + sh - c, axis=1)
            members.update(np.nonzero(np.abs(d - rad) < 1e-6)[0].tolist())
        if len(members) == 6 or (partial and len(members) >= 2):
            out.append(tuple(sorted(members)))
    return out


def reciprocal(lat: Lattice) -> tuple:
    """Reciprocal vectors (b1, b2) of the lattice's primitive vectors, a_i . b_j = 2 pi delta_ij."""
    a1, a2 = np.array(_DEFS[lat.kind][0]), np.array(_DEFS[lat.kind][1])
    A = np.array([a1, a2])
    B = 2 * np.pi * np.linalg.inv(A).T
    return B[0], B[1]


def cluster_momenta(lat: Lattice) -> list:
    """The momenta q = (m / Lx) b1 + (n / Ly) b2, m < Lx, n < Ly, with their labels (m, n): along a periodic direction
    the allowed ones; along an open direction the same grid (a convention, there q is not a quantum number)."""
    b1, b2 = reciprocal(lat)
    return [((m, n), m / lat.Lx * b1 + n / lat.Ly * b2) for m in range(lat.Lx) for n in range(lat.Ly)]
