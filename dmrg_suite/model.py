"""Model layer: one ModelSpec, checked before any backend sees it.

JSON form (``spec = "dmrg_suite.model/1"``)::

    {"spec": ..., "name": ..., "N": 24, "sites": {"type": "spin", "S": 0.5},
     "terms": [{"c": [re, im], "ops": [["Sz", 0], ["Sz", 1]]}, ...],
     "symmetry": ["U1:Sz", "SU2"], "lattice": {...}, "params": {...}}

A term is ``c * op_1[site_1] op_2[site_2] ...`` (any range, any number of bodies; the rightmost factor acts first).
Operators: Sz, Sp, Sm, Sx, Sy, Id, spin-S matrices with hbar = 1 (Sz = +-1/2 for S = 1/2, not Pauli matrices).
The SHA-256 of the canonical JSON is the model hash recorded with every result.

Infinite MPS (``"bc": "infinite"``): ``N`` is the unit cell of the MPS and the Hamiltonian is the sum of the terms
translated by every multiple of ``N``. Each term's smallest site lies in [0, N); its other sites may lie beyond the
cell (site N + k is site k of the next cell). The key ``bc`` appears in the JSON only for infinite specs, so finite
specs keep the hashes they had before infinite specs existed. ``to_infinite`` cuts a cell out of a finite spec built on a long open strip, ``tile``
wraps an infinite spec onto a finite ring of cells (for exact diagonalization).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

SPEC = "dmrg_suite.model/1"
OPS = ("Sz", "Sp", "Sm", "Sx", "Sy", "Id")
DSZ = {"Sz": 0, "Sp": 1, "Sm": -1, "Id": 0}
CTOL = 1e-14


class SymmetryError(ValueError):
    """A declared symmetry is not a symmetry of the terms."""


@dataclass
class ModelSpec:
    N: int
    terms: list                                   # [(complex, ((op, site), ...)), ...]
    sites: dict = field(default_factory=lambda: {"type": "spin", "S": 0.5})
    symmetry: list = field(default_factory=list)  # subset of ["U1:Sz", "SU2"]
    lattice: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    name: str = ""
    bc: str = "finite"                            # "finite" | "infinite" (N = MPS unit cell)

    @property
    def infinite(self) -> bool:
        return self.bc == "infinite"

    # ---- serialisation ------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = {"spec": SPEC, "name": self.name, "N": int(self.N), "sites": self.sites,
             "terms": [{"c": [float(np.real(c)), float(np.imag(c))], "ops": [[o, int(s)] for o, s in ops]}
                       for c, ops in self.terms],
             "symmetry": list(self.symmetry), "lattice": self.lattice, "params": self.params}
        if self.bc != "finite":        # absent for finite specs: their hashes stay unchanged
            d["bc"] = self.bc
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, d: dict) -> "ModelSpec":
        if d.get("spec") != SPEC:
            raise ValueError(f"not a {SPEC} document (spec = {d.get('spec')!r})")
        terms = []
        for t in d["terms"]:
            c = t["c"]
            c = complex(c[0], c[1]) if isinstance(c, (list, tuple)) else complex(c)
            terms.append((c, tuple((str(o), int(s)) for o, s in t["ops"])))
        return cls(N=int(d["N"]), terms=terms, sites=d.get("sites", {"type": "spin", "S": 0.5}),
                   symmetry=list(d.get("symmetry", [])), lattice=d.get("lattice", {}),
                   params=d.get("params", {}), name=d.get("name", ""), bc=d.get("bc", "finite"))

    @classmethod
    def from_json(cls, s: str) -> "ModelSpec":
        return cls.from_dict(json.loads(s))

    def save(self, path):
        with open(path, "w") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path) -> "ModelSpec":
        with open(path) as f:
            return cls.from_json(f.read())

    def hash(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    @property
    def mixed_S(self) -> bool:
        """True when ``sites["S"]`` is a list with more than one value (one S per site)."""
        S = self.sites.get("S", 0.5)
        return isinstance(S, (list, tuple)) and len({float(x) for x in S}) > 1

    @property
    def S(self) -> float:
        """The spin length of every site; ValueError for a spec with mixed S (use ``S_list``)."""
        S = self.sites.get("S", 0.5)
        if isinstance(S, (list, tuple)):
            if self.mixed_S:
                raise ValueError("this spec has mixed S: use S_list")
            return float(S[0])
        return float(S)

    @property
    def S_list(self) -> list:
        """S of each site (of the unit cell for an infinite spec)."""
        S = self.sites.get("S", 0.5)
        return [float(x) for x in S] if isinstance(S, (list, tuple)) else [float(S)] * int(self.N)

    def validate(self):
        if self.sites.get("type") != "spin":
            raise ValueError("only spin sites are supported (sites = {'type': 'spin', 'S': ...})")
        S = self.sites.get("S", 0.5)
        if isinstance(S, (list, tuple)) and len(S) != self.N:
            raise ValueError(f"sites.S lists {len(S)} values for N = {self.N}")
        for x in (S if isinstance(S, (list, tuple)) else [S]):   # any S = 1/2, 1, 3/2, ...
            t = 2 * float(x)
            if not (t >= 1 and abs(t - round(t)) < 1e-12 and t <= 40):
                raise ValueError(f"S = {x!r} is not a half-integer between 1/2 and 20")
        if self.bc not in ("finite", "infinite"):
            raise ValueError(f"bc must be 'finite' or 'infinite', not {self.bc!r}")
        for c, ops in self.terms:
            for o, s in ops:
                if o not in OPS:
                    raise ValueError(f"unknown operator {o!r}; allowed {OPS}")
                if self.infinite:
                    if s < 0:
                        raise ValueError(f"site {s} < 0 in an infinite spec")
                elif not 0 <= s < self.N:
                    raise ValueError(f"site {s} out of range for N = {self.N}")
            if self.infinite and ops and not min(s for _, s in ops) < self.N:
                raise ValueError(f"term {c} {ops}: its smallest site must lie in the unit cell [0, {self.N})")
        for sym in self.symmetry:
            if sym not in ("U1:Sz", "SU2"):
                raise ValueError(f"unknown symmetry {sym!r}")


def sector_states(S_list, twoSz=None, multiplets=False) -> int:
    """The number of states of the spins ``S_list`` (one S per site) with 2 S^z_total = ``twoSz``, or of the whole
    space (``twoSz`` None); with ``multiplets``, the number of SU(2) multiplets of total spin ``twoSz`` / 2 (the
    states of ``twoSz`` less those of ``twoSz`` + 2). Exact integers, by the recursion of spin_model's
    ``ed.sector_dim`` over the sites (the count of a long chain is astronomically large; it stays exact)."""
    twoS = [int(round(2 * s)) for s in S_list]
    tot = sum(twoS)
    if twoSz is None:
        n = 1
        for t in twoS:
            n *= t + 1
        return n

    def count(m):
        K2 = tot - int(m)
        if K2 % 2 or K2 < 0 or K2 > 2 * tot:
            return 0
        K = min(K2 // 2, tot - K2 // 2)         # flipping every spin maps 2 S^z = m to -m: count the fewer flips
        ways = np.zeros(K + 1, dtype=object)     # ways[j]: states of the sites so far with j spin flips
        ways[0] = 1
        for t in twoS:
            new = np.zeros(K + 1, dtype=object)
            for k in range(min(t, K) + 1):
                new[k:] += ways[:K + 1 - k]
            ways = new
        return int(ways[K])
    if multiplets:
        return count(twoSz) - count(int(twoSz) + 2) if twoSz >= 0 else 0
    return count(twoSz)


# ---- canonical form ---------------------------------------------------------------------------------------------
def canonical_terms(spec: ModelSpec):
    """Expand Sx, Sy into Sp, Sm; drop Id; order factors by site (factors on one site keep their order); merge equal
    terms and drop |c| < 1e-14. Returns (terms, constant) with terms = [(c, ((op, site), ...))]."""
    spec.validate()
    acc = {}
    expand = {"Sx": [(0.5, "Sp"), (0.5, "Sm")], "Sy": [(-0.5j, "Sp"), (0.5j, "Sm")]}
    for c, ops in spec.terms:
        partial = [(complex(c), [])]
        for o, s in ops:
            if o == "Id":
                continue
            choices = expand.get(o, [(1.0, o)])
            partial = [(pc * f, pl + [(oo, s)]) for pc, pl in partial for f, oo in choices]
        for pc, pl in partial:
            key = tuple(sorted(pl, key=lambda t: t[1]))   # stable: same-site order kept
            acc[key] = acc.get(key, 0.0) + pc
    const = acc.pop((), 0.0)
    terms = [(c, k) for k, c in acc.items() if abs(c) > CTOL]
    terms.sort(key=lambda t: ([s for _, s in t[1]], [o for o, _ in t[1]]))
    return terms, complex(const)


def merged_site_ops(ops):
    """((op, site), ...) -> [(site, (op, op, ...))] with the factors on each site grouped, sites ascending."""
    out = []
    for o, s in ops:
        if out and out[-1][0] == s:
            out[-1] = (s, out[-1][1] + (o,))
        else:
            out.append((s, (o,)))
    return out


def check_u1(spec: ModelSpec):
    """Symbolic S^z conservation: every canonical term changes S^z by 0."""
    terms, _ = canonical_terms(spec)
    bad = [t for t in terms if sum(DSZ[o] for o, _ in t[1]) != 0]
    if bad:
        raise SymmetryError(f"{len(bad)} terms change S^z, e.g. {bad[:3]}")


def heisenberg_pairs(spec: ModelSpec, tol: float = 1e-12) -> dict:
    """If H = sum_{i<j} J_ij S_i . S_j (+ const), return {(i, j): J_ij}; else raise SymmetryError (SU(2) check)."""
    terms, _ = canonical_terms(spec)
    pairs = {}
    for c, ops in terms:
        if len(ops) != 2 or ops[0][1] == ops[1][1]:
            raise SymmetryError(f"SU2: term {c} {ops} is not a two-site S.S part")
        key = (ops[0][1], ops[1][1])
        pairs.setdefault(key, {})[(ops[0][0], ops[1][0])] = c
    out = {}
    for key, d in pairs.items():
        J = d.get(("Sz", "Sz"), 0.0)
        ok = set(d) <= {("Sz", "Sz"), ("Sp", "Sm"), ("Sm", "Sp")} and abs(np.imag(J)) < tol \
            and abs(d.get(("Sp", "Sm"), 0.0) - J / 2) < tol and abs(d.get(("Sm", "Sp"), 0.0) - J / 2) < tol
        if not ok:
            raise SymmetryError(f"SU2: pair {key} is not J S_i.S_j: {d}")
        out[key] = float(np.real(J))
    return out


def check_symmetry(spec: ModelSpec, symmetry: str | None):
    """Refuse a run whose requested symmetry is not declared by the spec or not satisfied by its terms."""
    if symmetry in (None, "none"):
        return
    if symmetry not in spec.symmetry:
        raise SymmetryError(f"symmetry {symmetry!r} requested but the spec declares {spec.symmetry}")
    if symmetry == "U1:Sz":
        check_u1(spec)
    elif symmetry == "SU2":
        check_u1(spec)
        heisenberg_pairs(spec)
    else:
        raise SymmetryError(f"unknown symmetry {symmetry!r}")


# ---- builders ---------------------------------------------------------------------------------------------------
def xxz_terms(bonds, Jxy, Jz):
    t = []
    for i, j in bonds:
        if Jz:
            t.append((complex(Jz), (("Sz", i), ("Sz", j))))
        if Jxy:
            t.append((complex(0.5 * Jxy), (("Sp", i), ("Sm", j))))
            t.append((complex(0.5 * Jxy), (("Sm", i), ("Sp", j))))
    return t


def ss_terms(i, j, c=1.0):
    return [(c, (("Sz", i), ("Sz", j))), (0.5 * c, (("Sp", i), ("Sm", j))), (0.5 * c, (("Sm", i), ("Sp", j)))]


def j_xxz(lat, J=(1.0,), Delta=1.0, name=None) -> ModelSpec:
    """sum_shells J_k sum_<ij>_k [S^x S^x + S^y S^y + Delta S^z S^z] on a lattice.Lattice (shell k = k-th neighbours)."""
    if len(J) > lat.nshells:
        raise ValueError(f"lattice built with {lat.nshells} shells, {len(J)} couplings given")
    terms = []
    for k, Jk in enumerate(J, start=1):
        terms += xxz_terms(lat.bonds[k], Jk, Delta * Jk)
    sym = ["U1:Sz"] + (["SU2"] if Delta == 1.0 else [])
    return ModelSpec(N=lat.N, terms=terms, symmetry=sym, lattice=lat.summary(),
                     params={"J": list(J), "Delta": Delta},
                     name=name or f"{lat.kind}_J{'-'.join(map(str, J))}_D{Delta}")


def bond_list(N, bonds, symmetry=("U1:Sz", "SU2"), name="bonds") -> ModelSpec:
    """Heisenberg model from an explicit [(i, j, J), ...] list."""
    terms = []
    for i, j, J in bonds:
        terms += ss_terms(int(i), int(j), complex(J))
    return ModelSpec(N=N, terms=terms, symmetry=list(symmetry), name=name, params={"nbonds": len(bonds)})


def aklt_chain(L) -> ModelSpec:
    """Spin-1 AKLT chain, open: sum_i [S_i.S_{i+1} + (1/3)(S_i.S_{i+1})^2]. E0 = -2/3 (L-1) exactly."""
    terms = []
    for i in range(L - 1):
        ss = ss_terms(i, i + 1)
        terms += ss
        terms += [(a * b / 3.0, (oa[0], ob[0], oa[1], ob[1])) for a, oa in ss for b, ob in ss]
    return ModelSpec(N=L, terms=terms, sites={"type": "spin", "S": 1.0}, symmetry=["U1:Sz"],
                     lattice={"kind": "chain", "Lx": L, "boundary": "open", "N": L}, params={"model": "AKLT"},
                     name=f"aklt_L{L}")


def majumdar_ghosh_chain(L) -> ModelSpec:
    """Open Majumdar-Ghosh chain written as a sum of L-2 triangle terms, so the end nearest-neighbour bonds are 1/2:
    H = sum_t (1/2)(S_t.S_{t+1} + S_{t+1}.S_{t+2} + S_t.S_{t+2}); every triangle term is >= -3/8 and the dimer states
    reach it, so E0 = -3/8 (L - 2) exactly (the bulk value -3/8 per site)."""
    acc = {}
    for t in range(L - 2):
        for i, j in ((t, t + 1), (t + 1, t + 2), (t, t + 2)):
            acc[(i, j)] = acc.get((i, j), 0.0) + 0.5
    terms = [x for (i, j), J in sorted(acc.items()) for x in ss_terms(i, j, complex(J))]
    return ModelSpec(N=L, terms=terms, symmetry=["U1:Sz", "SU2"],
                     lattice={"kind": "chain", "Lx": L, "boundary": "open", "N": L}, params={"model": "MG"},
                     name=f"mg_L{L}")


def _flux(lat, phi):
    """Phase picked up by an up-spin that hops from site ``a`` to site ``b`` when a flux phi threads the cylinder (or
    torus), as a function of (a, b): e^{i phi n}, n = times the hop crosses the seam of the a2 direction
    (``lattice.winding``). phi is reduced modulo 2 pi, so H(phi + 2 pi) is H(phi) term by term."""
    from .lattice import winding
    phi = float(phi) % (2 * np.pi)
    if phi == 0.0:
        return lambda *hops: 1.0
    return lambda *hops: complex(np.exp(1j * phi * sum(winding(lat, a, b) for a, b in hops)))


def bfg_kagome(lat, J=1.0, Delta=1.0, h=0.0, name=None, phi=0.0) -> ModelSpec:
    """Balents-Fisher-Girvin model on a kagome lattice.Lattice, in pair form:

        H = (J/2) sum_<ij> (S+_i S-_j + S-_i S+_j) + Delta sum_{i<j in a common hexagon} S^z_i S^z_j - h sum_i S^z_i,

    the XY part on nearest-neighbour bonds, the Ising part on every pair of sites that shares a hexagon (nearest,
    second and hexagon-diagonal neighbours), each pair once. Open edges keep the pairs of the hexagons they cut
    (``lattice.kagome_hexagons(partial=True)``). Where every hexagon is complete (a torus) this is
    (J/2) sum (...) + (Delta/2) sum_hex (S^z_hex)^2 - Delta N / 4 - h sum S^z. U(1) only: the Ising pairs beyond
    nearest neighbours have no XY partner, so SU(2) never holds. ``phi``: a flux through the cylinder (or torus): an
    up-spin carried once around the a2 direction picks up e^{i phi} (the phase sits on the bonds that cross the seam)."""
    if lat.kind != "kagome":
        raise ValueError("bfg_kagome: kagome lattices only")
    from .lattice import kagome_hexagons
    pairs = sorted({(a, b) for hx in kagome_hexagons(lat, partial=True) for k, a in enumerate(hx) for b in hx[k + 1:]})
    hop = xxz_terms(lat.bonds[1], J, 0.0)
    if phi:
        ph = _flux(lat, phi)       # S+_i S-_j carries an up-spin from j to i
        hop = [t for i, j in lat.bonds[1] for t in ((0.5 * J * ph((j, i)), (("Sp", i), ("Sm", j))),
                                                    (0.5 * J * ph((i, j)), (("Sm", i), ("Sp", j))))]
    terms = hop + [(complex(Delta), (("Sz", i), ("Sz", j))) for i, j in pairs]
    if h:
        terms += [(complex(-h), (("Sz", i),)) for i in range(lat.N)]
    params = {"model": "BFG", "J": J, "Delta": Delta, "h": h, "n_ising_pairs": len(pairs)}
    if phi:
        params["phi"] = float(phi)
    return ModelSpec(N=lat.N, terms=terms, symmetry=["U1:Sz"], lattice=lat.summary(), params=params,
                     name=name or f"bfg_{lat.kind}_{lat.Lx}x{lat.Ly}{lat.boundary[0]}_J{J}_D{Delta}_h{h}"
                     + (f"_phi{phi:.6g}" if phi else ""))


def bfg_ring(lat, U=6.0, A=-0.5, A_dn=None, dz=0.5, phi=0.0, name=None) -> ModelSpec:
    """The Ising limit (Delta -> infinity) of the Balents-Fisher-Girvin model ``bfg_kagome``, in units of J^2 / Delta:
    second-order perturbation theory in J inside the manifold where every hexagon has S^z = 0,

        H = sum_c [A(S^z_c) F_c + h.c.] + dz sum_<ij> S^z_i S^z_j + U sum_hex (S^z_hex)^2 - (3/2) U N_hex,

    F_c = S+_a1 S-_b1 S+_a2 S-_b2 the ring move of the bow-tie centred on site c (``lattice.kagome_bowties``). The BFG
    values are A = -1/2 (whatever S^z_c is) and dz = 1/2 (a constant -1/8 per bond is dropped). A complex ``A`` for an
    up centre spin and ``A_dn`` for a down one describe a chiral hop in the parent model. F_c conserves every S^z_hex,
    so the penalty U only keeps a variational state inside the manifold. Also conserved: the winding parity W = the
    product of 2 S^z over a cut around the cylinder (``lattice.kagome_cut_in_column``), and the S^z dipole moment
    around the cylinder (the two up-moving spins of a bow-tie are mirror images through c, as are the two others), so
    a flux phi is a pure gauge transformation here (``flux_gauge``): no energy depends on it."""
    if lat.kind != "kagome":
        raise ValueError("bfg_ring: kagome lattices only")
    from .lattice import kagome_bowties
    Au, Ad = complex(A), complex(A if A_dn is None else A_dn)
    terms = [(complex(dz), (("Sz", i), ("Sz", j))) for i, j in lat.bonds[1]]
    for hx in lat.plaquettes.get("hexagon", []):
        terms += [(complex(2 * U), (("Sz", x), ("Sz", y))) for k, x in enumerate(hx) for y in hx[k + 1:]]
    a, b = (Au + Ad) / 2, Au - Ad          # A(S^z_c) = a + b S^z_c
    ph = _flux(lat, phi)
    for c, a1, b1, a2, b2 in kagome_bowties(lat):
        F = (("Sp", a1), ("Sm", b1), ("Sp", a2), ("Sm", b2))
        Fd = (("Sm", a1), ("Sp", b1), ("Sm", a2), ("Sp", b2))
        z = ph((b1, a1), (b2, a2))
        terms += [(a * z, F), (np.conj(a * z), Fd)]
        if b:
            terms += [(b * z, (("Sz", c),) + F), (np.conj(b * z), (("Sz", c),) + Fd)]
    params = {"model": "BFG ring", "U": U, "A_up": [Au.real, Au.imag], "A_dn": [Ad.real, Ad.imag], "dz": dz}
    if phi:
        params["phi"] = float(phi)
    return ModelSpec(N=lat.N, terms=terms, symmetry=["U1:Sz"], lattice=lat.summary(), params=params,
                     name=name or f"bfg_ring_{lat.Lx}x{lat.Ly}{lat.boundary[0]}_U{U}" + (f"_phi{phi:.6g}" if phi else ""))


def remove_sites(spec: ModelSpec, sites, name=None) -> ModelSpec:
    """The spec with the given sites removed (every term touching one dropped; the others renumbered in order),
    e.g. a cylinder with one site taken off each end, which changes its topological sector (finite specs only)."""
    if spec.infinite:
        raise ValueError("remove_sites: finite specs only")
    gone = sorted({int(s) for s in sites})
    if any(not 0 <= s < spec.N for s in gone):
        raise ValueError("remove_sites: site out of range")
    keep = [s for s in range(spec.N) if s not in set(gone)]
    new = {s: k for k, s in enumerate(keep)}
    terms = [(c, tuple((o, new[s]) for o, s in ops)) for c, ops in spec.terms
             if all(s in new for _, s in ops)]
    lat = dict(spec.lattice, removed_sites=gone, N=len(keep))
    return ModelSpec(N=len(keep), terms=terms, sites=dict(spec.sites), symmetry=list(spec.symmetry), lattice=lat,
                     params=dict(spec.params), name=name or f"{spec.name}_minus{len(gone)}")


# ---- infinite MPS: cut a unit cell out of a long strip, wrap a cell onto a ring ------------------------------------
def to_infinite(spec: ModelSpec, start: int, cell: int, lattice: dict | None = None, name: str | None = None,
                check: bool = True) -> ModelSpec:
    """The infinite spec whose unit cell is sites [start, start + cell) of a finite spec built on a long open strip
    (sites numbered along the strip, e.g. column by column on a cylinder). A term is kept once, by its smallest site
    (shifted by -start); its other sites may lie in later cells. ``check`` compares the cell [start, start + cell)
    with the next one [start + cell, start + 2 cell): their terms must agree after the shift, else the strip is too
    short on one side for the term range (an edge of the strip shows up as missing terms)."""
    terms, const = canonical_terms(spec)
    if abs(const) > CTOL:
        raise ValueError("to_infinite: the strip has a constant term; it has no per-cell meaning")

    def window(w0):
        out = {}
        for c, ops in terms:
            if w0 <= min(s for _, s in ops) < w0 + cell:
                key = tuple((o, s - w0) for o, s in ops)
                out[key] = out.get(key, 0.0) + c
        return out
    kept = window(start)
    if check:
        nxt = window(start + cell)
        bad = set(kept) ^ set(nxt)
        bad |= {k for k in set(kept) & set(nxt) if abs(kept[k] - nxt[k]) > 1e-12}
        if bad:
            raise ValueError(f"to_infinite: cells at {start} and {start + cell} differ in {len(bad)} terms "
                             f"(e.g. {sorted(bad)[:2]}); build a longer strip or move the window inward")
    lat = dict(lattice if lattice is not None else spec.lattice)
    return ModelSpec(N=cell, terms=[(c, k) for k, c in kept.items()], sites=dict(spec.sites),
                     symmetry=list(spec.symmetry), lattice=lat, params=dict(spec.params),
                     name=name or f"{spec.name}_inf{cell}", bc="infinite")


def tile(spec: ModelSpec, ncells: int, boundary: str = "ring", name: str | None = None) -> ModelSpec:
    """The finite spec of ``ncells`` unit cells of an infinite spec: on a ring (sites taken modulo ncells * N, for
    exact diagonalization of the same terms) or an open strip (terms that would leave the strip are dropped)."""
    if not spec.infinite:
        raise ValueError("tile: spec is not infinite")
    Ntot = ncells * spec.N
    terms = []
    for k in range(ncells):
        for c, ops in spec.terms:
            sites = [s + k * spec.N for _, s in ops]
            if boundary == "ring":
                sites = [s % Ntot for s in sites]
                nonid = [s for (o, _), s in zip(ops, sites) if o != "Id"]
                if len(set(nonid)) < len({s for (o, s) in ops if o != "Id"}):
                    raise ValueError(f"tile: term {ops} wraps onto itself on a ring of {ncells} cells")
            elif boundary == "open":
                if max(sites) >= Ntot:
                    continue
            else:
                raise ValueError("boundary must be 'ring' or 'open'")
            terms.append((c, tuple((o, s) for (o, _), s in zip(ops, sites))))
    lat = dict(spec.lattice, tiled={"ncells": ncells, "boundary": boundary})
    return ModelSpec(N=Ntot, terms=terms, sites=dict(spec.sites), symmetry=list(spec.symmetry), lattice=lat,
                     params=dict(spec.params), name=name or f"{spec.name}_x{ncells}{boundary}")


def _kagome_cylinder(build, Ly, ncol, builder, args, w0=2, extra=3) -> ModelSpec:
    """Infinite kagome cylinder: ``build(lattice)`` on an open strip of w0 + ncol + extra columns, the cell cut at
    columns [w0, w0 + ncol). ``lattice`` gets what the cylinder measurements need (``dmrg_suite.anyons``): Ty (the
    translation around the cylinder), v (each site's coordinate around it) and cut (the sites of the winding parity)."""
    from . import lattice as L
    CS = 3 * Ly
    fin = build(L.kagome(w0 + ncol + extra, Ly, "cylinder", nshells=1))
    cell = L.kagome(ncol, Ly, "cylinder", nshells=1)
    cut = L.kagome_cut_in_column(L.kagome(ncol + 2, Ly, "cylinder", nshells=1), 1)
    lat = {"kind": "kagome", "boundary": "infinite_cylinder", "Ly": Ly, "ncol": ncol, "sites_per_column": CS,
           "Ty": cell.translations["Ty"], "v": L.circumference_coordinate(cell), "cut": [s - CS for s in cut]}
    inf = to_infinite(fin, start=w0 * CS, cell=ncol * CS, lattice=lat, name=f"{builder}_Ly{Ly}_nc{ncol}")
    inf.params = dict(inf.params, builder=builder, args=dict(args, Ly=Ly, ncol=ncol))
    return inf


def bfg_cylinder(Ly: int, ncol: int = 2, J=1.0, Delta=1.0, h=0.0, phi=0.0) -> ModelSpec:
    """``bfg_kagome`` on an infinite cylinder of circumference Ly (kagome cells), MPS unit cell of ``ncol`` columns."""
    return _kagome_cylinder(lambda lat: bfg_kagome(lat, J=J, Delta=Delta, h=h, phi=phi), Ly, ncol, "bfg_cylinder",
                            dict(J=J, Delta=Delta, h=h, phi=phi))


def bfg_ring_cylinder(Ly: int, ncol: int = 2, U=6.0, A=-0.5, A_dn=None, dz=0.5, phi=0.0) -> ModelSpec:
    """``bfg_ring`` on an infinite cylinder of circumference Ly (even: with three up and three down spins on every
    hexagon the winding parity alternates along an odd cylinder), MPS unit cell of ``ncol`` columns. The Hamiltonian
    does not depend on the winding parity W; the start state does (``hexagon_rule_start``)."""
    if Ly % 2:
        raise ValueError("bfg_ring_cylinder: Ly must be even")
    cplx = lambda z: None if z is None else [complex(z).real, complex(z).imag]  # noqa: E731
    un = lambda z: complex(*z) if isinstance(z, (list, tuple)) else z           # noqa: E731
    A, A_dn = un(A), un(A_dn)
    return _kagome_cylinder(lambda lat: bfg_ring(lat, U=U, A=A, A_dn=A_dn, dz=dz, phi=phi), Ly, ncol,
                            "bfg_ring_cylinder", dict(U=U, A=cplx(A), A_dn=cplx(A_dn), dz=dz, phi=phi))


def with_flux(spec: ModelSpec, phi: float) -> ModelSpec:
    """The same infinite cylinder with a flux phi through it (specs that record their builder in ``params``)."""
    b = spec.params.get("builder")
    if b not in ("bfg_cylinder", "bfg_ring_cylinder"):
        raise ValueError(f"with_flux: {spec.name!r} does not record a builder that takes phi; pass your own phi -> spec")
    return globals()[b](**dict(spec.params["args"], phi=phi))


def flux_gauge(spec: ModelSpec, phi: float) -> list:
    """The on-site phases g_j = phi v_j / Ly of G = prod_j exp(-i g_j S^z_j), v_j the site's coordinate around the
    cylinder. For a model that conserves the S^z dipole moment around the cylinder (``bfg_ring``), H(phi) = G H(0) G^+:
    a flux is a gauge transformation, and G at phi = 2 pi maps the ground state of one flux sector of H(0) to that of
    another. Not a symmetry of a model with two-site hops (``bfg_kagome``)."""
    return [float(phi) * v / spec.lattice["Ly"] for v in spec.lattice["v"]]


def hexagon_rule_start(Ly: int, ncol: int = 2, W: int = 1, seed: int = 1, limit: int = 20000,
                       Lx: int | None = None) -> list:
    """A product state (S^z per site of the cell) with three up and three down spins on every hexagon of the kagome
    ncol x Ly torus and winding parity W (+-1): the start state that puts iDMRG in that sector. Among the first
    ``limit`` configurations of a seeded backtracking search: prefer one invariant under the translation around the
    cylinder, then the one with the most bow-ties that a ring move can flip.

    ``Lx``: instead, the start of a finite cylinder of Lx columns (a multiple of ncol), in the site order of
    ``lattice.kagome(Lx, Ly, "cylinder")``: the torus configuration repeated along the cylinder, so every complete
    hexagon holds three up and three down spins, total S^z = 0, and the cut of every inner column x = 1 .. Lx-2
    (``lattice.kagome_cut_in_column``) has prod 2 S^z = W for even Ly (for odd Ly the parity alternates along the
    cylinder)."""
    from .lattice import kagome, kagome_bowties, kagome_cut_in_column
    if W not in (1, -1):
        raise ValueError("W must be +-1")
    if Lx is not None:
        if Lx < ncol or Lx % ncol:
            raise ValueError(f"hexagon_rule_start: Lx = {Lx} must be a multiple of ncol = {ncol}")
        cell = hexagon_rule_start(Ly, ncol, W, seed, limit)
        return list(cell) * (Lx // ncol)
    gt = kagome(ncol, Ly, "torus", nshells=1)
    cut = kagome_cut_in_column(gt, 0)
    H6 = gt.plaquettes["hexagon"]
    sh = [[k for k, hx in enumerate(H6) if s in hx] for s in range(gt.N)]
    rng = np.random.default_rng(seed)

    def configs():
        x, up, seen = np.zeros(gt.N, int), np.zeros(len(H6), int), np.zeros(len(H6), int)

        def bt(k):
            if k == gt.N:
                yield x.copy()
                return
            for v in rng.permutation(2):
                ok = True
                for hx in sh[k]:
                    up[hx] += v
                    seen[hx] += 1
                    if up[hx] > 3 or 6 - seen[hx] < 3 - up[hx]:
                        ok = False
                x[k] = v
                if ok:
                    yield from bt(k + 1)
                for hx in sh[k]:
                    up[hx] -= v
                    seen[hx] -= 1
        yield from bt(0)

    tperm, BT = np.array(gt.translations["Ty"]), kagome_bowties(gt)
    best = None
    for n, c in enumerate(configs(), start=1):
        if np.prod(2 * c[cut] - 1) == W:
            flip = sum((c[a1], c[b1], c[a2], c[b2]) in ((0, 1, 0, 1), (1, 0, 1, 0)) for _, a1, b1, a2, b2 in BT)
            key = (bool(np.array_equal(c[tperm], c)), flip)
            if best is None or key > best[0]:
                best = (key, c)
        if n > limit:
            break
    if best is None:
        raise ValueError(f"hexagon_rule_start: no configuration with W = {W:+d} in the first {limit} (Ly = {Ly})")
    return [0.5 if v else -0.5 for v in best[1]]


def kagome_toric_code_cylinder(Ly: int, ncol: int = 1, Je=1.0, Jm=1.0, hz=0.0, hx=0.0, sectors=(1, 1),
                               mu=0.0) -> ModelSpec:
    """The toric code on the sites of a kagome lattice (= the edges of the triangular lattice of hexagon centres), on
    an infinite cylinder: the kagome counterpart of ``toric_code_cylinder``, with exactly known anyon data on the
    geometry (column cut, 60-degree rotation) of the kagome models,

        H = -Je sum_hex prod_6 sigma^x - Jm sum_triangles prod_3 sigma^z - hz sum_(s=1) sigma^z - hx sum_(s=0,2) sigma^x
            - mu sum_x [s_z W_z(x) + s_x W_x(x)],

    s the kagome sublattice. Loops of column x: W_z = prod sigma^z over s = 1, W_x = prod sigma^x over s = 0, 2; both
    commute with every term, so (s_z, s_x) = ``sectors`` (with the matching ``kagome_toric_code_start``) picks the flux
    sector. Sublattices 0 and 2 are written in the Hadamard-rotated basis (sigma^x <-> sigma^z), so both loop families
    are diagonal."""
    from . import lattice as L
    w0, CS = 2, 3 * Ly
    strip = L.kagome(w0 + ncol + 3, Ly, "cylinder", nshells=1)
    sub = [s for _, _, s in strip.coords]
    terms = [(complex(-Je * 64), tuple(("Sx" if sub[i] == 1 else "Sz", i) for i in p))
             for p in strip.plaquettes["hexagon"]]
    terms += [(complex(-Jm * 8), tuple(("Sz" if sub[i] == 1 else "Sx", i) for i in p))
              for p in strip.plaquettes["triangle"]]
    for i in range(strip.N):
        f = hz if sub[i] == 1 else hx
        if f:
            terms.append((complex(-2 * f), (("Sz", i),)))
    if mu:
        for x in range(strip.Lx):
            col = range(x * CS, (x + 1) * CS)
            terms.append((complex(-mu * sectors[0] * 2 ** Ly), tuple(("Sz", i) for i in col if sub[i] == 1)))
            terms.append((complex(-mu * sectors[1] * 4 ** Ly), tuple(("Sz", i) for i in col if sub[i] != 1)))
    cell = L.kagome(ncol, Ly, "cylinder", nshells=1)
    lat = {"kind": "kagome", "boundary": "infinite_cylinder", "Ly": Ly, "ncol": ncol, "sites_per_column": CS,
           "Ty": cell.translations["Ty"], "basis": "sublattices 0 and 2 Hadamard-rotated",
           "rotated": [int(s != 1) for _, _, s in cell.coords]}
    fin = ModelSpec(N=strip.N, terms=terms, lattice=lat,
                    params={"Je": Je, "Jm": Jm, "hz": hz, "hx": hx, "sectors": list(sectors), "mu": mu})
    return to_infinite(fin, start=w0 * CS, cell=ncol * CS,
                       name=f"kagome_toric_code_Ly{Ly}_hz{hz}_hx{hx}_s{sectors[0]:+d}{sectors[1]:+d}")


def kagome_toric_code_start(Ly: int, ncol: int = 1, sectors=(1, 1)):
    """Product state in the sector (s_z, s_x) of ``kagome_toric_code_cylinder``: all up, except one site of sublattice
    1 (0) down in each column if s_z = -1 (s_x = -1)."""
    sz = [0.5] * (3 * Ly * ncol)
    for x in range(ncol):
        if sectors[0] == -1:
            sz[3 * Ly * x + 1] = -0.5
        if sectors[1] == -1:
            sz[3 * Ly * x] = -0.5
    return sz


def kagome_toric_code_finite(Lx: int, Ly: int, Je=1.0, Jm=1.0, hz=0.0, hx=0.0, sectors=(1, 1), mu=0.0,
                             edge_h=0.0) -> ModelSpec:
    """``kagome_toric_code_cylinder`` on a finite cylinder of Lx columns (``lattice.kagome(Lx, Ly, "cylinder")``, site
    order and sublattice frames as there): complete hexagons and triangles only, fields hz (sublattice 1) and hx
    (sublattices 0, 2), the loop pin mu, and ``edge_h``: the same two fields on the first and last columns only. Every
    term commutes with every loop W_z(x), W_x(x) (``kagome_toric_code_loop_sites``), so all four loop sectors are exact
    sectors of the finite cylinder; the spins of the ends that complete plaquettes do not fix are free unless a field
    (edge_h, or hz / hx) acts on them. With hz = hx = 0 the bulk stays the exact toric-code state, whatever edge_h does
    at the ends (the bulk plaquettes commute with it)."""
    from . import lattice as L
    CS = 3 * Ly
    lat = L.kagome(Lx, Ly, "cylinder", nshells=1)
    sub = [s for _, _, s in lat.coords]
    terms = [(complex(-Je * 64), tuple(("Sx" if sub[i] == 1 else "Sz", i) for i in p))
             for p in lat.plaquettes["hexagon"]]
    terms += [(complex(-Jm * 8), tuple(("Sz" if sub[i] == 1 else "Sx", i) for i in p))
              for p in lat.plaquettes["triangle"]]
    for i in range(lat.N):
        x = lat.coords[i][0]
        f = (hz if sub[i] == 1 else hx) + (edge_h if x in (0, Lx - 1) else 0.0)
        if f:
            terms.append((complex(-2 * f), (("Sz", i),)))     # sigma^z on sublattice 1, sigma^x (rotated) on 0, 2
    if mu:
        for x in range(Lx):
            col = range(x * CS, (x + 1) * CS)
            terms.append((complex(-mu * sectors[0] * 2 ** Ly), tuple(("Sz", i) for i in col if sub[i] == 1)))
            terms.append((complex(-mu * sectors[1] * 4 ** Ly), tuple(("Sz", i) for i in col if sub[i] != 1)))
    summ = dict(lat.summary(), basis="sublattices 0 and 2 Hadamard-rotated", sites_per_column=CS)
    return ModelSpec(N=lat.N, terms=terms, lattice=summ,
                     params={"model": "kagome_toric_code_finite", "Je": Je, "Jm": Jm, "hz": hz, "hx": hx,
                             "sectors": list(sectors), "mu": mu, "edge_h": edge_h},
                     name=f"kagome_toric_code_{Lx}x{Ly}c_hz{hz}_hx{hx}_e{edge_h}_s{sectors[0]:+d}{sectors[1]:+d}")


def kagome_toric_code_loop_sites(Lx: int, Ly: int) -> dict:
    """{("z", x): sites, ("x", x): sites}: the loops of column x of ``kagome_toric_code_finite`` (and of the infinite
    cylinder's cells), W_z = prod 2 S^z over sublattice 1 and W_x = prod 2 S^z over sublattices 0 and 2 (sigma^x in the
    unrotated frame)."""
    from . import lattice as L
    lat = L.kagome(Lx, Ly, "cylinder", nshells=1)
    out = {}
    for x in range(Lx):
        col = [i for i in range(lat.N) if lat.coords[i][0] == x]
        out[("z", x)] = [i for i in col if lat.coords[i][2] == 1]
        out[("x", x)] = [i for i in col if lat.coords[i][2] != 1]
    return out


def xxz_chain_infinite(cell: int = 2, Jxy: float = 1.0, Jz: float = 1.0, S: float = 0.5, name=None) -> ModelSpec:
    """Infinite XXZ chain sum_i [Jxy (S^x S^x + S^y S^y) + Jz S^z S^z]_{i,i+1}, MPS unit cell of ``cell`` sites."""
    terms = xxz_terms([(i, i + 1) for i in range(cell)], Jxy, Jz)
    sym = ["U1:Sz"] + (["SU2"] if Jxy == Jz else [])
    return ModelSpec(N=cell, terms=terms, sites={"type": "spin", "S": S}, symmetry=sym,
                     lattice={"kind": "chain", "boundary": "infinite", "cell": cell, "sites_per_length": 1},
                     params={"Jxy": Jxy, "Jz": Jz}, name=name or f"xxz_chain_inf_Jxy{Jxy}_Jz{Jz}", bc="infinite")


def aklt_chain_infinite(cell: int = 2) -> ModelSpec:
    """Infinite spin-1 AKLT chain sum_i [S_i.S_{i+1} + (1/3)(S_i.S_{i+1})^2]: e = -2/3 per bond, correlation length
    1/ln 3 (transfer-matrix eigenvalues 1 and -1/3, the latter three times: Delta S^z = 0, +-1)."""
    terms = []
    for i in range(cell):
        ss = ss_terms(i, i + 1)
        terms += ss
        terms += [(a * b / 3.0, (oa[0], ob[0], oa[1], ob[1])) for a, oa in ss for b, ob in ss]
    return ModelSpec(N=cell, terms=terms, sites={"type": "spin", "S": 1.0}, symmetry=["U1:Sz"],
                     lattice={"kind": "chain", "boundary": "infinite", "cell": cell, "sites_per_length": 1},
                     params={"model": "AKLT"}, name=f"aklt_chain_inf{cell}", bc="infinite")


def tfi_chain_infinite(cell: int = 2, J: float = 1.0, g: float = 1.5) -> ModelSpec:
    """Infinite transverse-field Ising chain H = -J sum_i sigma^x_i sigma^x_{i+1} - g sum_i sigma^z_i (Pauli
    matrices, sigma = 2 S), MPS unit cell of ``cell`` sites, no S^z symmetry. Exact single-particle energy
    2 sqrt(J^2 + g^2 - 2 J g cos k); for g > J the ground state is unique (paramagnet) and the particle is a dressed
    spin flip."""
    terms = []
    for i in range(cell):
        terms.append((complex(-4.0 * J), (("Sx", i), ("Sx", i + 1))))
        terms.append((complex(-2.0 * g), (("Sz", i),)))
    return ModelSpec(N=cell, terms=terms, sites={"type": "spin", "S": 0.5}, symmetry=[],
                     lattice={"kind": "chain", "boundary": "infinite", "cell": cell, "sites_per_length": 1},
                     params={"model": "TFI", "J": J, "g": g}, name=f"tfi_chain_inf{cell}_J{J}_g{g}", bc="infinite")


def ladder_infinite(rungs: int = 1, J_leg: float = 1.0, J_rung: float = 1.0, S: float = 0.5) -> ModelSpec:
    """Infinite two-leg Heisenberg ladder J_leg sum S_{x,y}.S_{x+1,y} + J_rung sum S_{x,0}.S_{x,1}, site 2x + y
    (rung by rung), MPS unit cell of ``rungs`` rungs. ``lattice["Ty"]`` is the exchange of the legs: on two legs it is
    the translation around a cylinder of circumference 2, so its momentum ky = 0, pi is the rung parity."""
    terms = []
    for x in range(rungs):
        terms += ss_terms(2 * x, 2 * x + 1, J_rung)
        terms += ss_terms(2 * x, 2 * x + 2, J_leg) + ss_terms(2 * x + 1, 2 * x + 3, J_leg)
    Ty = [i + 1 if i % 2 == 0 else i - 1 for i in range(2 * rungs)]
    sym = ["U1:Sz", "SU2"]
    return ModelSpec(N=2 * rungs, terms=terms, sites={"type": "spin", "S": S}, symmetry=sym,
                     lattice={"kind": "ladder", "boundary": "infinite", "Ly": 2, "ncol": rungs, "sites_per_column": 2,
                              "Ty": Ty},
                     params={"model": "ladder", "J_leg": J_leg, "J_rung": J_rung},
                     name=f"ladder_inf{rungs}_Jl{J_leg}_Jr{J_rung}", bc="infinite")


def columns_of(spec: ModelSpec) -> int:
    """The number of columns in the unit cell of an infinite spec: N / sites_per_column (cylinders), N /
    sites_per_length (chains: a column is a site), else lattice["ncol"], else 1."""
    lat = spec.lattice or {}
    for key in ("sites_per_column", "sites_per_length"):
        if key in lat:
            spc = int(lat[key])
            if spc < 1 or spec.N % spc:
                raise ValueError(f"columns_of: N = {spec.N} is not a multiple of {key} = {spc}")
            return spec.N // spc
    return int(lat.get("ncol", 1))


def one_column(spec: ModelSpec, columns: int | None = None, tol: float = 1e-12) -> ModelSpec:
    """The infinite spec whose unit cell is the first column of an infinite spec of ``columns`` columns (sites
    numbered column by column, so site numbers carry over): the terms whose smallest site lies in the first column.
    Refused (ValueError) unless every column's terms are the first column's, shifted, to ``tol``: the Hamiltonian must
    be invariant under a one-column shift. ``lattice["Ty"]`` is restricted to the first column; per-cell lattice data
    the column does not carry (cuts, coordinates) are dropped."""
    if not spec.infinite:
        raise ValueError("one_column: spec is not infinite")
    columns = columns_of(spec) if columns is None else int(columns)
    if columns < 1 or spec.N % columns:
        raise ValueError(f"one_column: N = {spec.N} does not split into {columns} columns")
    spc = spec.N // columns
    terms, const = canonical_terms(spec)

    def window(j):
        out = {}
        for c, ops in terms:
            if j * spc <= min(s for _, s in ops) < (j + 1) * spc:
                key = tuple((o, s - j * spc) for o, s in ops)
                out[key] = out.get(key, 0.0) + c
        return out
    first = window(0)
    for j in range(1, columns):
        other = window(j)
        bad = set(first) ^ set(other)
        bad |= {k for k in set(first) & set(other) if abs(first[k] - other[k]) > tol}
        if bad:
            raise ValueError(f"one_column: columns 0 and {j} differ in {len(bad)} terms (e.g. {sorted(bad)[:2]}): "
                             "the Hamiltonian is not invariant under a one-column shift")
    lat = {k: v for k, v in (spec.lattice or {}).items() if k in ("kind", "boundary", "Ly", "sites_per_column",
                                                                  "sites_per_length")}
    lat["ncol"] = 1
    if "cell" in (spec.lattice or {}):
        lat["cell"] = spc
    Ty = (spec.lattice or {}).get("Ty")
    if Ty is not None and all(0 <= int(t) < spc for t in Ty[:spc]):
        lat["Ty"] = [int(t) for t in Ty[:spc]]
    lat["one_column_of"] = {"name": spec.name, "hash": spec.hash(), "columns": columns,
                            "constant_dropped": [const.real / columns, const.imag / columns]}
    return ModelSpec(N=spc, terms=[(c, k) for k, c in first.items()], sites=dict(spec.sites),
                     symmetry=list(spec.symmetry), lattice=lat, params=dict(spec.params), name=f"{spec.name}_col1",
                     bc="infinite")


def toric_code_cylinder(Ly: int, ncol: int = 1, Je: float = 1.0, Jm: float = 1.0, hz: float = 0.0, hx: float = 0.0,
                        sectors=(1, 1), mu: float = 1.0) -> ModelSpec:
    """Kitaev's toric code on an infinite square-lattice cylinder (circumference Ly), spins on the edges, as an
    infinite spec with a unit cell of ``ncol`` columns. Column x holds the horizontal edges h(x, y) [(x,y)-(x+1,y)]
    and the vertical edges v(x, y) [(x,y)-(x,y+1)], site (x * Ly + y) * 2 + {0: h, 1: v}.

        H = -Je sum_s A_s - Jm sum_p B_p - hz sum_v sigma^z_v - hx sum_h sigma^x_h
            - mu sum_x [s_z W_z(x) + s_x W_x(x)],

    A_s = prod sigma^x on the four edges at vertex s, B_p = prod sigma^z around plaquette p. The loops around the
    cylinder W_z(x) = prod_y sigma^z_{v(x,y)} and W_x(x) = prod_y sigma^x_{h(x,y)} commute with every term,
    including the two fields (each acts on the edges of one loop family only), so (s_z, s_x) = ``sectors`` picks the
    flux sector exactly: (+1, +1) the vacuum, (-1, +1) and (+1, -1) the two bosons, (-1, -1) the fermion (topological
    spin 1/2). The fields make the state generic (not a fixed point), so that every sector has a nonzero momentum
    polarization. Spin operators are S = sigma / 2.

    The horizontal edges are written in the Hadamard-rotated basis (sigma^x <-> sigma^z on h edges, a translation-
    invariant on-site unitary, so energies and momentum polarization are unchanged). Then both loop families are
    diagonal, and a product state in S^z (``toric_code_start``) lies in one sector: iDMRG keeps it there, since every
    term commutes with every loop. (From a state with <W_x> = 0, iDMRG converges to a superposition of sectors: a
    non-injective iMPS.)"""
    sz_, sx_ = sectors
    if sz_ not in (1, -1) or sx_ not in (1, -1):
        raise ValueError("sectors must be (+-1, +-1)")

    def h(x, y):
        return (x * Ly + y % Ly) * 2

    def v(x, y):
        return (x * Ly + y % Ly) * 2 + 1

    terms = []
    for x in range(ncol):
        for y in range(Ly):
            # star at vertex (x + 1, y): its left edge h(x, y) lies in this cell's column x (h edges rotated)
            terms.append((complex(-Je * 16), (("Sz", h(x, y)), ("Sz", h(x + 1, y)), ("Sx", v(x + 1, y)),
                                               ("Sx", v(x + 1, y - 1)))))
            terms.append((complex(-Jm * 16), (("Sx", h(x, y)), ("Sx", h(x, y + 1)), ("Sz", v(x, y)),
                                               ("Sz", v(x + 1, y)))))
            if hz:
                terms.append((complex(-2 * hz), (("Sz", v(x, y)),)))
            if hx:
                terms.append((complex(-2 * hx), (("Sz", h(x, y)),)))
        if mu:
            terms.append((complex(-mu * sz_ * 2 ** Ly), tuple(("Sz", v(x, y)) for y in range(Ly))))
            terms.append((complex(-mu * sx_ * 2 ** Ly), tuple(("Sz", h(x, y)) for y in range(Ly))))
    Ty = [(((i // 2) // Ly) * Ly + ((i // 2) % Ly + 1) % Ly) * 2 + i % 2 for i in range(2 * Ly * ncol)]
    lat = {"kind": "toric_code_edges", "boundary": "infinite_cylinder", "Ly": Ly, "ncol": ncol,
           "sites_per_column": 2 * Ly, "Ty": Ty, "basis": "h edges Hadamard-rotated"}
    return ModelSpec(N=2 * Ly * ncol, terms=terms, symmetry=[], lattice=lat,
                     params={"Je": Je, "Jm": Jm, "hz": hz, "hx": hx, "sectors": [sz_, sx_], "mu": mu},
                     name=f"toric_code_Ly{Ly}_hz{hz}_hx{hx}_s{sz_:+d}{sx_:+d}", bc="infinite")


def toric_code_start(Ly: int, ncol: int = 1, sectors=(1, 1)):
    """A product state (S^z per site of the cell) in the sector (s_z, s_x) of ``toric_code_cylinder``: all up,
    except v(x, 0) down if s_z = -1 and h(x, 0) down if s_x = -1 (h edges in the rotated basis)."""
    sz = [0.5] * (2 * Ly * ncol)
    for x in range(ncol):
        if sectors[0] == -1:
            sz[(x * Ly) * 2 + 1] = -0.5
        if sectors[1] == -1:
            sz[(x * Ly) * 2] = -0.5
    return sz


def toric_code_loops(Ly: int, x: int = 0):
    """The loops of column x of ``toric_code_cylinder`` as [(op, site)] lists of Pauli matrices: W_z (sigma^z on
    the vertical edges) and W_x (sigma^x on the horizontal edges, sigma^z in their rotated basis)."""
    return ([("Sigmaz", (x * Ly + y) * 2 + 1) for y in range(Ly)], [("Sigmaz", (x * Ly + y) * 2) for y in range(Ly)])
