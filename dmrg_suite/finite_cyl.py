"""Finite cylinders: entanglement and anyon readouts on finite MPS, for states of any backend and in particular of the
GPU backend (``itensors-gpu``), which runs finite cylinders wider than the CPU iDMRG path reaches.

Entanglement. Bond b is the cut after b sites (suite sites 0 .. b-1 on the left), b = 1 .. N-1. ``entanglement``
(a TeNPy MPS) returns what the ITensors backends record in their run (``run.ground_state(entanglement={...})``): the
von Neumann entropy S1 = -sum p ln p and the Renyi-2 entropy S2 = -ln sum p^2 at every bond (p the squared Schmidt
values), the bond dimension, and at the bonds named (``default_bonds``: the bonds between columns and the middle bond)
the Schmidt values, descending, with the 2 S^z of the left block of each (U(1) states). The ITensors backends also
record the entropies per sweep (``per_sweep``: the spectrum of each bond as the right-to-left half sweep leaves it).

States of the GPU backend in Python. ``run.ground_state(..., backend="itensors-gpu", save_psi=path)`` writes the final
MPS in the plain format ``dmrg_suite.mps/1`` (one dense, compressed array per site); ``load_mps`` reads it into a
TeNPy finite MPS in canonical form, on which everything below runs. ``overlap``, ``superpose`` (for minimally entangled
combinations of sector states).

Sectors on finite kagome cylinders. Start states: ``model.hexagon_rule_start(Ly, W=..., Lx=Lx)`` (BFG; winding parity
W = +-1) and ``model.kagome_toric_code_finite`` with ``model.kagome_toric_code_start`` (toric code; loop sectors).
``loops``: W(x) = prod 2 S^z over the cut of column x (``kagome_cuts``, the BFG winding parity; or any site lists,
e.g. ``model.kagome_toric_code_loop_sites``). On a finite cylinder the ends bind anyons: a spinon flux through the
bulk ends on a spinon at each end, so with W = +-1 the four sectors of a Z2 liquid with spinons of S^z = 1/2 are the
lowest states of total S^z = 0 and 1 (check the loops and the bulk). BFG's W(x) is not conserved on a finite
cylinder (the open ends let DMRG with a mixer leave the start's sector): ``pin_sector`` adds -mu s W(x) on the two
outermost inner cuts. ``region_spec`` / ``bulk_energy``: the energy per site of a bulk region (each term counted at
its first site, or at the first site of its group: pass the hexagons, ``lattice.kagome_hexagons(lat)``, for BFG).

Momentum polarization on a finite cylinder (``momentum_polarization``). On an infinite cylinder, translating the left
half by one step around the cylinder gives lambda_a = <T_L> ~ e^{2 pi i (h_a - c/24)/Ly - alpha Ly} (Tu, Zhang, Qi
2013). On a finite cylinder this fails twice over: the left half has a physical end, whose edge carries the anyon
flux too (every Schmidt state of the finite left half has an integer momentum, in units of 2 pi / Ly), and a block of
bulk columns has two cuts whose contributions cancel (h_a and -h_a; on the finite kagome toric code both read h = 0
in all four sectors, a development check). So the readout first cuts a bulk unit cell out of the finite
state and closes it into an iMPS (``bulk_imps``), then runs the iMPS readout on it (``infinite.momentum_polarization``,
validated on infinite cylinders, ``anyons``). Closing the cell: the cell's two boundary bonds have different bases; the map
between them, X = G_k^+ G_(k+1) for a bulk that is uniform up to the gauges G, is the fixed point of the mixed
transfer matrix X -> sum_s A_k^s+ X A_(k+1)^s between a cell and the next one (left-canonical tensors), reached by
power iteration over ``n_iter`` cells from a start that pairs Schmidt states by charge and rank, then made unitary
(polar part). Its spread of singular values, and the iMPS's Schmidt values against the finite state's at the same
bond, measure how uniform the bulk is. ``modular``: T from the spins and S inferred from them and the Z2 x Z2 fusion of
the labels (``anyons.inferred_s``); S cannot be measured on one cylinder (that needs two cycles: a torus; for the
iMPS of the bulk, ``anyons.rotation_overlaps`` closes it on a torus). ``anyons.tee`` takes {label: {Ly: (S, error)}}
of middle-cut entropies for gamma.
"""
from __future__ import annotations

import warnings

import numpy as np

from . import _removed
from . import anyons as A
from . import infinite as I
from . import lattice as L
from .model import ModelSpec

TWO_PI = 2 * np.pi
MPS_SCHEMA = "dmrg_suite.mps/1"


# ---- entanglement ---------------------------------------------------------------------------------------------------
def default_bonds(spec: ModelSpec) -> list:
    """The bonds between columns (column-ordered lattices of ``lattice.build``) and the middle bond N // 2."""
    lat, N = spec.lattice or {}, spec.N
    out = {N // 2}
    Lx = int(lat.get("Lx") or 0)
    if lat.get("order") == "column" and Lx > 1 and N % Lx == 0 and lat.get("N", N) == N:
        cs = N // Lx
        out |= {cs * x for x in range(1, Lx)}
    return sorted(b for b in out if 0 < b < N)


def options(spec: ModelSpec, opts) -> dict:
    """The entanglement options of a run: ``spectrum_bonds`` (default ``default_bonds``), ``per_sweep`` (False)."""
    opts = dict(opts or {})
    bad = set(opts) - {"spectrum_bonds", "per_sweep"}
    if bad:
        raise ValueError(f"entanglement options {sorted(bad)} (have spectrum_bonds, per_sweep)")
    b = opts.get("spectrum_bonds")
    b = default_bonds(spec) if b is None else sorted({int(x) for x in b})
    if any(not 0 < x < spec.N for x in b):
        raise ValueError(f"spectrum_bonds must lie in 1 .. {spec.N - 1}: {b}")
    return {"spectrum_bonds": b, "per_sweep": bool(opts.get("per_sweep", False))}


def _entropies(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    p = p / p.sum()
    return float(-np.sum(p * np.log(p))), float(-np.log(np.sum(p ** 2)))


def _has_charges(psi) -> bool:
    return psi.chinfo.qnumber > 0


def left_charges(psi, b: int) -> np.ndarray:
    """2 S^z of the left block (sites 0 .. b-1) of each Schmidt state of bond b, aligned with ``psi.get_SL(b)``. TeNPy
    keeps the left block's charge on the vL leg of B[b] (LegCharge.conj keeps charges), up to the charge on the vL leg
    of B[0]; tensors with a nonzero total charge are refused."""
    if not _has_charges(psi):
        raise ValueError("left_charges: the MPS has no charges")
    if any(np.any(psi.get_B(i, "B").qtotal != 0) for i in range(psi.L)):
        raise ValueError("left_charges: a tensor has a nonzero total charge")
    q0 = int(psi.get_B(0, "B").get_leg("vL").to_qflat()[0, 0])
    return psi.get_B(b, "B").get_leg("vL").to_qflat()[:, 0].astype(int) - q0


def entanglement(psi, spectrum_bonds=None) -> dict:
    """The entanglement record of a finite TeNPy MPS in canonical form, in the layout of the ITensors backends' record
    (module docstring): bonds, S_vn, S_renyi2, chi, spectra {str(b): {schmidt, charge_2Sz}}, charges."""
    if not psi.finite:
        raise ValueError("entanglement: finite MPS (an iMPS: anyons.entropies)")
    N = psi.L
    vn, r2, chi = [], [], []
    for b in range(1, N):
        s = np.asarray(psi.get_SL(b), dtype=float)
        a, c = _entropies(s ** 2)
        vn.append(a)
        r2.append(c)
        chi.append(int(len(s)))
    bonds = [N // 2] if spectrum_bonds is None else sorted({int(x) for x in spectrum_bonds})
    charged = _has_charges(psi)
    spectra = {}
    for b in bonds:
        s = np.asarray(psi.get_SL(b), dtype=float)
        o = np.argsort(-s, kind="stable")
        rec = {"schmidt": (s[o] / np.sqrt(np.sum(s ** 2))).tolist()}
        if charged:
            rec["charge_2Sz"] = [int(x) for x in left_charges(psi, b)[o]]
        spectra[str(b)] = rec
    return {"bonds": list(range(1, N)), "S_vn": vn, "S_renyi2": r2, "chi": chi, "spectra": spectra,
            "charges": charged, "convention": "bond b = the cut after b sites (suite sites 0..b-1 on the left); "
                                              "charge_2Sz = 2 S^z of the left block"}


def _spectrum_diff(x, y, floor):
    """Largest |x_k - y_k| over the values of either list above ``floor`` (both sorted descending): the first n of
    each, n = the larger count above the floor, so a value just above the floor is compared with its partner just
    below it, not with zero; a list shorter than n is padded with zeros."""
    x, y = np.sort(np.asarray(x, float))[::-1], np.sort(np.asarray(y, float))[::-1]
    n = max(int(np.sum(x > floor)), int(np.sum(y > floor)))
    if n == 0:
        return 0.0
    x, y = np.pad(x[:n], (0, max(0, n - len(x)))), np.pad(y[:n], (0, max(0, n - len(y))))
    return float(np.max(np.abs(x - y)))


def compare_entanglement(a: dict, b: dict, floor=1e-7) -> dict:
    """Largest differences between two entanglement records: entropies at every bond, and per named bond the Schmidt
    values with their charges (compared per charge sector, sorted, over the values above ``floor`` in either record,
    each with its partner of the same rank in the other: truncation and the solver tolerance decide which values
    near the floor are kept, so they are compared with their partner and only a value with no partner is compared
    with zero)."""
    out = {"S_vn": float(np.max(np.abs(np.subtract(a["S_vn"], b["S_vn"])))),
           "S_renyi2": float(np.max(np.abs(np.subtract(a["S_renyi2"], b["S_renyi2"])))), "spectra": {}}
    for k in sorted(set(a["spectra"]) & set(b["spectra"]), key=int):
        ra, rb = a["spectra"][k], b["spectra"][k]
        sa, sb = np.asarray(ra["schmidt"]), np.asarray(rb["schmidt"])
        if "charge_2Sz" in ra and "charge_2Sz" in rb:
            qa, qb = np.asarray(ra["charge_2Sz"]), np.asarray(rb["charge_2Sz"])
            d = 0.0
            for q in set(qa[sa > floor]) | set(qb[sb > floor]):
                d = max(d, _spectrum_diff(sa[qa == q], sb[qb == q], floor))
        else:
            d = _spectrum_diff(sa, sb, floor)
        out["spectra"][k] = d
    out["max_schmidt"] = max(out["spectra"].values(), default=0.0)
    return out


# ---- states of the GPU backend in Python ----------------------------------------------------------------------------
@_removed.refuse_keywords(canonical="nothing: the state is always brought into canonical form, as by default before")
def load_mps(path):
    """A TeNPy finite MPS from a ``dmrg_suite.mps/1`` file (the ITensors backends' ``save_psi`` / ``export_psi``).
    U(1) states get S^z charges, recovered from the nonzero pattern of each tensor (``npc.detect_legcharge``), with the
    left end at charge 0, so the vL charge of B[b] is the left block's 2 S^z. The state is brought into canonical form
    (every readout here needs it). Returns (psi, attrs)."""
    import h5py
    from tenpy.linalg import np_conserved as npc
    from tenpy.networks.mps import MPS
    from .backends.tenpy_backend import _site
    with h5py.File(path, "r") as f:
        if f.attrs.get("schema") != MPS_SCHEMA:
            raise ValueError(f"{path}: not a {MPS_SCHEMA} file (schema {f.attrs.get('schema')!r})")
        attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()}
        N, S, qns = int(attrs["N"]), float(attrs["S"]), bool(attrs["qns"])
        site = _site(S, "Sz" if qns else None)
        szd = np.real(np.diag(site.get_op("Sz").to_ndarray()))
        perm = [int(round(S - z)) for z in szd]          # suite position (S^z = S - p) of each state of TeNPy's basis
        chinfo = site.leg.chinfo
        legL = npc.LegCharge.from_qflat(chinfo, [[0]]) if qns else npc.LegCharge.from_trivial(1, chinfo)
        Bs = []
        for k in range(N):
            B = np.asarray(f[f"B{k}"][()]).transpose(2, 1, 0)[:, perm, :]
            if qns:
                legs = npc.detect_legcharge(B, chinfo, [legL, site.leg, None], qconj=-1)
            else:
                legs = [legL, site.leg, npc.LegCharge.from_trivial(B.shape[2], chinfo, qconj=-1)]
            T = npc.Array.from_ndarray(B, legs, dtype=B.dtype)
            T.iset_leg_labels(["vL", "p", "vR"])
            Bs.append(T)
            legL = T.get_leg("vR").conj()
            del B
    SVs = [np.ones(Bs[0].get_leg("vL").ind_len)] + [np.ones(b.get_leg("vR").ind_len) for b in Bs]
    psi = MPS([site] * N, Bs, SVs, bc="finite", form=None)
    psi.canonical_form()
    return psi, attrs


def overlap(a, b) -> complex:
    """<a|b> of two finite MPS (normalized states give |<a|b>| <= 1)."""
    return complex(a.overlap(b))


def superpose(states, coeffs, cutoff=1e-15):
    """sum_k c_k |state_k> as a finite MPS in canonical form (normalized; ``norm`` gives the norm before), e.g. for
    minimally entangled combinations of sector states."""
    if len(states) != len(coeffs) or len(states) < 2:
        raise ValueError("superpose: two or more states, one coefficient per state")
    acc = states[0].add(states[1], complex(coeffs[0]), complex(coeffs[1]), cutoff=cutoff)
    for st, c in zip(states[2:], coeffs[2:]):
        acc = acc.add(st, 1.0, complex(c), cutoff=cutoff)
    acc.canonical_form()
    return acc


# ---- sectors on finite kagome cylinders ----------------------------------------------------------------------------
def kagome_cuts(Lx: int, Ly: int) -> dict:
    """{x: sites} of the winding-parity cut of column x (``lattice.kagome_cut_in_column``) on the finite Lx x Ly kagome
    cylinder, x = 1 .. Lx-2 (the end columns have complete hexagons on one side only). With the hexagon rule the
    parity is the same at every x for even Ly and alternates for odd Ly."""
    lat = L.kagome(Lx, Ly, "cylinder", nshells=1)
    return {x: L.kagome_cut_in_column(lat, x) for x in range(1, Lx - 1)}


def loops(psi, cuts) -> dict:
    """{key: <prod_{s in cut} 2 S^z_s>} on a TeNPy finite MPS (``cuts``: {key: sites}); real part (the loops are
    Hermitian)."""
    out = {}
    for k, cut in cuts.items():
        v = psi.expectation_value_term([("Sz", int(s)) for s in sorted(cut)])
        out[k] = float(np.real(v) * 2 ** len(cut))
    return out


def loop_products(cuts) -> list:
    """The loops as products for ``ItensorsBackend.expect_products``: [[2^n, [["Sz", s], ...]], ...] in key order."""
    return [[float(2 ** len(c)), [["Sz", int(s)] for s in sorted(c)]] for _, c in sorted(cuts.items())]


def region_spec(spec: ModelSpec, sites, name=None, groups=None) -> ModelSpec:
    """The terms of ``spec`` whose first (smallest) site lies in ``sites``, on the same N sites: <H_region> / len(sites)
    is the energy per site of a region of a translation-invariant bulk (each term counted once, at its first site).

    ``groups`` (site lists, e.g. ``lattice.kagome_hexagons(lat)``): a term whose sites all lie in one group is counted
    at that group's first site instead. A region of whole translation cells then holds whole groups, so a sum such as
    BFG's (Delta/2)(S^z_hex)^2, written as pairs, is counted per hexagon: the region energy no longer depends on how
    the up and down spins of a hexagon-rule configuration sit across the region's edge, which counting by each pair's
    first site does (by up to order Delta; campaign t5-fincyl, BFG at Delta = 20)."""
    keep = set(int(s) for s in sites)
    gsets = [(min(int(s) for s in g), set(int(s) for s in g)) for g in (groups or []) if len(g)]

    def at(ops):
        ss = set(s for _, s in ops)
        for g0, g in gsets:
            if ss <= g:
                return g0
        return min(ss)
    terms = [(c, ops) for c, ops in spec.terms if ops and at(ops) in keep]
    params = dict(spec.params, region=sorted(keep))
    if groups:
        params["region_groups"] = len(gsets)
    return ModelSpec(N=spec.N, terms=terms, sites=spec.sites, symmetry=list(spec.symmetry), lattice=spec.lattice,
                     params=params, name=name or f"{spec.name}_region")


def pin_sector(spec: ModelSpec, mu=None, W=None, start=None, cuts=None) -> ModelSpec:
    """``spec`` plus a pin of the winding sector of a finite kagome cylinder: H - mu sum_x s_x W(x), W(x) = prod 2 S^z
    over the cut of column x (``kagome_cuts``), s_x = +-1 the sector's parity on that cut.

    Why: on a finite cylinder with open ends BFG's W(x) does not commute with H (an XY hop across the cut flips it), and
    DMRG with a mixer leaves the sector of its start: in campaign t5-fincyl a W = -1 hexagon-rule start of the
    8 x 4 BFG cylinder at Delta = 20 ended with W(x) = +0.98 at every cut. The ends choose the sector: the partial
    hexagons of the open ends of ``lattice.kagome(Lx, Ly, "cylinder")`` (even Ly) all hold an even number of sites, so
    every end configuration of lowest Ising energy has W = +1, and W = -1 costs one charged partial hexagon
    (S^z = +-1, Delta / 2) at each end: Delta in all, the minimum over every configuration of the end columns with
    the bulk on the hexagon rule (an exhaustive search on the 8 x 4 and 6 x 4 cylinders at Delta = 20 and the
    12 x 4 cylinder at Delta = 10). The pin changes the energy of a sector flip by 4 mu, so it holds W = -1 only for
    4 mu > Delta: with mu = 1 at Delta = 20 (campaign t5-fincyl2) the W = -1 run still ended in W = +1. ``mu``
    (default: Delta for ``model.bfg_kagome``, 1 otherwise) then also keeps the end charges outside the pinned cuts
    (crossing a cut flips its W), so the bulk between them holds the sector without charges; a warning is issued for
    a BFG spec with 4 mu <= Delta. ``cuts`` (default: the outermost inner
    cuts, x = 1 and Lx - 2) are the cuts pinned; in the hexagon-rule manifold W(x) is the same on every inner cut (even
    Ly), so pinning the two end cuts fixes the bulk's sector while the bulk columns keep the Hamiltonian unchanged.
    s_x: ``W`` on every pinned cut, or the parity of ``start`` (a product state, list of S^z per site) on each cut
    (needed for odd Ly, where the parity alternates). The pin is diagonal: it conserves S^z. Measure energies of H with
    the unpinned spec (``ItensorsBackend.energy_of``, ``bulk_energy``); the pinned run's energy includes -mu sum s_x
    <W(x)>."""
    lat = spec.lattice or {}
    if lat.get("kind") != "kagome" or lat.get("order") != "column":
        raise ValueError("pin_sector: a column-ordered kagome cylinder (lattice.kagome(Lx, Ly, 'cylinder'))")
    Lx, Ly = int(lat["Lx"]), int(lat["Ly"])
    allc = kagome_cuts(Lx, Ly)
    xs = sorted({1, Lx - 2}) if cuts is None else sorted(int(x) for x in cuts)
    if any(x not in allc for x in xs):
        raise ValueError(f"pin_sector: cuts {xs} must be inner columns 1 .. {Lx - 2}")
    if (W is None) == (start is None):
        raise ValueError("pin_sector: give W (+-1) or a start state")
    if start is not None:
        sz = np.asarray(start, float)
        if len(sz) != spec.N:
            raise ValueError(f"pin_sector: start has {len(sz)} sites, spec {spec.N}")
        signs = {x: int(np.prod(np.sign(sz[allc[x]]))) for x in xs}
    else:
        if W not in (1, -1):
            raise ValueError("pin_sector: W must be +-1")
        signs = {x: int(W) for x in xs}
    is_bfg = spec.params.get("model") == "BFG"
    if mu is None:
        mu = float(spec.params["Delta"]) if is_bfg else 1.0
    if is_bfg and 4 * mu <= abs(float(spec.params["Delta"])):
        warnings.warn(f"pin_sector: mu = {mu} cannot hold W = -1 against the ends' Ising cost Delta = "
                      f"{spec.params['Delta']} (needs 4 mu > Delta; default mu = Delta)", stacklevel=2)
    terms = list(spec.terms) + [(complex(-mu * signs[x] * 2 ** len(allc[x])),
                                 tuple(("Sz", int(s)) for s in sorted(allc[x]))) for x in xs]
    pin = {"mu": float(mu), "cuts": xs, "signs": [signs[x] for x in xs]}
    return ModelSpec(N=spec.N, terms=terms, sites=spec.sites, symmetry=list(spec.symmetry), lattice=spec.lattice,
                     params=dict(spec.params, pin=pin), name=spec.name + "_pin" + "".join(f"{s:+d}" for s in
                                                                                          pin["signs"]), bc=spec.bc)


def column_sites(spec_or_N, Lx: int, columns) -> list:
    """Sites of the given columns of a column-ordered Lx-column lattice."""
    N = spec_or_N.N if isinstance(spec_or_N, ModelSpec) else int(spec_or_N)
    cs = N // Lx
    return [s for x in columns for s in range(x * cs, (x + 1) * cs)]


def bulk_energy(spec: ModelSpec, psi, sites, symmetry="U1:Sz", groups=None) -> float:
    """Energy per site of the region ``sites`` (``region_spec``, with ``groups``) on a TeNPy finite MPS."""
    from .backends.tenpy_backend import TenpyBackend
    sub = region_spec(spec, sites, groups=groups)
    M, const = TenpyBackend().build(sub, symmetry)
    return float((np.real(M.H_MPO.expectation_value(psi)) + const) / len(sites))


# ---- the bulk as an iMPS, and its momentum polarization -------------------------------------------------------------
def _start_map(psi, b0, b1):
    """A start for the gauge map between bonds b0 and b1 (legs vR*, vR as TeNPy's left environments): Schmidt states
    paired by charge (shifted by the cell's charge Q) and rank of their Schmidt value. Returns (X, Q)."""
    from tenpy.linalg import np_conserved as npc
    la, lb = np.asarray(psi.get_SL(b0)), np.asarray(psi.get_SL(b1))
    legs = [psi.get_B(b0, "A").get_leg("vL"), psi.get_B(b1, "A").get_leg("vL").conj()]
    X = np.zeros((len(la), len(lb)))
    if _has_charges(psi):
        qa, qb = left_charges(psi, b0), left_charges(psi, b1)
        Q = int(round(np.sum(lb ** 2 * qb) / np.sum(lb ** 2) - np.sum(la ** 2 * qa) / np.sum(la ** 2)))
        for q in np.unique(qa):
            ia = np.nonzero(qa == q)[0][np.argsort(-la[qa == q], kind="stable")]
            ib = np.nonzero(qb == q + Q)[0][np.argsort(-lb[qb == q + Q], kind="stable")]
            n = min(len(ia), len(ib))
            X[ia[:n], ib[:n]] = 1.0
        qt = psi.chinfo.make_valid([-Q])
    else:
        Q, qt = 0, None
        ia, ib = np.argsort(-la, kind="stable"), np.argsort(-lb, kind="stable")
        n = min(len(ia), len(ib))
        X[ia[:n], ib[:n]] = 1.0
    T = npc.Array.from_ndarray(X, legs, qtotal=qt)
    T.iset_leg_labels(["vR*", "vR"])
    return T, Q


def bulk_imps(psi, sites_per_column: int, x: int | None = None, ncol: int = 1, n_iter: int = 3):
    """An iMPS of the bulk of a finite cylinder state (module docstring): the left-canonical tensors of the columns
    [x, x + ncol) (default: the cell that ends at the middle column boundary), closed on themselves by the gauge map
    between the cell's two boundary bonds, found by ``n_iter`` steps of the mixed transfer matrix starting n_iter
    cells further left; then brought into canonical form. Refuses a cell that carries S^z (charge Q != 0) or whose two
    boundary bonds differ in dimension. Returns (iMPS, info) with info: x, ncol, Q, chi, ``x_spread`` = 1 - s_min /
    s_max of the converged map (0 for a uniform bulk), ``x_change`` = || W(n_iter) - W(n_iter - 1) || / sqrt(chi) of
    its unitary part, ``schmidt_diff`` = max |Lambda_iMPS - Lambda_finite| at the cell's left bond, ``norm_err``."""
    from tenpy.linalg import np_conserved as npc
    from tenpy.networks.mps import MPS
    if np.linalg.norm(psi.norm_test()) > 1e-8:
        psi = psi.copy()
        psi.canonical_form()
    cs = int(sites_per_column)
    Lx = psi.L // cs
    cell = ncol * cs
    x = Lx // 2 - ncol if x is None else int(x)
    b0 = (x - n_iter * ncol) * cs
    if n_iter < 1 or b0 < 0 or (x + ncol) * cs > psi.L - 1 or x < 1:
        raise ValueError(f"bulk_imps: cell [{x}, {x + ncol}) with {n_iter} cells before it does not fit in {Lx} "
                         "columns (the cell's right bond must be inside, and the first cell must start at column >= 0)")
    X, Q = _start_map(psi, b0, b0 + cell)
    if Q:
        raise ValueError(f"bulk_imps: the cell carries charge 2 S^z = {Q}; pick a neutral cell (ncol)")
    Ws = []
    for j in range(n_iter):
        bra0, ket0 = b0 + j * cell, b0 + (j + 1) * cell
        for i in range(cell):
            A_ket = psi.get_B(ket0 + i, "A")
            A_bra = psi.get_B(bra0 + i, "A")
            X = npc.tensordot(X, A_ket, axes=("vR", "vL"))
            X = npc.tensordot(A_bra.conj(), X, axes=(["vL*", "p*"], ["vR*", "p"]))
        X.itranspose(["vR*", "vR"])
        X /= npc.norm(X)
        U, sv, Vh = npc.svd(X, inner_labels=["x", "x*"])
        Ws.append(npc.tensordot(U, Vh, axes=("x", "x*")).itranspose(["vR*", "vR"]))
    if X.shape[0] != X.shape[1]:
        raise ValueError(f"bulk_imps: the cell's boundary bonds have dimensions {X.shape}; pick a saturated bulk cell")
    W = Ws[-1]
    change = float(npc.norm(Ws[-1] - Ws[-2]) / np.sqrt(X.shape[0])) if len(Ws) > 1 else None
    s0 = x * cs
    Bs = [psi.get_B(s0 + i, "A") for i in range(cell - 1)]
    last = npc.tensordot(psi.get_B(s0 + cell - 1, "A"), W.conj(), axes=("vR", "vR*"))
    last.iset_leg_labels(["vL", "p", "vR"])
    Bs.append(last)
    SVs = [np.asarray(psi.get_SL(s0 + i)) for i in range(cell)] + [np.asarray(psi.get_SL(s0))]
    imps = MPS(list(psi.sites[s0:s0 + cell]), Bs, SVs, bc="infinite", form="A")
    imps.canonical_form()
    lam_i = np.sort(np.asarray(imps.get_SL(0)))[::-1]
    lam_f = np.sort(np.asarray(psi.get_SL(s0)))[::-1]
    n = max(len(lam_i), len(lam_f))
    diff = float(np.max(np.abs(np.pad(lam_i, (0, n - len(lam_i))) - np.pad(lam_f, (0, n - len(lam_f))))))
    info = {"x": x, "ncol": ncol, "n_iter": n_iter, "Q": Q, "chi": int(X.shape[0]),
            "x_spread": float(1 - np.min(sv) / np.max(sv)), "x_change": change, "schmidt_diff": diff,
            "norm_err": float(np.linalg.norm(imps.norm_test()))}
    return imps, info


def momentum_polarization(psi, Ty, sites_per_column: int, Ly: int, x: int | None = None, ncol: int = 1,
                          n_iter: int = 3, trunc_par=None, discarded=0.0) -> dict:
    """h - c/24 mod 1 of a finite cylinder state, read on the iMPS of its bulk (``bulk_imps``; module docstring) by
    ``infinite.momentum_polarization`` with the translation ``Ty`` (new site i <- old site Ty[i], e.g.
    ``lattice.kagome(Lx, Ly).translations["Ty"]``) restricted to the cell. Returns that record (h_minus_c24_mod1,
    theta, abs_rho_U, abs_rho_ULy, ULy_dev_weighted, ov, trunc_err, ...) with ``bulk`` (the extraction's info) and
    ``error`` = (ULy_dev_weighted + Ly (trunc_err + discarded + 1e-13)) / (2 pi abs_rho_U), as ``anyons.mp_error``
    (``discarded``: the run's discarded weight)."""
    imps, info = bulk_imps(psi, sites_per_column, x=x, ncol=ncol, n_iter=n_iter)
    s0 = info["x"] * int(sites_per_column)
    cell = ncol * int(sites_per_column)
    perm = [int(Ty[s0 + i]) - s0 for i in range(cell)]
    if sorted(perm) != list(range(cell)):
        raise ValueError("momentum_polarization: Ty does not map the cell's columns onto themselves")
    rec = I.momentum_polarization(imps, perm, Ly, trunc_par=trunc_par)
    z = rec["abs_rho_U"]
    num = rec["ULy_dev_weighted"] + Ly * (float(rec.get("trunc_err") or 0.0) + float(discarded) + 1e-13)
    rec["error"] = float(num / (TWO_PI * z)) if z > 0 else float("inf")
    rec["bulk"] = info
    return rec


def modular(mps: dict, snap_tol=0.06, h_tol=0.02) -> dict:
    """T and the inferred S from finite-cylinder momentum polarizations {label: ``momentum_polarization`` record} (labels:
    tuples of signs, the all-plus one the vacuum), as ``anyons.modular`` does for iMPS sectors: h_a - h_vacuum mod 1,
    snapped to multiples of 1/4 within ``snap_tol``; a sector whose error estimate exceeds ``h_tol`` is refused."""
    labels = sorted(mps, reverse=True)
    vac = labels[0]
    if any(x != 1 for x in vac):
        raise ValueError(f"no vacuum sector (all-plus label) among {labels}")
    err = {a: float(mps[a]["error"]) for a in labels}
    weak = {a: err[a] for a in labels if err[a] > h_tol or mps[a]["ov"][0] < 0.99}
    if weak:
        raise ValueError(f"modular: momentum polarization has no phase to read in {weak} (error estimate > {h_tol}) "
                         "or the bulk is not invariant around the cylinder (|ov| < 0.99)")
    h0 = mps[vac]["h_minus_c24_mod1"]
    h = {a: (mps[a]["h_minus_c24_mod1"] - h0) % 1.0 for a in labels}
    exact = {a: (round(4 * h[a]) / 4) % 1.0 for a in labels}
    dev = {a: I.mod1_distance(h[a], exact[a]) for a in labels}
    out = {"labels": labels, "h": h, "h_error": {a: err[a] + (err[vac] if a != vac else 0.0) for a in labels},
           "deviation": dev, "T": np.exp(TWO_PI * 1j * np.array([h[a] for a in labels])), "S": None, "S_kind": None}
    if any(dev[a] > snap_tol for a in labels):
        out["note"] = f"spins not within {snap_tol} of a multiple of 1/4: {h}"
        return out
    S = A.inferred_s(labels, exact)
    u = float(np.linalg.norm(S @ np.conj(S).T - np.eye(len(S))))
    if u < 1e-9:
        out.update(S=S, S_kind="inferred", unitarity=u)
    else:
        out["note"] = f"the spins {exact} do not give a unitary S: not all sectors, or not a modular theory"
    return out
