"""Finite cylinders (``dmrg_suite.finite_cyl``): entanglement records
against exact diagonalization and between backends, the plain MPS export read into TeNPy, start states and loops of
the finite kagome cylinders, and the anyon readout (T, inferred S, gamma) of the finite kagome toric code.

Tier 0 runs on TeNPy alone in seconds to a minute; the Julia rows need ``DMRG_SUITE_JULIA`` (GPU rows also
``DMRG_SUITE_GPU=1``), as in tests/test_s4.py. Set DMRG_SUITE_RECORDS=<file.jsonl> to append the measured numbers."""
import json
import math
import os
import shutil
import subprocess

import numpy as np
import pytest

from dmrg_suite import anyons as A, ed, finite_cyl as F, lattice as L, model as M, run
from dmrg_suite.backends import Schedule, Unsupported, chi_ramp

HAVE_JULIA = bool(os.environ.get("DMRG_SUITE_JULIA") or shutil.which("julia"))
HAVE_GPU = os.environ.get("DMRG_SUITE_GPU") == "1"
needs_julia = pytest.mark.skipif(not HAVE_JULIA, reason="no julia (set DMRG_SUITE_JULIA)")
needs_gpu = pytest.mark.skipif(not (HAVE_JULIA and HAVE_GPU), reason="no GPU (set DMRG_SUITE_GPU=1 on a GPU node)")
JL = ["itensors", pytest.param("itensors-gpu", marks=[pytest.mark.gpu, needs_gpu])]
LN2 = math.log(2)
TORIC_S = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2   # labels ++, +-, -+, --
LABELS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
RAW = {"eigsolve_krylovdim": 10, "eigsolve_maxiter": 2}      # field note SG run 4 (ITensors' local solver)


@pytest.fixture
def record():
    path = os.environ.get("DMRG_SUITE_RECORDS")

    def keys(o):
        if isinstance(o, dict):
            return {str(k): keys(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [keys(v) for v in o]
        if isinstance(o, np.ndarray):
            return keys(o.tolist())
        if isinstance(o, complex):
            return [o.real, o.imag]
        return o

    def rec(row, **kw):
        if path:
            with open(path, "a") as f:
                f.write(json.dumps(keys({"row": row, **kw}), default=str) + "\n")
    return rec


# ---- references ---------------------------------------------------------------------------------------------------
def exact_record(spec, bonds, twoSz=0):
    """Entanglement record of the ED ground state (spin 1/2): Schmidt values per left-block charge by SVD."""
    w, v, states = ed.ground_state(spec, twoSz=twoSz, k=2, vectors=True)
    assert w[1] - w[0] > 1e-6, "degenerate ground state: no unique reference"
    N = spec.N
    full = np.zeros(2 ** N, dtype=complex)
    full[states] = v[:, 0]
    rec = {"S_vn": [], "S_renyi2": [], "spectra": {}}
    for b in range(1, N):
        Mx = full.reshape(2 ** (N - b), 2 ** b)          # rows: sites b..N-1, columns: sites 0..b-1 (low bits)
        left = np.arange(2 ** b)
        q = b - 2 * np.array([bin(x).count("1") for x in left])     # 2 S^z of the left block (bit 1 = down)
        vals, chg = [], []
        for c in np.unique(q):
            s = np.linalg.svd(Mx[:, q == c], compute_uv=False)
            vals += list(s)
            chg += [int(c)] * len(s)
        vals, chg = np.array(vals), np.array(chg)
        a, r2 = F._entropies(vals ** 2)
        rec["S_vn"].append(a)
        rec["S_renyi2"].append(r2)
        if b in bonds:
            o = np.argsort(-vals, kind="stable")
            rec["spectra"][str(b)] = {"schmidt": vals[o].tolist(), "charge_2Sz": chg[o].tolist()}
    return rec


def xxz_chain(N=10):
    return M.j_xxz(L.chain(N), (1.0,), 0.7, name=f"xxz_chain_{N}_D0.7")


def kagome12():
    """12-site kagome cylinder (2 columns of 2 cells) of the BFG model: unique ground state at S^z = 0."""
    return M.bfg_kagome(L.kagome(2, 2, "cylinder", nshells=1), J=1.0, Delta=2.0)


def tri16():
    return M.j_xxz(L.triangular(4, 4, "cylinder"), (1.0,), 1.0)


def write_export_py(psi, path, S=0.5):
    """A dmrg_suite.mps/1 file written from Python as the Julia driver writes it (h5py sees Julia's arrays with the
    axes reversed: (right, site, left); site positions in the suite's order S^z = S - p)."""
    import h5py
    site = psi.sites[0]
    szd = np.real(np.diag(site.get_op("Sz").to_ndarray()))
    order = np.argsort([round(S - z) for z in szd])            # suite position p -> TeNPy basis index
    with h5py.File(path, "w") as f:
        f.attrs.update(schema="dmrg_suite.mps/1", N=psi.L, S=S, qns=int(psi.chinfo.qnumber > 0), energy=0.0,
                       eltype="Float64", model_hash="")
        for k in range(psi.L):
            B = psi.get_B(k, "B").itranspose(["vL", "p", "vR"]).to_ndarray()[:, order, :]
            f.create_dataset(f"B{k}", data=B.transpose(2, 1, 0))


# ---- tier 0: TeNPy and the pure-Python parts ------------------------------------------------------------------------
@pytest.mark.tier0
def test_default_bonds():
    spec = M.bfg_kagome(L.kagome(4, 2, "cylinder", nshells=1), Delta=2.0)
    assert F.default_bonds(spec) == [6, 12, 18]
    assert F.default_bonds(xxz_chain(10)) == [1, 2, 3, 4, 5, 6, 7, 8, 9]      # a chain: every site is a column
    assert F.options(spec, {}) == {"spectrum_bonds": [6, 12, 18], "per_sweep": False}
    with pytest.raises(ValueError):
        F.options(spec, {"bonds": [3]})
    with pytest.raises(ValueError):
        F.options(spec, {"spectrum_bonds": [24]})


@pytest.mark.tier0
@pytest.mark.parametrize("make", [xxz_chain, kagome12])
def test_tenpy_entanglement_against_ed(make, tmp_path):
    """Entropies at every bond, Schmidt values per left-block charge, and the charge identity
    sum_k p_k q_k / 2 = sum_{i < b} <S^z_i> on a state with S^z != 0 on the left of most cuts."""
    spec = make()
    bonds = list(range(1, spec.N))
    sch = Schedule(chi=[64] * 6 + [256] * 6, mixer_sweeps=4, solver_tol=1e-13, cutoff=1e-14)
    gs, obs, _ = run.ground_state(spec, "tenpy", sch, entanglement={"spectrum_bonds": bonds}, measure=["Sz"],
                                  out=tmp_path / "r.h5", allow_dirty=True)
    ent = gs.extra["entanglement"]
    ref = exact_record(spec, bonds)
    d = F.compare_entanglement(ent, ref)
    assert d["S_vn"] < 1e-9 and d["S_renyi2"] < 1e-9 and d["max_schmidt"] < 1e-8, d
    cum = np.concatenate([[0.0], np.cumsum(obs["Sz"])])
    for b in bonds:
        r = ent["spectra"][str(b)]
        p = np.asarray(r["schmidt"]) ** 2
        assert abs(np.sum(p * np.asarray(r["charge_2Sz"])) / 2 - cum[b]) < 1e-9
    import h5py
    with h5py.File(tmp_path / "r.h5") as f:
        assert np.allclose(f["entanglement/S_vn"][()], ent["S_vn"])
        assert list(f["entanglement/spectra"]) == sorted(str(b) for b in bonds)
    assert json.loads((tmp_path / "r.json").read_text())["extra"]["entanglement"]["S_vn"] == ent["S_vn"]


@pytest.mark.tier0
def test_entanglement_options_refused_where_not_offered():
    with pytest.raises(Unsupported):
        run.ground_state(xxz_chain(8), "tenpy", chi_ramp(32), entanglement={"per_sweep": True})
    with pytest.raises(Unsupported):
        run.ground_state(xxz_chain(8), "tenpy", chi_ramp(32), save_psi="x.h5")
    with pytest.raises(Unsupported):
        run.ground_state(xxz_chain(8), "block2", chi_ramp(32), entanglement={})


@pytest.mark.tier0
def test_export_format_round_trip(tmp_path):
    """load_mps reads the plain export (written here as Julia writes it) into the same state, with charges."""
    spec = kagome12()
    gs, _, _ = run.ground_state(spec, "tenpy", Schedule(chi=[64] * 4 + [256] * 6, mixer_sweeps=3, solver_tol=1e-13))
    write_export_py(gs.psi, tmp_path / "psi.h5")
    psi, attrs = F.load_mps(tmp_path / "psi.h5")
    assert attrs["schema"] == F.MPS_SCHEMA and psi.L == spec.N
    assert abs(abs(F.overlap(gs.psi, psi)) - 1) < 1e-12
    bonds = F.default_bonds(spec)
    d = F.compare_entanglement(F.entanglement(psi, bonds), F.entanglement(gs.psi, bonds))
    assert d["S_vn"] < 1e-12 and d["max_schmidt"] < 1e-12, d
    for b in bonds:
        assert np.array_equal(np.sort(F.left_charges(psi, b)), np.sort(F.left_charges(gs.psi, b)))


@pytest.mark.tier0
@pytest.mark.parametrize("Ly,ncol,Lx", [(2, 2, 6), (4, 2, 8), (6, 2, 4)])
@pytest.mark.parametrize("W", [1, -1])
def test_hexagon_rule_start_finite(Ly, ncol, Lx, W):
    """Site order of lattice.kagome(Lx, Ly, 'cylinder'), three up and three down on every complete hexagon, total
    S^z = 0, and prod 2 S^z = W on the cut of every inner column (even Ly)."""
    sz = np.array(M.hexagon_rule_start(Ly, ncol, W=W, Lx=Lx))
    lat = L.kagome(Lx, Ly, "cylinder", nshells=1)
    assert len(sz) == lat.N and abs(sz.sum()) < 1e-12
    assert all(abs(sz[list(h)].sum()) < 1e-12 for h in lat.plaquettes["hexagon"])
    cuts = F.kagome_cuts(Lx, Ly)
    assert sorted(cuts) == list(range(1, Lx - 1))
    for x, cut in cuts.items():
        assert len(cut) == 2 * Ly and np.prod(2 * sz[cut]) == W, (x, cut)
    with pytest.raises(ValueError):
        M.hexagon_rule_start(Ly, ncol, W=W, Lx=Lx + 1)


@pytest.mark.tier0
@pytest.mark.parametrize("Lx,Ly", [(3, 2), (4, 3)])
def test_kagome_toric_code_finite_conserves_every_loop(Lx, Ly):
    """In the rotated frame every term is a product of S^x and S^z and every loop a product of S^z: they commute iff
    the term has an even number of S^x on the loop's sites."""
    spec = M.kagome_toric_code_finite(Lx, Ly, hz=0.1, hx=0.2, mu=0.3, edge_h=0.5)
    loops = M.kagome_toric_code_loop_sites(Lx, Ly)
    assert len(loops) == 2 * Lx and all(len(v) == (Ly if k[0] == "z" else 2 * Ly) for k, v in loops.items())
    for c, ops in spec.terms:
        assert all(o in ("Sx", "Sz") for o, _ in ops)
        for k, sites in loops.items():
            assert sum(o == "Sx" and s in sites for o, s in ops) % 2 == 0, (ops, k)
    start = M.kagome_toric_code_start(Ly, Lx, (-1, 1))
    for (kind, x), sites in loops.items():
        assert np.prod([2 * start[s] for s in sites]) == (-1 if kind == "z" else 1)


def toric_state(Lx, Ly, chi, lab, backend="tenpy", field=0.0, edge_h=0.3):
    """One loop sector of the finite kagome toric code (sector start, loop pin mu = 1): ``field`` on every site, or
    with field 0 an exact toric-code bulk and the end spins fixed by ``edge_h``."""
    spec = M.kagome_toric_code_finite(Lx, Ly, hz=field, hx=field, mu=1.0, sectors=lab, edge_h=edge_h)
    sch = Schedule(chi=[chi] * 12, mixer_sweeps=4, solver_tol=1e-12, cutoff=1e-12,
                   init=M.kagome_toric_code_start(Ly, Lx, lab), raw_options=RAW if "itensors" in backend else None)
    gs, _, _ = run.ground_state(spec, backend, sch, symmetry=None)
    return spec, gs


def bulk_loops(Lx, Ly):
    return {k: s for k, s in M.kagome_toric_code_loop_sites(Lx, Ly).items() if 1 <= k[1] <= Lx - 2}


def loops_match(vals, lab, tol):
    return all(abs(x - (lab[0] if k[0] == "z" else lab[1])) < tol for k, x in vals.items())


@pytest.mark.tier1
def test_toric_code_finite_sectors_and_gamma(record):
    """The finite kagome toric code with an exact bulk (end fields only), Lx = 6, Ly = 2 and 3: in each of the four
    loop sectors the bulk loops keep their label, the bulk energy per site is the same in every sector, and the
    middle-cut entropies give gamma = ln 2 from the two widths."""
    Lx, ent = 6, {}
    for Ly, chi in ((2, 64), (3, 128)):
        cs = 3 * Ly
        Eb = {}
        for lab in LABELS:
            spec, gs = toric_state(Lx, Ly, chi, lab)
            v = F.loops(gs.psi, bulk_loops(Lx, Ly))
            assert loops_match(v, lab, 1e-8), (Ly, lab, v)
            Eb[lab] = F.bulk_energy(spec, gs.psi, F.column_sites(spec, Lx, [2, 3]), symmetry=None)
            ent.setdefault(lab, {})[Ly] = (F.entanglement(gs.psi)["S_vn"][Lx // 2 * cs - 1], 1e-9)
        record("toric_finite_sectors", Ly=Ly, bulk_E={str(k): v for k, v in Eb.items()},
               S_mid={str(k): v[Ly][0] for k, v in ent.items()})
        assert max(Eb.values()) - min(Eb.values()) < 1e-9, Eb
    g = A.tee(ent)
    record("toric_finite_tee", tee={str(k): v for k, v in g.items()})
    for lab in LABELS:
        assert abs(g[lab]["gamma"] - LN2) < 1e-6, g[lab]


@pytest.mark.tier1
def test_toric_code_finite_modular(record):
    """The finite kagome toric code in a field 0.05 on every site (8 x 4, as the iMPS check in tests/test_anyons.py): the
    iMPS of the bulk (one column, closed after three cells of power iteration) gives T = diag(1, 1, 1, -1) to 1e-3 and
    the exact inferred S. The block readout that this replaced read h = 0 in all four sectors (8 x 3)."""
    Lx, Ly = 8, 4
    lat = L.kagome(Lx, Ly, "cylinder", nshells=1)
    mps = {}
    for lab in LABELS:
        spec, gs = toric_state(Lx, Ly, 64, lab, field=0.05, edge_h=0.0)
        assert loops_match(F.loops(gs.psi, bulk_loops(Lx, Ly)), lab, 1e-6)
        mps[lab] = F.momentum_polarization(gs.psi, lat.translations["Ty"], 3 * Ly, Ly, ncol=1, n_iter=3,
                                           discarded=gs.sweeps[-1]["max_discarded_weight"])
    r = F.modular(mps)
    record("toric_finite_modular", h=r["h"], h_error=r["h_error"], T=r["T"], S=r["S"],
           mp={k: {kk: vv for kk, vv in m.items() if kk != "legacy"} for k, m in mps.items()})
    assert r["labels"] == LABELS and np.abs(r["T"] - np.array([1, 1, 1, -1])).max() < 1e-3, r
    assert all(m["bulk"]["x_spread"] < 1e-3 and m["bulk"]["schmidt_diff"] < 1e-6 for m in mps.values())
    assert r["S_kind"] == "inferred" and np.abs(r["S"] - TORIC_S).max() < 1e-12


# ---- BFG sectors on a finite cylinder: the pin and the hexagon-grouped bulk energy (campaign t5-fincyl findings) ---
def classical_energy(spec, sz):
    """<H> on a product state of S^z values ``sz``: terms of S^z only (a term with S^+, S^- or S^x, S^y on distinct
    sites vanishes on a product state)."""
    E = 0.0
    for c, ops in spec.terms:
        if all(o == "Sz" for o, _ in ops):
            E += float(np.real(c)) * float(np.prod([sz[s] for _, s in ops]))
        else:
            assert len({s for _, s in ops}) == len(ops), ops
    return E


@pytest.mark.tier0
def test_compare_entanglement_values_at_the_floor():
    """A Schmidt value just above the floor in one record and its partner just below it in the other differ by their
    difference, not by the value (the 24-site Heisenberg row of campaign t5-fincyl read 1.0e-7 for a 2e-9 tail); a
    value with no partner still counts in full."""
    a = {"S_vn": [0.1], "S_renyi2": [0.1], "spectra": {"4": {"schmidt": [0.9, 0.3, 1.0002e-7, 5e-8],
                                                                "charge_2Sz": [0, 0, 0, 0]}}}
    b = {"S_vn": [0.1], "S_renyi2": [0.1], "spectra": {"4": {"schmidt": [0.9, 0.3, 0.9999e-7],
                                                                "charge_2Sz": [0, 0, 0]}}}
    d = F.compare_entanglement(a, b)
    assert abs(d["max_schmidt"] - 3e-11) < 1e-15, d
    b["spectra"]["4"] = {"schmidt": [0.9, 0.3], "charge_2Sz": [0, 0]}
    assert abs(F.compare_entanglement(a, b)["max_schmidt"] - 1.0002e-7) < 1e-15
    b["spectra"]["4"] = {"schmidt": [0.9, 0.3, 1.0002e-7], "charge_2Sz": [0, 0, 2]}     # another sector: no partner
    assert abs(F.compare_entanglement(a, b)["max_schmidt"] - 1.0002e-7) < 1e-15


@pytest.mark.tier0
@pytest.mark.parametrize("Ly,Lx", [(4, 8), (6, 6)])
def test_bfg_hexagon_grouped_bulk_and_pin(Ly, Lx):
    """On every hexagon-rule product state the BFG energy of two bulk columns counted per hexagon is exactly -Delta/4
    per site (each complete hexagon holds -3 Delta / 4), whatever the sector; ``pin_sector`` adds -mu s_x W(x) on the
    cuts x = 1 and Lx - 2 (from W or from the start state), conserves S^z, and costs +2 mu on the other sector."""
    lat = L.kagome(Lx, Ly, "cylinder", nshells=1)
    spec = M.bfg_kagome(lat, J=1.0, Delta=20.0)
    hexes = L.kagome_hexagons(lat)
    sites = F.column_sites(spec, Lx, [Lx // 2 - 1, Lx // 2])
    region = F.region_spec(spec, sites, groups=hexes)
    for W in (1, -1):
        sz = M.hexagon_rule_start(Ly, 2, W=W, Lx=Lx)
        assert abs(classical_energy(region, sz) / len(sites) + 20.0 / 4) < 1e-12
        p_w, p_s = F.pin_sector(spec, mu=0.7, W=W), F.pin_sector(spec, mu=0.7, start=sz)
        assert p_w.hash() == p_s.hash() and p_w.params["pin"] == {"mu": 0.7, "cuts": [1, Lx - 2], "signs": [W, W]}
        assert len(p_w.terms) == len(spec.terms) + 2
        assert all(o == "Sz" for _, ops in p_w.terms[-2:] for o, _ in ops)
        assert abs(classical_energy(p_w, sz) - classical_energy(spec, sz) + 1.4) < 1e-12
        other = M.hexagon_rule_start(Ly, 2, W=-W, Lx=Lx)
        assert abs(classical_energy(p_w, other) - classical_energy(spec, other) - 1.4) < 1e-12
    with pytest.raises(ValueError):
        F.pin_sector(spec, W=1, cuts=[0])
    with pytest.raises(ValueError):
        F.pin_sector(M.j_xxz(L.triangular(4, 4, "cylinder"), (1.0,), 1.0), W=1)


@pytest.mark.tier0
@pytest.mark.parametrize("Ly,Lx", [(4, 6), (4, 8), (6, 6)])
def test_bfg_ends_choose_the_sector_and_the_pin_outweighs_them(Ly, Lx):
    """The open ends of a BFG kagome cylinder favour W = +1 by Delta (campaign t5-fincyl2: a W = -1 run pinned with
    mu = 1 at Delta = 20 ended in W = +1 on every cut, the pinned ones too): every partial hexagon of the ends holds an
    even number of sites, the W = +1 hexagon-rule start has no charged partial hexagon and the W = -1 start one at
    each end (S^z = +-1), so their Ising energies differ by Delta (the minimum over every configuration of the end
    columns: an exhaustive search on the 8 x 4 and 6 x 4 cylinders at Delta = 20 and the 12 x 4 cylinder at
    Delta = 10). ``pin_sector`` defaults to mu = Delta for BFG (a sector flip then costs 4 mu = 4 Delta) and warns
    when 4 mu <= Delta."""
    Delta = 20.0
    lat = L.kagome(Lx, Ly, "cylinder", nshells=1)
    spec = M.bfg_kagome(lat, J=1.0, Delta=Delta)
    part = [h for h in L.kagome_hexagons(lat, partial=True) if len(h) < 6]
    assert part and all(len(h) % 2 == 0 for h in part)
    sz = {W: M.hexagon_rule_start(Ly, 2, W=W, Lx=Lx) for W in (1, -1)}
    charged = {W: sorted(abs(sum(sz[W][s] for s in h)) for h in part if abs(sum(sz[W][s] for s in h)) > 1e-9)
               for W in (1, -1)}
    assert charged == {1: [], -1: [1.0, 1.0]}, charged
    assert abs(classical_energy(spec, sz[-1]) - classical_energy(spec, sz[1]) - Delta) < 1e-9
    p = F.pin_sector(spec, W=-1)
    assert p.params["pin"]["mu"] == Delta
    # under the default pin the W = -1 start lies below the W = +1 one by 4 mu - Delta = 3 Delta
    assert abs(classical_energy(p, sz[1]) - classical_energy(p, sz[-1]) - 3 * Delta) < 1e-9
    with pytest.warns(UserWarning, match="4 mu > Delta"):
        F.pin_sector(spec, mu=1.0, W=-1)
    assert F.pin_sector(M.kagome_toric_code_finite(Lx, Ly), W=1).params["pin"]["mu"] == 1.0    # not BFG: mu = 1


@pytest.mark.tier1
@pytest.mark.parametrize("W", [1, -1])
def test_bfg_pinned_sector_kept(W, record):
    """The 6 x 4 BFG cylinder at Delta = 20 from a hexagon-rule start of parity W, pinned on the cuts x = 1 and 4
    (default mu = Delta), TeNPy with the mixer: every inner cut x = 1 .. 4 keeps the sign W (|W(x)| > 0.9), and the
    energy of H (the unpinned spec) is the run's energy plus mu sum s_x <W(x)>. With mu = 1 (campaign t5-fincyl2) the
    W = -1 run ended with W(x) = +0.98 on every cut: the ends' cost Delta of W = -1 outweighed the pin's 4 mu."""
    Lx, Ly, Delta = 6, 4, 20.0
    spec = M.bfg_kagome(L.kagome(Lx, Ly, "cylinder", nshells=1), J=1.0, Delta=Delta)
    pinned = F.pin_sector(spec, W=W)
    mu = pinned.params["pin"]["mu"]
    assert mu == Delta
    sch = Schedule(chi=[32] * 4 + [64] * 8, mixer_sweeps=8, mixer=1e-3, solver_tol=1e-10, cutoff=1e-12,
                   init=M.hexagon_rule_start(Ly, 2, W=W, Lx=Lx))
    gs, _, _ = run.ground_state(pinned, "tenpy", sch)
    v = F.loops(gs.psi, F.kagome_cuts(Lx, Ly))
    EH = F.bulk_energy(spec, gs.psi, list(range(spec.N))) * spec.N
    record("bfg_pinned_6x4", W=W, loops=v, E_pinned=gs.energy, E_H=EH)
    assert all(W * v[x] > 0.9 for x in (1, 2, 3, 4)), v
    assert abs(gs.energy + mu * W * (v[1] + v[Lx - 2]) - EH) < 1e-8, (gs.energy, v, EH)


# ---- Julia rows ------------------------------------------------------------------------------------------------------
@pytest.mark.tier0
@needs_julia
@pytest.mark.parametrize("backend", JL)
def test_itensors_entanglement_matches_tenpy_and_ed(backend, tmp_path, record):
    """The 16-site triangular YC4 cylinder at the exact bond dimension: the ITensors record (every bond, spectra at
    the column bonds) equals TeNPy's and ED's; per-sweep entropies end on the final ones; the export loads into TeNPy
    as the same state, whose entanglement equals the Julia record (the same state compared)."""
    spec = tri16()
    sch = Schedule(chi=[64] * 4 + [256] * 8, mixer_sweeps=3, solver_tol=1e-13, cutoff=1e-14, raw_options=RAW)
    ent_opts = {"per_sweep": True}
    gj, _, _ = run.ground_state(spec, backend, sch, entanglement=ent_opts, save_psi=tmp_path / "psi.h5",
                                out=tmp_path / "j.h5", allow_dirty=True)
    gt, _, _ = run.ground_state(spec, "tenpy", Schedule(chi=[64] * 4 + [256] * 8, mixer_sweeps=3, solver_tol=1e-13,
                                                         cutoff=1e-14), entanglement={})
    ej, et = gj.extra["entanglement"], gt.extra["entanglement"]
    bonds = F.default_bonds(spec)
    assert sorted(ej["spectra"], key=int) == [str(b) for b in bonds]
    d_t = F.compare_entanglement(ej, et)
    d_e = F.compare_entanglement(ej, exact_record(spec, bonds))
    psi, attrs = F.load_mps(tmp_path / "psi.h5")
    d_s = F.compare_entanglement(ej, F.entanglement(psi, bonds))
    ov = abs(F.overlap(psi, gt.psi))
    last = ej["sweeps"][-1]
    d_sw = float(np.max(np.abs(np.subtract(last["S_vn"], ej["S_vn"]))))
    record("itensors_entanglement_tri16", backend=backend, vs_tenpy=d_t, vs_ed=d_e, same_state=d_s, overlap=ov,
           per_sweep_vs_final=d_sw, wall_s=ej["wall_s"])
    assert d_t["S_vn"] < 1e-8 and d_t["S_renyi2"] < 1e-8 and d_t["max_schmidt"] < 1e-8, d_t
    assert d_e["S_vn"] < 1e-8 and d_e["max_schmidt"] < 1e-8, d_e
    assert d_s["S_vn"] < 1e-10 and d_s["max_schmidt"] < 1e-10, d_s
    assert abs(ov - 1) < 1e-8 and abs(attrs["energy"] - gj.energy) < 1e-9
    assert d_sw < 1e-6 and len(ej["sweeps"]) == len(sch.chi)
    assert all("S_vn_mid" in r for r in gj.sweeps) and abs(gj.sweeps[-1]["S_vn_mid"] - ej["S_vn"][spec.N // 2 - 1]) < 1e-6
    import h5py
    with h5py.File(tmp_path / "j.h5") as f:
        assert f["entanglement/S_vn_sweeps"].shape == (len(sch.chi), spec.N - 1)
        assert np.allclose(f["entanglement/spectra/8/schmidt"][()], ej["spectra"]["8"]["schmidt"])


@pytest.mark.tier0
@needs_julia
@pytest.mark.parametrize("backend", JL)
def test_itensors_loops_and_bulk_energy(backend):
    """Loops and bulk energy of a kept ITensors state equal TeNPy's on one sector of the 6 x 2 toric code."""
    from dmrg_suite.backends import get_backend
    Lx, Ly, lab = 6, 2, (-1, 1)
    spec, gt = toric_state(Lx, Ly, 64, lab)
    _, gj = toric_state(Lx, Ly, 64, lab, backend=backend)
    be = get_backend(backend)
    loops = M.kagome_toric_code_loop_sites(Lx, Ly)
    vj = be.expect_products(F.loop_products(loops), gs=gj).real
    vt = [F.loops(gt.psi, {k: s})[k] for k, s in sorted(loops.items())]
    assert np.abs(vj - vt).max() < 1e-8, (vj, vt)
    sites = F.column_sites(spec, Lx, [2, 3])
    Ej = be.energy_of(F.region_spec(spec, sites), gj) / len(sites)
    Et = F.bulk_energy(spec, gt.psi, sites, symmetry=None)
    assert abs(Ej - Et) < 1e-9, (Ej, Et)


@pytest.mark.tier0
@needs_julia
def test_julia_driver_writes_entanglement(tmp_path):
    """The Julia driver alone: a "run" job with entanglement writes the group into the suite's result file."""
    import h5py
    from dmrg_suite.backends.itensors_backend import JL_DIR
    spec = xxz_chain(10)
    spec.save(tmp_path / "spec.json")
    out = tmp_path / "run.h5"
    job = {"verb": "run", "spec": str(tmp_path / "spec.json"), "symmetry": "U1:Sz", "sector": 0, "allow_dirty": True,
           "out": str(out), "result": str(tmp_path / "res.json"),
           "entanglement": {"spectrum_bonds": [5], "per_sweep": True},
           "schedule": chi_ramp(64, chi0=16, final_sweeps=6, solver_tol=1e-12).to_dict()}
    (tmp_path / "job.json").write_text(json.dumps(job))
    julia = os.environ.get("DMRG_SUITE_JULIA", "julia")
    p = subprocess.run([julia, f"--project={JL_DIR}", "--startup-file=no", str(JL_DIR / "driver.jl"),
                        str(tmp_path / "job.json")], capture_output=True, text=True, timeout=1800)
    assert p.returncode == 0, p.stderr[-3000:]
    ref = exact_record(spec, [5])
    with h5py.File(out) as f:
        assert np.abs(f["entanglement/S_vn"][()] - ref["S_vn"]).max() < 1e-9
        assert f["entanglement/S_vn_sweeps"].shape[1] == spec.N - 1
        q = f["entanglement/spectra/5/charge_2Sz"][()]
        s = f["entanglement/spectra/5/schmidt"][()]
        assert abs(np.sum(s ** 2 * q)) < 1e-9          # S^z = 0 and reflection: <S^z_left> = 0
    side = json.loads(out.with_suffix(".json").read_text())
    assert "entanglement" in side["extra"]
