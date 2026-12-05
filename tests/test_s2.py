"""Infinite specs (cell cut, tiling, hash of finite specs unchanged), kagome bow-ties and
winding cuts, the toric code's conserved loops (tier 0); iDMRG against exact results: the Bethe-ansatz energy of the
Heisenberg chain, the AKLT transfer-matrix spectrum, c = 1 from entanglement scaling, and momentum polarization on the
toric code in all four flux sectors (tier 1).

Set DMRG_SUITE_RECORDS=<file.jsonl> to append the measured numbers of the tier-1 rows to a file."""
import json
import math
import os

import numpy as np
import pytest

from dmrg_suite import ed, infinite as I, lattice as L, model as M, run
from dmrg_suite.backends import Schedule, Unsupported, get_backend

E_BETHE = 0.25 - math.log(2)


@pytest.fixture
def record():
    path = os.environ.get("DMRG_SUITE_RECORDS")

    def rec(row, **kw):
        if path:
            with open(path, "a") as f:
                f.write(json.dumps({"row": row, **kw}, default=float) + "\n")
    return rec


def _gs(spec, schedule, symmetry="U1:Sz"):
    gs, _, _ = run.ground_state(spec, "tenpy", schedule, symmetry=symmetry)
    return gs


# ---- tier 0 -----------------------------------------------------------------------------------------------------
@pytest.mark.tier0
def test_finite_spec_hash_unchanged_since_s1():
    # the 48-site benchmark spec, as recorded before infinite specs existed: finite JSON has no "bc" key
    spec = M.j_xxz(L.triangular(8, 6, "cylinder"), (1.0, 0.125), 1.0)
    assert "bc" not in spec.to_dict()
    assert spec.hash() == "af21bf32c686604184daf34f4ebf5c70dab23ecc6123571a06a3f798c23bba6d"


@pytest.mark.tier0
@pytest.mark.engines("tenpy")
def test_infinite_spec_roundtrip_validate_and_refusals():
    spec = M.xxz_chain_infinite(2, 1.0, 1.0)
    again = M.ModelSpec.from_json(spec.to_json())
    assert again.infinite and again.hash() == spec.hash() and '"bc":"infinite"' in spec.to_json()
    with pytest.raises(ValueError):           # smallest site outside the cell
        M.ModelSpec(N=2, terms=[(1.0, (("Sz", 2), ("Sz", 3)))], bc="infinite").validate()
    with pytest.raises(ValueError):
        ed.hamiltonian(spec)
    with pytest.raises(Unsupported):
        get_backend("block2").check(spec, "U1:Sz")
    assert run.claims(spec) == [("tenpy", "U1:Sz"), ("tenpy", "none")]


@pytest.mark.tier0
def test_cell_cut_and_tiling_agree_with_direct_builds():
    inf = M.xxz_chain_infinite(2, 0.7, 1.3)
    ring = M.j_xxz(L.chain(8, "ring"), (0.7,), 1.3 / 0.7)
    assert M.canonical_terms(M.tile(inf, 4, "ring")) == M.canonical_terms(ring)
    strip = M.j_xxz(L.chain(12), (0.7,), 1.3 / 0.7)
    cut = M.to_infinite(strip, start=4, cell=2)
    assert M.canonical_terms(cut) == M.canonical_terms(inf)
    with pytest.raises(ValueError):            # a window at the strip's end lacks the bond to the right
        M.to_infinite(strip, start=10, cell=2)


@pytest.mark.tier0
def test_kagome_bowties_cuts_and_cell_counts():
    tor = L.kagome(2, 4, "torus", nshells=1)
    bt = L.kagome_bowties(tor)
    assert len(bt) == tor.N == 24 and len(tor.plaquettes["triangle"]) == 16 and len(tor.plaquettes["hexagon"]) == 8
    for c, a1, b1, a2, b2 in bt:               # both triangles counter-clockwise, c shared
        for t in ((a1, b1, c), (a2, b2, c)):
            u, v = L.displacement(tor, t[0], t[1]), L.displacement(tor, t[0], t[2])
            assert u[0] * v[1] - u[1] * v[0] > 0 and max(np.linalg.norm(u), np.linalg.norm(v)) < 1 + 1e-9
    cut = L.kagome_cut_in_column(tor, 0)       # sublattices 0 and 2 of column 0
    assert cut == [s for s in range(12) if tor.coords[s][2] in (0, 2)]
    assert L.kagome_cut_between(L.kagome(4, 4, "torus", nshells=1), 1) == [s for s in range(24, 36)
                                                                            if s % 3 in (0, 2)]
    # one unit cell (2 columns) of an infinite Ly = 4 cylinder cut from an open 7-column strip
    strip = L.kagome(7, 4, "cylinder", nshells=1)
    CS, W0, cell = 12, 2 * 12, 2 * 12
    assert sum(W0 <= min(b) < W0 + cell for b in strip.bonds[1]) == 6 * 4 * 2
    assert len(L.window_plaquettes(strip, "hexagon", W0, cell)) == 4 * 2
    assert sum(W0 <= min(b) < W0 + cell for b in L.kagome_bowties(strip)) == 3 * 4 * 2
    assert CS == 3 * 4


@pytest.mark.tier0
def test_toric_code_loops_commute_with_h():
    # loops of both families (both diagonal: h edges are in the rotated basis) commute with H, fields included
    spec = M.toric_code_cylinder(2, 1, hz=0.3, hx=0.2, sectors=(-1, 1), mu=0.5)
    ring = M.tile(spec, 2, "ring")              # 2 x 2 torus of edges, 8 spins
    H, _ = ed.hamiltonian(ring)
    for x in (0, 1):
        for loop in ([("Sz", (x * 2 + y) * 2 + 1) for y in range(2)], [("Sz", (x * 2 + y) * 2) for y in range(2)]):
            Wm, _ = ed.hamiltonian(M.ModelSpec(N=8, terms=[(4.0, tuple(loop))]))
            C = (H @ Wm - Wm @ H).toarray()
            assert np.abs(C).max() < 1e-12


@pytest.mark.tier0
def test_given_basis_matches_sector():
    spec = M.j_xxz(L.chain(10), (1.0, 0.4), 0.8)
    H1, st = ed.hamiltonian(spec, twoSz=0)
    H2, _ = ed.hamiltonian(spec, states=st)
    assert abs(H1 - H2).max() < 1e-13


@pytest.mark.tier0
def test_measurements_restore_canonical_form():
    """string_expectation and plaquette_sz2 on an iMPS whose tensors were re-gauged (the same state, no longer in
    canonical form, as an unconverged iDMRG run can leave it) give the values of the canonical state."""
    from tenpy.networks.mps import MPS
    from tenpy.networks.site import SpinHalfSite
    np.random.seed(3)
    sites = [SpinHalfSite("Sz") for _ in range(4)]
    psi = MPS.from_random_unitary_evolution(sites, 8, ["up", "down", "up", "down"], bc="infinite")
    psi.canonical_form()
    ref = psi.copy()
    # ops and plaquettes end at bond 1-2 or start at it, where the re-gauging shows (inside a string it cancels)
    ops, plaq = [("Sigmaz", 0), ("Sigmaz", 1)], [(0, 1), (2, 3)]
    w0, q0 = I.string_expectation(ref, ops), I.plaquette_sz2(ref, plaq)
    d = 1 + 0.5 * np.random.rand(psi.get_B(1).get_leg("vR").ind_len)   # B1 -> B1 X, B2 -> X^-1 B2, X = diag(d)
    psi.set_B(1, psi.get_B(1, "B").scale_axis(d, "vR"), form="B")
    psi.set_B(2, psi.get_B(2, "B").scale_axis(1 / d, "vL"), form="B")
    assert np.linalg.norm(psi.norm_test()) > 1e-3
    bad = psi.copy()
    assert abs(I.string_expectation(psi, ops) - w0) < 1e-10
    assert np.allclose(I.plaquette_sz2(bad, plaq), q0, atol=1e-10, rtol=0)


@pytest.mark.tier0
def test_idmrg_state_has_no_null_schmidt_states():
    """TeNPy's iDMRG (mixer on for 25 sweeps, 25 more without) returned this toric-code state (Ly = 2, fermion flux,
    the tier-1 schedule) with Schmidt values from 1e-16 down to exact zeros on every bond, below its own cutoff 1e-10.
    Its norm test passed (4e-15), and its iDMRG energy was right, but the B tensors are arbitrary on those states, so
    every unweighted contraction was garbage: <W_x> = 0.57 for -1, MPO energy per site -3e29 for -1.5, transfer-matrix
    eigenvalues ~1e14 (the same mechanism broke the Ly = 6 row: loops -0.992). The backend now drops such states."""
    Ly, sectors = 2, (-1, -1)
    spec = M.toric_code_cylinder(Ly, 1, hz=0.2, hx=0.2, sectors=sectors, mu=1.0)
    sch = Schedule(chi=[32] * 10 + [64] * 10 + [256] * 30, mixer_sweeps=25, E_tol=1e-12, cutoff=1e-10,
                   degeneracy_tol=1e-8, init=M.toric_code_start(Ly, 1, sectors))
    gs = _gs(spec, sch, symmetry=None)
    psi = gs.psi
    assert min(float(np.min(psi.get_SL(i))) for i in range(psi.L)) >= 1e-10
    assert np.linalg.norm(psi.norm_test()) < 1e-10
    Mo, c = get_backend("tenpy").build(spec, None)
    assert abs(float(np.real(Mo.H_MPO.expectation_value(psi.copy()))) + c - gs.energy) < 1e-10
    lead = I.transfer_spectrum(psi.copy(), n=2, cell_length=1)[0]["leading"]
    assert abs(complex(*lead) - 1) < 1e-10, lead
    Wz, Wx = M.toric_code_loops(Ly)
    assert abs(I.string_expectation(psi.copy(), Wz) + 1) < 1e-10
    assert abs(I.string_expectation(psi.copy(), Wx) + 1) < 1e-10


@pytest.mark.tier0
def test_idmrg_heisenberg_small_chi():
    gs = _gs(M.xxz_chain_infinite(2), Schedule(chi=[32] * 30, mixer_sweeps=10, E_tol=1e-10))
    assert gs.extra["bc"] == "infinite" and abs(gs.energy - E_BETHE) < 1e-4
    assert gs.sweeps and gs.sweeps[-1]["chi"] <= 32


# ---- tier 1 -----------------------------------------------------------------------------------------------------
@pytest.mark.tier1
def test_bethe_ansatz_energy_by_idmrg(record):
    """e_inf = 1/4 - ln 2; |e(chi) - e_inf| decreases with chi and is < 5e-7 at chi = 256."""
    spec = M.xxz_chain_infinite(2)
    devs = []
    for chi in (32, 64, 128, 256):
        gs = _gs(spec, Schedule(chi=[chi] * 150, mixer_sweeps=20, E_tol=1e-12, cutoff=1e-12, solver_tol=1e-12))
        devs.append(gs.energy - E_BETHE)
        record("bethe", chi=chi, e=gs.energy, dev=gs.energy - E_BETHE, sweeps=gs.extra["n_sweeps"], wall_s=gs.wall_s)
    assert all(d > 0 for d in devs)                          # variational
    assert all(b < a for a, b in zip(devs, devs[1:])), devs
    assert devs[-1] < 5e-7, devs


@pytest.mark.tier1
def test_aklt_transfer_spectrum(record):
    """AKLT: e = -2/3 per bond; transfer-matrix eigenvalue -1/3 per site in Delta S^z = 0 and 1: xi = 1 / ln 3."""
    gs = _gs(M.aklt_chain_infinite(2), Schedule(chi=[8] * 20, mixer_sweeps=10, E_tol=1e-13, solver_tol=1e-13))
    sp = I.transfer_spectrum(gs.psi, dsz=(0, 1), n=2, cell_length=2)
    record("aklt", e=gs.energy, spectrum=sp)
    assert abs(gs.energy - (-2 / 3)) < 1e-10
    assert abs(sp[0]["abs_eta"][0] - 1 / 9) < 1e-8 and abs(sp[1]["abs_eta"][0] - 1 / 9) < 1e-8
    assert abs(sp[0]["leading"][0] - 1) < 1e-10
    assert abs(sp[1]["xi"][0] - 1 / math.log(3)) < 1e-7


@pytest.mark.tier1
@pytest.mark.parametrize("model,Jz,bar", [("heisenberg", 1.0, 0.1), ("xx", 0.0, 0.05)])
def test_central_charge_from_entanglement_scaling(model, Jz, bar, record):
    """Critical chains: S = (c/6) ln xi + const over chi = 16 ... 64 gives c = 1."""
    spec = M.xxz_chain_infinite(2, 1.0, Jz)
    S, xi = [], []
    for chi in (16, 24, 32, 48, 64):
        gs = _gs(spec, Schedule(chi=[chi] * 200, mixer_sweeps=30, E_tol=1e-13, S_tol=1e-7))
        sp = I.transfer_spectrum(gs.psi, dsz=(0, 1), n=1, cell_length=2)
        S.append(float(np.mean(gs.psi.entanglement_entropy())))
        xi.append(I.correlation_length(sp))
    fit = I.entanglement_scaling(S, xi)
    record("central_charge", model=model, chi=[16, 24, 32, 48, 64], S=S, xi=xi, **fit)
    assert abs(fit["c"] - 1) < bar, fit


@pytest.mark.tier1
@pytest.mark.parametrize("Ly", [4, 6])
@pytest.mark.parametrize("sectors,h", [((1, 1), 0.0), ((-1, 1), 0.0), ((1, -1), 0.0), ((-1, -1), 0.5)])
def test_toric_code_momentum_polarization(Ly, sectors, h, record):
    """Toric code with loop-preserving fields on an infinite cylinder (even Ly): (Ly/2pi) theta = h_a mod 1, with
    h = 0 for the vacuum and the bosons and 1/2 for the fermion (c = 0)."""
    spec = M.toric_code_cylinder(Ly, 1, hz=0.2, hx=0.2, sectors=sectors, mu=1.0)
    # chi 64 cuts through degenerate Schmidt multiplets and breaks the state; keep them whole, below 1e-10 only
    sch = Schedule(chi=[32] * 10 + [64] * 10 + [256] * 30, mixer_sweeps=25, E_tol=1e-12, cutoff=1e-10,
                   degeneracy_tol=1e-8, init=M.toric_code_start(Ly, 1, sectors))
    gs = _gs(spec, sch, symmetry=None)
    Wz, Wx = M.toric_code_loops(Ly)
    wz, wx = I.string_expectation(gs.psi, Wz).real, I.string_expectation(gs.psi, Wx).real
    mp = I.momentum_polarization(gs.psi, spec.lattice["Ty"], Ly)
    # mp carries "chi" (Schmidt states at the cut) and "Ly"; merged into one dict so no key can be passed twice
    record("toric_code_mp", **{**mp, "sectors": sectors, "e": gs.energy, "Wz": wz, "Wx": wx,
                               "chi_max": max(gs.psi.chi), "null_schmidt": gs.extra.get("null_schmidt")})
    assert abs(wz - sectors[0]) < 1e-8 and abs(wx - sectors[1]) < 1e-8
    assert mp["ov"][0] > 1 - 1e-8 and mp["ULy_dev_weighted"] < 1e-6 and mp["abs_rho_U"] > 1e-3, mp
    assert I.mod1_distance(mp["h_minus_c24_mod1"], h) < 1e-6, mp
