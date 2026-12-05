"""Momenta of transfer-matrix modes and the plane-wave excitation ansatz on infinite MPS.

Tier 0: exact momenta of the AKLT chain (kx = pi of every mode, from the one-site transfer matrix of a two-site cell)
and of decoupled AKLT chains around a cylinder (Ly = 3: every momentum around it once); a dimerized chain, not
invariant under a one-site shift, has its kx refused and its excitations marked folded; the one-column cut of a spec;
refusals; the momentum-resolved ED used as a reference; the Schmidt values a uniform MPS's tensors imply.
Tier 1: the Haldane gap of the spin-1 Heisenberg chain at k = pi; the transverse-field Ising dispersion at five k;
a two-leg ladder against ED of 2 x 8 and 2 x 10 rings at the same (Delta S^z, k), on a one-rung and a two-rung cell;
the sign convention of kx and ky against real-space correlations of a state without reflection symmetry.

Set DMRG_SUITE_RECORDS=<file.jsonl> to append the measured numbers to a file."""
import json
import math
import os

import numpy as np
import pytest

from dmrg_suite import ed, excitations as X, infinite as I, model as M, run
from dmrg_suite.backends import Schedule, Unsupported

PI = math.pi
HALDANE_GAP = 0.41047925     # spin-1 Heisenberg chain, k = pi (White & Huse 1993: 0.41050(2); later 0.41047925)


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


def aklt_tube(Ly=3, ncol=2, Jy=0.0, phi=0.0):
    """Ly spin-1 AKLT chains along x (site Ly x + y), coupled around the cylinder by
    (Jy / 2)(e^{i phi} S+_{x,y} S-_{x,y+1} + h.c.); phi != 0, pi breaks the reflection y -> -y."""
    N = Ly * ncol
    terms = []
    for x in range(ncol):
        for y in range(Ly):
            i = Ly * x + y
            ss = M.ss_terms(i, i + Ly)
            terms += ss + [(a * b / 3.0, (oa[0], ob[0], oa[1], ob[1])) for a, oa in ss for b, ob in ss]
            if Jy:
                k = Ly * x + (y + 1) % Ly
                terms += [(0.5 * Jy * np.exp(1j * phi), (("Sp", i), ("Sm", k))),
                          (0.5 * Jy * np.exp(-1j * phi), (("Sm", i), ("Sp", k)))]
    Ty = [Ly * (i // Ly) + (i % Ly + 1) % Ly for i in range(N)]
    return M.ModelSpec(N=N, terms=terms, sites={"type": "spin", "S": 1.0}, symmetry=["U1:Sz"],
                       lattice={"kind": "tube", "boundary": "infinite_cylinder", "Ly": Ly, "ncol": ncol,
                                "sites_per_column": Ly, "Ty": Ty},
                       params={"Jy": Jy, "phi": phi}, name=f"aklt_tube_Ly{Ly}_nc{ncol}_Jy{Jy}_phi{phi}",
                       bc="infinite")


def dimer_chain(delta=0.5):
    terms = M.ss_terms(0, 1, 1 + delta) + M.ss_terms(1, 2, 1 - delta)
    return M.ModelSpec(N=2, terms=terms, sites={"type": "spin", "S": 0.5}, symmetry=["U1:Sz", "SU2"],
                       lattice={"kind": "chain", "boundary": "infinite", "cell": 2, "sites_per_length": 1},
                       name=f"dimer_chain_d{delta}", bc="infinite")


# ---- tier 0 -----------------------------------------------------------------------------------------------------
@pytest.mark.tier0
def test_one_column_cut_and_refusal():
    two, one = M.ladder_infinite(2, 1.0, 3.0), M.ladder_infinite(1, 1.0, 3.0)
    cut = M.one_column(two)
    assert M.canonical_terms(cut) == M.canonical_terms(one) and cut.N == 2 and cut.lattice["Ty"] == [1, 0]
    assert M.columns_of(two) == 2 and M.columns_of(M.aklt_chain_infinite(2)) == 2
    assert M.columns_of(M.bfg_cylinder(4, 2)) == 2
    with pytest.raises(ValueError):
        M.one_column(dimer_chain())


@pytest.mark.tier0
def test_aklt_kx_exact_from_one_site_transfer_matrix(record):
    """AKLT: every non-trivial mode has eta = -1/3 per site, i.e. kx = pi exactly; a two-site cell sees eta = 1/9
    (kx = 0 or pi undecided) until the one-site shift resolves it."""
    gs = _gs(M.aklt_chain_infinite(2), Schedule(chi=[8] * 20, mixer_sweeps=10, E_tol=1e-13, solver_tol=1e-13))
    sp = I.transfer_spectrum(gs.psi, dsz=(0, 1), n=2, cell_length=2, momenta=True, columns=2)
    record("aklt_momenta", check=sp["momenta"], modes={q: sp[q]["modes"] for q in (0, 1)})
    chk = sp["momenta"]
    assert chk["kx_resolved"] and 1 - chk["column_shift"]["overlap_cell"][0] < 1e-10
    for q in (0, 1):
        assert sp[q]["modes"]                                              # chi 2: one mode per sector
        for m in sp[q]["modes"]:
            assert abs(complex(*m["eta"]) - 1 / 9) < 1e-9, m                  # per cell of two sites
            assert abs(complex(*m["lambda_x"]) - (-1 / 3)) < 1e-9, m          # per site
            assert m["kx"] == pytest.approx(PI, abs=1e-12) and m["cell_match"] < 1e-9
            assert abs(m["xi"] - 2 / math.log(9)) < 1e-7                      # cell_length 2 = sites
        assert [m["abs_eta"] for m in sp[q]["modes"]] == pytest.approx(sp[q]["abs_eta"], rel=1e-10)  # the cell's


@pytest.mark.tier0
def test_dimerized_chain_kx_refused_and_excitations_folded():
    gs = _gs(dimer_chain(0.5), Schedule(chi=[32] * 30, mixer_sweeps=10, E_tol=1e-12, solver_tol=1e-12))
    sp = I.transfer_spectrum(gs.psi, dsz=(1,), n=2, cell_length=2, momenta=True, columns=2)
    chk = sp["momenta"]
    assert not chk["kx_resolved"] and "kx_refused" in chk and chk["column_shift"]["overlap_cell"][0] < 0.99
    for m in sp[1]["modes"]:
        assert m["kx"] is None and len(m["kx_candidates"]) == 2
    ex = X.excitations(dimer_chain(0.5), gs.psi, dsz=1, kx=(0.0, PI), n=1)
    assert not ex["resolved"] and not ex["column_shift"]["ok"]
    a, b = ex["rows"]
    assert a["folded"] and a["kx_equivalent"] == pytest.approx([0.0, PI])
    assert abs(a["energies"][0] - b["energies"][0]) < 1e-8       # kx = 0 and pi are the same phase per cell
    assert a["energies"][0] > 0.1 and a["residuals"][0] < 1e-5


@pytest.mark.tier0
def test_decoupled_aklt_chains_every_ky_once(record):
    """Three decoupled AKLT chains around a cylinder: the leading modes in Delta S^z = 0 and 1 are one chain's
    eta = -1/3 (kx = pi), three-fold, at ky = 0, 2 pi / 3, 4 pi / 3 (the three ways to place it around)."""
    spec = aklt_tube(3, 2)
    gs = _gs(spec, Schedule(chi=[16] * 30, mixer_sweeps=10, E_tol=1e-13, solver_tol=1e-13))
    assert abs(gs.energy - (-2 / 3)) < 1e-9
    sp = I.transfer_spectrum(gs.psi, dsz=(0, 1), n=3, cell_length=2, momenta=True, Ty=spec.lattice["Ty"],
                             columns=2)
    record("aklt_tube_momenta", check=sp["momenta"], modes={q: sp[q]["modes"] for q in (0, 1)})
    chk = sp["momenta"]
    assert chk["Ty"]["ok"] and chk["Ty"]["Ly"] == 3 and chk["kx_resolved"]
    for q in (0, 1):
        modes = sp[q]["modes"]
        assert len(modes) == 3
        for m in modes:
            assert abs(complex(*m["eta"]) - 1 / 9) < 1e-9 and abs(complex(*m["lambda_x"]) - (-1 / 3)) < 1e-9
            assert m["kx"] == pytest.approx(PI, abs=1e-12)
            assert m["closure_y"] < 1e-8 and m["ky_dev"] < 1e-8 and m["closure_x"] < 1e-8
        assert sorted(m["m_y"] for m in modes) == [0, 1, 2]


@pytest.mark.tier0
def test_excitations_refusals():
    spec = M.aklt_chain_infinite(2)
    gs = _gs(spec, Schedule(chi=[8] * 20, mixer_sweeps=10, E_tol=1e-13, solver_tol=1e-13))
    with pytest.raises(Unsupported):
        X.excitations(spec, gs.psi, dsz=1, kx=(PI,), ky=0.0)
    with pytest.raises(ValueError):
        X.excitations(M.aklt_chain(6), gs.psi, dsz=1, kx=(PI,))
    tfi = M.tfi_chain_infinite(2, 1.0, 1.5)
    g2 = _gs(tfi, Schedule(chi=[8] * 10, mixer_sweeps=4), symmetry="none")
    with pytest.raises(Unsupported):
        X.excitations(tfi, g2.psi, dsz=1, kx=(0.0,))


@pytest.mark.tier0
def test_schmidt_fixed_point_and_the_norm_bar():
    """``schmidt_fixed_point`` recovers the Schmidt values a uniform MPS's right-canonical tensors imply (U(1) charges:
    the AKLT chain, given Schmidt values perturbed by 1e-6), so TeNPy's norm test passes again; ``excitations`` uses it
    only when that test exceeds NORM_TOL (the one-column TFI state at chi 15 gave 1.0016e-10 with numpy's OpenBLAS and
    TeNPy refused it; test_tfi_dispersion), so a state that passes is used as it is."""
    spec = M.aklt_chain_infinite(2)
    gs = _gs(spec, Schedule(chi=[8] * 20, mixer_sweeps=10, E_tol=1e-13, solver_tol=1e-13))
    psi = gs.psi
    ARs = [psi.get_B(i, "B") for i in range(2)]
    Ss = [np.asarray(psi.get_SL(i), dtype=float) for i in range(2)]
    rng = np.random.default_rng(5)
    bad = [s * (1 + 1e-6 * rng.standard_normal(len(s))) for s in Ss]
    bad = [s / np.linalg.norm(s) for s in bad]
    u, _ = X.uniform_from_right(psi.sites, ARs, bad, unit_cell_width=2)
    assert np.linalg.norm(u.norm_test(force=True)) > 1e-8      # TeNPy's unforced test reads 0 on a state this far off
    ARs2, Ss2, info = X.schmidt_fixed_point(ARs, bad)
    u2, gauge_err = X.uniform_from_right(psi.sites, ARs2, Ss2, unit_cell_width=2)
    assert u2.valid_umps and np.linalg.norm(u2.norm_test(force=True)) < 1e-12 and gauge_err < 1e-12, info
    for s0, s2 in zip(Ss, Ss2):
        assert np.allclose(np.sort(s0), np.sort(s2), atol=1e-10)
    ex = X.excitations(spec, psi, dsz=1, kx=(PI,), n=1)
    assert ex["norm_test"] <= X.NORM_TOL and ex["schmidt_refixed"] is None


@pytest.mark.tier0
def test_momentum_resolved_ed_matches_full_spectrum():
    ring = M.tile(M.ladder_infinite(1, 1.0, 2.0), 4, "ring")
    perm = [(i + 2) % 8 for i in range(8)]
    lev = ed.momentum_levels(ring, 2, perm, [2 * PI * m / 4 for m in range(4)], n=3)
    full = np.linalg.eigvalsh(ed.hamiltonian(ring, 2)[0].toarray())
    got = sorted(x for v in lev.values() for x in v)
    # each momentum's three lowest are levels of H in that sector
    assert all(min(abs(full - x)) < 1e-10 for x in got)
    assert abs(min(got) - full[0]) < 1e-10


# ---- tier 1 -----------------------------------------------------------------------------------------------------
@pytest.mark.tier1
def test_haldane_gap(record):
    spec = M.xxz_chain_infinite(2, 1.0, 1.0, S=1.0)
    gs = _gs(spec, Schedule(chi=[32] * 20 + [64] * 40, mixer_sweeps=30, E_tol=1e-12, solver_tol=1e-12))
    ex = X.excitations(spec, gs.psi, dsz=1, kx=(PI,), n=1)
    gap = ex["rows"][0]["energies"][0]
    record("haldane", e0=gs.energy, gap=gap, dev=gap - HALDANE_GAP, ex=ex)
    assert ex["resolved"] and ex["columns"] == 2
    assert abs(gap - HALDANE_GAP) < 1e-4, gap
    assert ex["rows"][0]["residuals"][0] < 1e-6


@pytest.mark.tier1
def test_tfi_dispersion(record):
    J, g = 1.0, 1.5
    spec = M.tfi_chain_infinite(2, J, g)
    gs = _gs(spec, Schedule(chi=[32] * 40, mixer_sweeps=20, E_tol=1e-13, solver_tol=1e-13), symmetry="none")
    ks = [0.0, PI / 4, PI / 2, 3 * PI / 4, PI]
    ex = X.excitations(spec, gs.psi, dsz=0, kx=ks, n=1)
    exact = [2 * math.sqrt(J * J + g * g - 2 * J * g * math.cos(k)) for k in ks]
    got = [r["energies"][0] for r in ex["rows"]]
    record("tfi", ks=ks, got=got, exact=exact, dev=[a - b for a, b in zip(got, exact)], ex=ex)
    assert ex["resolved"]
    assert max(abs(a - b) for a, b in zip(got, exact)) < 1e-6, (got, exact)


@pytest.mark.tier1
def test_ladder_against_ed(record):
    """Two-leg ladder J_leg = 1, J_rung = 4 (a gapped triplon band): the lowest Delta S^z = 1 level at kx = 0,
    2 pi / 5 and pi on 2 x 8 and 2 x 10 rings (where allowed), against the ansatz on a one-rung cell and on a two-rung
    cell (kx = 0 and pi share the phase per cell there; resolved by the one-rung shift). Stated precision: the change
    of the ring levels from 2 x 8 to 2 x 10 (about 3e-5 when written; the levels converge exponentially in the ring
    length). The ansatz must lie within it of the 2 x 10 ring, on the side the rings converge to, and the one-rung
    and two-rung cells must agree to 1e-7."""
    Jr = 4.0
    one, two = M.ladder_infinite(1, 1.0, Jr), M.ladder_infinite(2, 1.0, Jr)
    ks = [0.0, 2 * PI / 5, PI]
    ref = {}
    for Lx in (8, 10):
        ring = M.tile(one, Lx, "ring")
        perm = [(i + 2) % (2 * Lx) for i in range(2 * Lx)]
        e0 = float(ed.ground_state(ring, 0, k=1)[0])
        allowed = [k for k in ks if abs(math.sin(k * Lx / 2)) < 1e-9]
        lev = ed.momentum_levels(ring, 2, perm, allowed, n=1)
        ref[Lx] = {k: lev[k][0] - e0 for k in allowed}
    sched = Schedule(chi=[32] * 40, mixer_sweeps=20, E_tol=1e-13, solver_tol=1e-13)
    g1, g2 = _gs(one, sched), _gs(two, sched)
    e1 = X.excitations(one, g1.psi, dsz=1, kx=ks, n=1)
    e2 = X.excitations(two, g2.psi, dsz=1, kx=ks, n=1)
    a1 = {k: r["energies"][0] for k, r in zip(ks, e1["rows"])}
    a2 = {k: r["energies"][0] for k, r in zip(ks, e2["rows"])}
    record("ladder_ed", Jr=Jr, ref={str(L): {str(k): v for k, v in r.items()} for L, r in ref.items()},
           one={str(k): v for k, v in a1.items()}, two={str(k): v for k, v in a2.items()}, e1=e1, e2=e2)
    assert e2["resolved"] and not e2["rows"][0]["folded"]
    # the transfer-matrix modes: the leading Delta S^z = 1 channel is the rung triplet, odd under leg exchange (ky =
    # pi) and staggered along the legs (kx = pi)
    sp = I.transfer_spectrum(g2.psi.copy(), dsz=(0, 1), n=2, cell_length=2, momenta=True, Ty=two.lattice["Ty"],
                             columns=2)
    lead = sp[1]["modes"][0]
    record("ladder_momenta", check=sp["momenta"], modes={q: sp[q]["modes"] for q in (0, 1)})
    assert sp["momenta"]["Ty"]["ok"] and sp["momenta"]["kx_resolved"]
    assert lead["ky"] == pytest.approx(PI) and lead["kx"] == pytest.approx(PI)
    bar = max(abs(ref[8][k] - ref[10][k]) for k in (0.0, PI))
    record("ladder_ed_bar", bar=bar, dev={str(k): a1[k] - v for k, v in ref[10].items()})
    assert bar < 1e-4, ref
    for k in (0.0, PI):                                        # the ring levels approach the ansatz
        assert (ref[10][k] - ref[8][k]) * (a1[k] - ref[10][k]) > 0, (k, ref, a1)
    for k, v in ref[10].items():
        assert abs(a1[k] - v) < bar, (k, a1[k], v, bar)
        assert abs(a1[k] - a2[k]) < 1e-7, (k, a1[k], a2[k])
    assert abs(a1[0.0] - a1[PI]) > 1.0                       # the band is resolved, not folded


@pytest.mark.tier1
def test_momentum_convention_against_correlations(record):
    """AKLT chains coupled around a cylinder through a flux (no reflection symmetry, so ky and -ky differ):
    <S-(0,0) S+(x,y)>, Fourier transformed over y with exp(-i q y), decays at large x as the leading Delta S^z = +1
    mode with ky = q (MOMENTUM_CONVENTION): the dominant q is that mode's ky, its ratio between successive columns
    is that mode's eta per column (modulus and phase exp(i kx))."""
    Ly = 3
    spec = aklt_tube(Ly, 2, Jy=0.1, phi=0.7)
    gs = _gs(spec, Schedule(chi=[32] * 40, mixer_sweeps=20, E_tol=1e-13, solver_tol=1e-13))
    # chi 32 leaves the state invariant under Ty only to 1.8e-4 per cell: labels are checked mode by mode
    sp = I.transfer_spectrum(gs.psi.copy(), dsz=(1,), n=6, cell_length=2, momenta=True, Ty=spec.lattice["Ty"],
                             columns=2, tol=1e-3)
    modes = [m for m in sp[1]["modes"] if m.get("ky") is not None]
    assert sp["momenta"]["Ty"]["ok"] and sp["momenta"]["kx_resolved"] and modes
    psi = gs.psi.copy()
    xs = list(range(4, 12))
    C = psi.correlation_function("Sm", "Sp", sites1=[0], sites2=[Ly * x + y for x in xs for y in range(Ly)])[0]
    C = np.asarray(C).reshape(len(xs), Ly)
    qs = [2 * PI * m / Ly for m in range(Ly)]
    F = np.array([[np.sum(C[a] * np.exp(-1j * q * np.arange(Ly))) for q in qs] for a in range(len(xs))])
    lead = {}
    for m in modes:                                            # the leading mode of each ky
        if m["m_y"] not in lead:
            lead[m["m_y"]] = m
    q_star = int(np.argmax(np.abs(F[-1])))
    best = max(lead.values(), key=lambda m: m["abs_eta"])
    ratio = F[-1, q_star] / F[-2, q_star]                      # one column
    record("convention", F_abs=np.abs(F).tolist(), q_star=q_star, ratio=[ratio.real, ratio.imag],
           lead={str(k): v for k, v in lead.items()}, check=sp["momenta"])
    assert q_star == best["m_y"], (q_star, best)
    per_column = math.sqrt(best["abs_eta"])                    # the cell has two columns
    assert abs(abs(ratio) - per_column) < 2e-3 * per_column, (ratio, best)
    assert best["kx"] is not None
    dk = (np.angle(ratio) - best["kx"] + PI) % (2 * PI) - PI
    assert abs(dk) < 2e-3, (np.angle(ratio), best["kx"])        # kx = pi + 0.0065: the sign is resolved
