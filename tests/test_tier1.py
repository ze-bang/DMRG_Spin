"""Tier 1, exact results: open Heisenberg chains against ED to 1e-10, the AKLT chain (energy and string order) and
the Majumdar-Ghosh chain (energy). The open chain at L = 24 runs against a larger ED in tier 2 (dmrg_suite.tier2)."""
import numpy as np
import pytest

from dmrg_suite import ed, lattice as L, model as M, run
from dmrg_suite.backends import available_backends, chi_ramp

pytestmark = [pytest.mark.tier1, pytest.mark.skipif(not available_backends(), reason="needs tenpy or block2")]


@pytest.mark.parametrize("Lc", [16, 20])
def test_open_heisenberg_chain(Lc):
    spec = M.j_xxz(L.chain(Lc), (1.0,), 1.0)
    E0 = ed.ground_state(spec)[0]
    for be, sym in run.claims(spec):
        gs, _, _ = run.ground_state(spec, be, chi_ramp(512, chi0=32, final_sweeps=3, solver_tol=1e-13),
                                     symmetry=sym)   # automatic threads; a 1e-10 bar needs a solver tol below it
        assert abs(gs.energy - E0) < 1e-10, (be, sym, gs.energy - E0)


@pytest.mark.skipif("tenpy" not in available_backends(), reason="needs tenpy (spin 1)")
def test_aklt():
    Lc = 20
    spec = M.aklt_chain(Lc)
    assert run.claims(spec) == [("tenpy", "U1:Sz"), ("tenpy", "none")]
    assert abs(ed.ground_state(M.aklt_chain(8))[0] - (-2 / 3) * 7) < 1e-10      # the exact value, by ED
    gs, obs, _ = run.ground_state(spec, "tenpy", chi_ramp(32, chi0=4, final_sweeps=4), measure=["string"])
    assert abs(gs.energy - (-2 / 3) * (Lc - 1)) < 1e-10
    i, j = 5, 14                                                              # bulk, |i - j| >= 2
    assert abs(obs["string"][i, j] - (-4 / 9)) < 1e-6


def test_open_j1j2_chain_at_the_majumdar_ghosh_point():
    """The lattice-built open J1-J2 chain at J2 = 1/2 (J2 was dropped on open chains before the chain-shell fix,
    2026-12-03). It is the triangle-form MG chain plus (1/2)(S_0.S_1 + S_{L-2}.S_{L-1}); the dimer
    state on (0,1)(2,3)... is a singlet on both end bonds, so for even L its unique ground state has E0 = -3/8 (L - 2)
    - 3/4 = -3 L / 8 exactly."""
    Lc = 24
    spec = M.j_xxz(L.chain(Lc), (1.0, 0.5), 1.0)
    ends = M.ss_terms(0, 1, 0.5) + M.ss_terms(Lc - 2, Lc - 1, 0.5)
    t, _ = M.canonical_terms(spec)
    ref, _ = M.canonical_terms(M.ModelSpec(N=Lc, terms=M.majumdar_ghosh_chain(Lc).terms + ends))
    assert [k for _, k in t] == [k for _, k in ref]
    assert np.allclose([c for c, _ in t], [c for c, _ in ref], rtol=0, atol=1e-14)
    assert abs(ed.ground_state(M.j_xxz(L.chain(12), (1.0, 0.5), 1.0))[0] - (-3 * 12 / 8)) < 1e-10
    exact = -3 * Lc / 8
    for be, sym in run.claims(spec):
        gs, _, _ = run.ground_state(spec, be, chi_ramp(64, chi0=8, final_sweeps=4, solver_tol=1e-13), symmetry=sym)
        assert abs(gs.energy - exact) < 1e-10, (be, sym, gs.energy - exact)


def test_majumdar_ghosh():
    Lc = 24
    spec = M.majumdar_ghosh_chain(Lc)
    exact = -3 / 8 * (Lc - 2)
    assert abs(ed.ground_state(M.majumdar_ghosh_chain(12))[0] - (-3 / 8 * 10)) < 1e-10
    for be, sym in run.claims(spec):
        gs, _, _ = run.ground_state(spec, be, chi_ramp(64, chi0=8, final_sweeps=4, solver_tol=1e-13), symmetry=sym)
        assert abs(gs.energy - exact) < 1e-10, (be, sym, gs.energy - exact)
