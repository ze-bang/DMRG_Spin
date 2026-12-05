"""MPS canonical forms, MPO construction, arithmetic and environments."""
import numpy as np
import pytest

from ddmrg_ft import HeisenbergChain, MPS, SpinHalfSite, identity_mpo
from ddmrg_ft.algorithms.dmrg import dmrg_ground_state
from ddmrg_ft.mps.mpo import MPOGraph, mpo_add, mpo_multiply


def _kron(mats):
    out = np.array([[1.0]])
    for m in mats:
        out = np.kron(out, m)
    return out


@pytest.fixture(scope="module")
def chain():
    L = 6
    m = HeisenbergChain(L)
    return m, m.dense_H()


def test_mpo_matches_dense_hamiltonian(chain):
    m, Hd = chain
    assert np.allclose(m.H.to_dense(), Hd, atol=1e-12)
    assert m.H.max_bond == 5, "nearest-neighbour XXZ should give the optimal D = 5"


def test_product_state_and_expectation(chain):
    m, _ = chain
    L = m.L
    vecs = [np.array([0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0]) for i in range(L)]
    psi = MPS.from_product_state(m.sites, vecs)
    assert psi.max_chi == 1
    assert abs(psi.overlap(psi) - 1.0) < 1e-12
    assert abs(psi.expectation_value("Sz", 0) - 0.5) < 1e-12
    assert abs(psi.expectation_value("Sz", 1) + 0.5) < 1e-12


def test_mpo_apply_and_arithmetic(chain):
    m, Hd = chain
    L = m.L
    vecs = [np.array([0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0]) for i in range(L)]
    psi = MPS.from_product_state(m.sites, vecs)
    d = psi.to_dense()
    assert abs(m.H.expectation_value(psi) - d @ Hd @ d) < 1e-12
    phi = m.H.apply(psi, chi_max=64, cutoff=1e-14)
    assert np.allclose(phi.to_dense(), Hd @ d, atol=1e-11)
    H2 = mpo_multiply(m.H, m.H)
    assert abs(H2.expectation_value(psi) - d @ Hd @ Hd @ d) < 1e-11
    Idm = identity_mpo(m.sites)
    S = mpo_add(H2, mpo_add(m.H * (-4.0), Idm * 5.0))
    ref = Hd @ Hd - 4 * Hd + 5 * np.eye(len(d))
    assert abs(S.expectation_value(psi) - d @ ref @ d) < 1e-11


def test_mpo_compression_is_exact(chain):
    m, Hd = chain
    H2 = mpo_multiply(m.H, m.H)
    raw = H2.max_bond
    dense = H2.to_dense().copy()
    H2.compress(1e-13)
    assert H2.max_bond < raw
    assert np.linalg.norm(H2.to_dense() - dense) / np.linalg.norm(dense) < 1e-12


def test_dmrg_reproduces_exact_ground_state(chain):
    m, Hd = chain
    L = m.L
    exact = float(np.linalg.eigvalsh(Hd)[0])
    vecs = [np.array([0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0]) for i in range(L)]
    psi = MPS.from_product_state(m.sites, vecs)
    E, _ = dmrg_ground_state(psi, m.H, chi_max=64, n_sweeps=12)
    assert abs(E - exact) < 1e-10


def test_mps_addition():
    L = 4
    m = HeisenbergChain(L)
    up = [np.array([0.0, 1.0])] * L
    mix = [np.array([0.0, 1.0]) if i % 2 else np.array([0.0, 1.0]) for i in range(L)]
    a = MPS.from_product_state(m.sites, up)
    b = MPS.from_product_state(m.sites, mix)
    c = a.add(b, 1.0, 2.0)
    assert np.allclose(c.to_dense(), a.to_dense() + 2 * b.to_dense(), atol=1e-11)


def test_long_range_mpo_terms():
    """Terms spanning more than one bond must get an identity string inserted."""
    L = 5
    site = SpinHalfSite("Sz")
    sites = [site] * L
    terms = [(0.7, [(0, "Sz"), (3, "Sz")]), (1.3, [(1, "Sz"), (4, "Sz")])]
    H = MPOGraph.from_terms(sites, terms)
    Sz = site.get_dense("Sz")
    I2 = np.eye(2)
    ref = np.zeros((2 ** L, 2 ** L))
    for c, ops in terms:
        mats = [I2] * L
        for j, nm in ops:
            mats[j] = Sz
        ref = ref + c * _kron(mats)
    assert np.allclose(H.to_dense(), ref, atol=1e-12)


def test_merged_mpo_states_are_not_double_counted():
    r"""Two terms that share a *future* merge onto one MPO state.

    Their common outgoing edge must then be registered once, not once per term.
    ``Sz_0 Sz_2`` and ``Sz_1 Sz_2`` both reach the state "apply Sz here" on bond
    2, and before the fix the shared ``Sz`` at site 2 was added twice, doubling
    both terms.  Nearest-neighbour chains never trigger this (their states live
    on different bonds), which is why only 2D models exposed it.
    """
    from ddmrg_ft.models.spin_chain import SpinChain
    L = 4
    site = SpinHalfSite("Sz")
    terms = [(1.0, [(0, "Sz"), (2, "Sz")]), (1.0, [(1, "Sz"), (2, "Sz")])]
    m = SpinChain(L, [site] * L, terms)
    assert np.allclose(m.H.to_dense(), m.dense_H(), atol=1e-12)


def test_2d_lattice_mpo_matches_dense():
    from ddmrg_ft.models.lattice_models import TriangularJ1J2
    for Lx, Ly, J2 in [(3, 3, 0.0), (3, 3, 0.3), (3, 4, 0.25)]:
        m = TriangularJ1J2(Lx, Ly, J1=1.0, J2=J2, require_full_shells=False)
        Hd = m.dense_H()
        assert np.allclose(m.H.to_dense(), Hd, atol=1e-11), f"{Lx}x{Ly} J2={J2}"
        assert not m.is_nearest_neighbour
