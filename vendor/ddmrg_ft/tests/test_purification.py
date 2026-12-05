r"""Purification: charge conventions, the transpose identity, and thermodynamics."""
import numpy as np
import pytest

from ddmrg_ft import HeisenbergChain, PurificationSite, SpinHalfSite, XXZChain
from ddmrg_ft.algorithms.spectral import ThermalDDMRG
from ddmrg_ft.benchmark.ed_reference import EDReference


@pytest.mark.parametrize("conserve", ["Sz", "parity", None])
def test_transpose_identity(conserve):
    r"""``(X_P) |Psi_inf> == (X_Q) |Psi_inf>`` -- the identity that fixes ``H_Q = H^T``."""
    site = SpinHalfSite(conserve)
    ps = PurificationSite(site, "diff")
    v = ps.maximally_entangled_vector()
    for name in site.opnames:
        a = ps.op_P(name).to_ndarray() @ v
        b = ps.op_Q(name).to_ndarray() @ v
        assert np.allclose(a, b, atol=1e-13), name


def test_infinite_temperature_state_is_charge_zero():
    ps = PurificationSite(SpinHalfSite("Sz"), "diff")
    v = ps.maximally_entangled_vector()
    q = ps.leg.to_qflat().ravel()
    assert set(q[np.abs(v) > 1e-12]) == {0}


def test_liouvillian_annihilates_infinite_temperature_state():
    r""":math:`\mathcal L|\Psi_\infty\rangle = 0` because ``|Psi_inf>`` is the identity
    operator in Liouville space and ``[H, 1] = 0``."""
    m = HeisenbergChain(4)
    pm = m.purify("diff")
    inf = pm.infinite_temperature_state()
    assert abs(pm.L_mpo.expectation_value(inf)) < 1e-12
    L2 = pm.L_mpo.to_dense()
    assert np.linalg.norm(L2 @ inf.to_dense()) < 1e-12


def test_liouvillian_equals_HP_minus_HQ():
    m = HeisenbergChain(4)
    pm = m.purify("diff")
    assert np.allclose(pm.L_mpo.to_dense(), pm.H_P.to_dense() - pm.H_Q.to_dense(), atol=1e-12)


def test_thermal_state_matches_ed():
    L, beta = 6, 1.5
    m = HeisenbergChain(L)
    ed = EDReference(m)
    run = ThermalDDMRG(m)
    run.thermalize([beta], dbeta=0.01, chi_max=200, cutoff=1e-14)
    st = run.thermal_state(beta)
    E_ed = float(np.sum(ed.weights(beta) * ed.E))
    assert abs(st.energy - E_ed) < 1e-5
    assert abs(st.logZ - ed.logZ(beta)) < 1e-5


def test_canonical_ensemble_mode_both():
    r"""``mode='both'`` gives :math:`U(1)\times U(1)` and a *canonical* ensemble
    at fixed magnetisation."""
    L, beta = 6, 1.0
    m = XXZChain(L, Jz=1.0)
    run = ThermalDDMRG(m, mode="both", sector=[0, 0])
    run.thermalize([beta], dbeta=0.01, chi_max=200, cutoff=1e-14)
    st = run.thermal_state(beta)
    # magnetisation is pinned to zero, sector by sector
    for i in range(L):
        assert abs(st.psi.expectation_value("P:Sz", i).real) < 1e-8
    # energy must match the ED restricted to the Sz = 0 sector
    ed = EDReference(m)
    Sz_tot = np.zeros(ed.dim)
    d = 2
    for j in range(L):
        mats = [np.eye(d)] * L
        mats[j] = m.sites[j].get_dense("Sz")
        M = np.array([[1.0]])
        for x in mats:
            M = np.kron(M, x)
        Sz_tot += np.diagonal(M).real
    sel = np.abs(Sz_tot) < 1e-9
    Hs = ed.H[np.ix_(sel, sel)]
    Es = np.linalg.eigvalsh(Hs)
    w = np.exp(-beta * (Es - Es.min()))
    E_can = float(np.sum(w * Es) / np.sum(w))
    assert abs(st.energy - E_can) < 1e-4


def test_purification_charge_sector_of_source():
    r"""``S^+_k |Psi_T>`` must live in the charge sector shifted by ``+2``."""
    m = HeisenbergChain(4)
    run = ThermalDDMRG(m)
    run.thermalize([0.5], dbeta=0.05, chi_max=64)
    st = run.thermal_state(0.5)
    assert np.array_equal(st.psi.total_charge, [0])
    src = run.source(0.5, opname="Sp", momentum=np.pi / 3)
    assert np.array_equal(src.total_charge, [2])


@pytest.mark.parametrize("beta", [0.0, 1.0, 3.0])
def test_purification_is_an_su2_singlet(beta):
    r"""Certifies the non-abelian symmetry the package does *not* exploit.

    With the ancilla in the conjugate representation
    (:math:`J^a_Q=-(S^a)^T`) every maximally entangled pair is an SU(2)
    singlet, and :math:`[\vec S_P+\vec J_Q, H_P]=0`, so the purified thermal
    state stays a singlet at every temperature.
    """
    L = 6
    run = ThermalDDMRG(HeisenbergChain(L))
    run.thermalize([beta], dbeta=0.05, chi_max=128, cutoff=1e-13)
    psi = run.thermal_state(beta).psi
    assert abs(run.pm.total_spin_squared(psi)) < 1e-9
