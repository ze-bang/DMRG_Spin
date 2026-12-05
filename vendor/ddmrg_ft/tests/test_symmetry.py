r"""Symmetry bookkeeping: charge conservation, Z_N, fermion parity, and the
block-structure savings that motivate the whole design."""
import itertools

import numpy as np
import pytest

from ddmrg_ft import (ChargeInfo, HeisenbergChain, PurificationSite,
                      SpinHalfSite, SpinSite, StaggeredFieldChain,
                      ThermalDDMRG, TransverseFieldIsing)
from ddmrg_ft.linalg.charges import LegCharge
from ddmrg_ft.models.spin_chain import SpinlessFermionChain
from ddmrg_ft.mps.mpo import MPOGraph


def test_charge_rule_holds_for_every_stored_block():
    m = HeisenbergChain(6)
    pm = m.purify("diff")
    for obj in [pm.H_P, pm.H_Q, pm.L_mpo]:
        for i in range(obj.L):
            W = obj.get_W(i)
            for qi in W._qdata:
                q = np.zeros(W.chinfo.qnumber, dtype=int)
                for leg, x in zip(W.legs, qi):
                    q += leg.qconj * leg.charges[x]
                assert np.array_equal(W.chinfo.make_valid(q), W.qtotal)


def test_operator_charges():
    site = SpinHalfSite("Sz")
    assert np.array_equal(site.get_op("Sz").qtotal, [0])
    assert np.array_equal(site.get_op("Sp").qtotal, [2])
    assert np.array_equal(site.get_op("Sm").qtotal, [-2])


def test_zN_charge_wraps():
    ci = ChargeInfo([3], ["Z3"])
    assert np.array_equal(ci.make_valid([4]), [1])
    assert np.array_equal(ci.make_valid([-1]), [2])
    leg = LegCharge.from_qflat(ci, [[0], [1], [2]])
    assert leg.block_number == 3


def test_z2_parity_site_allows_transverse_operators():
    site = SpinHalfSite("parity")
    assert "Sx" in site.opnames and "Sy" in site.opnames
    assert np.array_equal(site.get_op("Sx").qtotal, [1])
    with pytest.raises(ValueError):
        SpinHalfSite("Sz").add_op("Sx", 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]]))


def test_spin_one_site():
    s = SpinSite(1.0, "Sz")
    assert s.dim == 3
    Sz, Sp, Sm = (s.get_dense(n) for n in ("Sz", "Sp", "Sm"))
    # [S+, S-] = 2 Sz
    assert np.allclose(Sp @ Sm - Sm @ Sp, 2 * Sz, atol=1e-12)
    # S^2 = S(S+1)
    S2 = Sz @ Sz + 0.5 * (Sp @ Sm + Sm @ Sp)
    assert np.allclose(S2, 2.0 * np.eye(3), atol=1e-12)


def test_purification_mode_both_doubles_the_charges():
    site = SpinHalfSite("Sz")
    a = PurificationSite(site, "diff")
    b = PurificationSite(site, "both")
    assert a.leg.chinfo.qnumber == 1
    assert b.leg.chinfo.qnumber == 2
    # 'both' resolves the 4 fused states into 4 distinct sectors, 'diff' into 3
    assert b.leg.block_number == 4
    assert a.leg.block_number == 3


def test_fermion_jordan_wigner_matches_free_spectrum():
    L = 6
    model = SpinlessFermionChain(L, t=1.0, V=0.0)
    Hd = model.dense_H()
    assert np.allclose(model.H.to_dense(), Hd, atol=1e-12)
    eps = -2 * np.cos(np.pi * np.arange(1, L + 1) / (L + 1))
    exact = sorted(float(np.sum(eps[list(c)]))
                   for k in range(L + 1) for c in itertools.combinations(range(L), k))
    assert np.allclose(np.sort(np.linalg.eigvalsh(Hd)), exact, atol=1e-10)


def test_fermion_purification_and_thermodynamics():
    from ddmrg_ft.benchmark.ed_reference import EDReference
    L, beta = 6, 1.0
    model = SpinlessFermionChain(L, t=1.0, V=0.5)
    run = ThermalDDMRG(model)
    run.thermalize([beta], dbeta=0.01, chi_max=200, cutoff=1e-14)
    st = run.thermal_state(beta)
    ed = EDReference(model)
    assert abs(st.energy - float(np.sum(ed.weights(beta) * ed.E))) < 1e-5
    assert abs(st.logZ - ed.logZ(beta)) < 1e-5


def test_symmetry_reduces_stored_size():
    """The whole point: enforcing the charge rule stores far fewer entries."""
    m = HeisenbergChain(8)
    run = ThermalDDMRG(m)
    run.thermalize([1.0], dbeta=0.05, chi_max=64)
    psi = run.thermal_state(1.0).psi
    for i in range(1, psi.L - 1):
        t = psi.get_T(i)
        assert t.sparsity < 0.6, "charge blocking should leave most entries absent"


def test_mpo_rejects_charge_inhomogeneous_terms():
    site = SpinHalfSite("Sz")
    g = MPOGraph([site] * 3)
    g.add_term(1.0, [(0, "Sz")])
    with pytest.raises(ValueError, match="different charges"):
        g.add_term(1.0, [(1, "Sp")])


def test_staggered_field_has_no_onsite_symmetry():
    r"""A uniform ``hz`` plus a staggered transverse ``hx`` leaves no on-site
    abelian symmetry: pi-rotation about z flips the ``hx`` term, pi-rotation
    about x flips ``hz``, and the surviving operation mixes in a translation."""
    m = StaggeredFieldChain(6, hz=1.0, hx=0.3)
    assert m.sites[0].conserve is None
    Hd = m.dense_H()
    assert np.allclose(m.H.to_dense(), Hd, atol=1e-12)
    # total Sz is not conserved
    Sz = np.zeros((2 ** 6, 2 ** 6))
    for j in range(6):
        mats = [np.eye(2)] * 6
        mats[j] = m.sites[j].get_dense("Sz")
        M = np.array([[1.0]])
        for x in mats:
            M = np.kron(M, x)
        Sz = Sz + M
    assert np.linalg.norm(Hd @ Sz - Sz @ Hd) > 1e-6


def test_ising_z2_is_diagonal_in_the_x_basis():
    r"""The Ising :math:`\mathbb{Z}_2` is :math:`\prod_i\sigma^x_i`, which is a
    usable charge only in the :math:`\sigma^x` basis."""
    m = TransverseFieldIsing(6, J=1.0, g=0.7)
    site = m.sites[0]
    assert site.leg.chinfo.mod.tolist() == [2]
    assert np.array_equal(site.get_op("Sx").qtotal, [0])
    assert np.array_equal(site.get_op("Sz").qtotal, [1])
    assert np.allclose(m.H.to_dense(), m.dense_H(), atol=1e-12)
    assert m.H.max_bond == 3
