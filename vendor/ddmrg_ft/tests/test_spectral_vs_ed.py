r"""End-to-end: purification + DDMRG vs the exact Lehmann representation."""
import numpy as np
import pytest

from ddmrg_ft import (EDReference, HeisenbergChain, StaggeredFieldChain, ThermalDDMRG,
                      TransverseFieldIsing, XXChain,
                      finite_temperature_spectral_function, momentum_operator_dense)


@pytest.mark.parametrize("beta", [0.5, 2.0])
def test_heisenberg_L6_matches_ed(beta):
    L, eta = 6, 0.3
    m = HeisenbergChain(L)
    omegas = np.linspace(-2.0, 3.0, 11)
    k = np.pi * 3 / (L + 1)
    res = finite_temperature_spectral_function(
        m, beta=beta, omegas=omegas, eta=eta, momentum=k,
        chi_thermal=200, chi_cv=80, dbeta=0.01, cutoff=1e-13, n_sweeps=6)
    ed = EDReference(m)
    A = momentum_operator_dense(m, "Sz", k)
    I_ed = ed.spectral(A, beta, omegas, eta)
    assert np.max(np.abs(res.I - I_ed)) < 1e-3
    assert np.all(res.I >= -1e-10)
    # zeroth moment measured on the MPS must match ED
    assert abs(res.meta["m0_exact"] - ed.sum_rules(A, beta)["m0"]) < 1e-5


def test_xx_chain_free_fermion_point():
    r"""The XX chain maps to free fermions -- the sharpest available check."""
    L, beta, eta = 8, 1.0, 0.25
    m = XXChain(L)
    omegas = np.linspace(0.0, 3.0, 9)
    k = np.pi * 4 / (L + 1)
    res = finite_temperature_spectral_function(
        m, beta=beta, omegas=omegas, eta=eta, momentum=k,
        chi_thermal=256, chi_cv=100, dbeta=0.01, cutoff=1e-13, n_sweeps=6)
    ed = EDReference(m)
    I_ed = ed.spectral(momentum_operator_dense(m, "Sz", k), beta, omegas, eta)
    assert np.max(np.abs(res.I - I_ed)) < 5e-4


def test_transverse_operator_carries_charge():
    r"""``S^+_k`` moves the state to a different :math:`U(1)` sector; the workflow
    must follow it."""
    L, beta, eta = 6, 1.0, 0.3
    m = HeisenbergChain(L)
    omegas = np.linspace(-1.0, 3.0, 9)
    k = np.pi * 2 / (L + 1)
    res = finite_temperature_spectral_function(
        m, beta=beta, omegas=omegas, eta=eta, opname="Sp", momentum=k,
        chi_thermal=200, chi_cv=80, dbeta=0.01, cutoff=1e-13, n_sweeps=6)
    ed = EDReference(m)
    I_ed = ed.spectral(momentum_operator_dense(m, "Sp", k), beta, omegas, eta)
    assert np.max(np.abs(res.I - I_ed)) < 1e-3


def test_staggered_field_model_without_symmetry():
    r"""A staggered transverse field on top of a uniform ``hz`` leaves no on-site
    abelian symmetry, so this runs with dense (charge-trivial) tensors."""
    L, beta, eta = 6, 1.0, 0.4
    m = StaggeredFieldChain(L, hz=1.0, hx=0.3)
    assert m.sites[0].conserve is None
    omegas = np.linspace(0.0, 3.0, 7)
    k = np.pi * 3 / (L + 1)
    res = finite_temperature_spectral_function(
        m, beta=beta, omegas=omegas, eta=eta, momentum=k,
        chi_thermal=200, chi_cv=80, dbeta=0.01, cutoff=1e-13, n_sweeps=6)
    ed = EDReference(m)
    I_ed = ed.spectral(momentum_operator_dense(m, "Sz", k), beta, omegas, eta)
    assert np.max(np.abs(res.I - I_ed)) < 2e-3


def test_sum_rule_and_infinite_temperature_limit():
    r"""At :math:`T=\infty` the sum rule is :math:`\langle A^2\rangle = \frac14\sum_j c_j^2`."""
    L, eta = 6, 0.4
    m = HeisenbergChain(L)
    k = np.pi * 3 / (L + 1)
    run = ThermalDDMRG(m)
    run.thermalize([1e-8], dbeta=0.05, chi_max=64)
    src = run.source(1e-8, momentum=k)
    coeffs = np.sqrt(2.0 / (L + 1)) * np.sin(k * (np.arange(L) + 1))
    assert abs(src.overlap(src).real - 0.25 * np.sum(coeffs ** 2)) < 1e-10


def test_parallel_matches_serial():
    L, beta, eta = 6, 1.0, 0.3
    m = HeisenbergChain(L)
    omegas = np.linspace(0.0, 2.5, 6)
    k = np.pi * 3 / (L + 1)
    run = ThermalDDMRG(m)
    run.thermalize([beta], dbeta=0.02, chi_max=128)
    a = run.spectrum(beta, omegas, eta, momentum=k, chi_max=64, n_jobs=1, n_sweeps=5)
    b = run.spectrum(beta, omegas, eta, momentum=k, chi_max=64, n_jobs=3, n_sweeps=5)
    assert np.max(np.abs(a.I - b.I)) < 1e-8


def test_transverse_field_ising_z2_charge():
    r"""Ising :math:`\mathbb{Z}_2`: the probe :math:`S^z_k` carries charge 1, so
    the correction vector lives in the odd sector."""
    L, beta, eta = 6, 1.0, 0.4
    m = TransverseFieldIsing(L, J=1.0, g=0.8)
    assert m.sites[0].leg.chinfo.mod.tolist() == [2]
    omegas = np.linspace(0.0, 4.0, 7)
    k = np.pi * 3 / (L + 1)
    res = finite_temperature_spectral_function(
        m, beta=beta, omegas=omegas, eta=eta, momentum=k,
        chi_thermal=200, chi_cv=100, dbeta=0.01, cutoff=1e-13, n_sweeps=6)
    ed = EDReference(m)
    I_ed = ed.spectral(momentum_operator_dense(m, "Sz", k), beta, omegas, eta)
    assert np.max(np.abs(res.I - I_ed)) < 2e-3


def test_spinless_fermions_vs_ed():
    from ddmrg_ft.models.spin_chain import SpinlessFermionChain
    L, beta, eta = 6, 1.0, 0.4
    m = SpinlessFermionChain(L, t=1.0, V=0.5)
    omegas = np.linspace(-2.0, 3.0, 9)
    k = np.pi * 3 / (L + 1)
    res = finite_temperature_spectral_function(
        m, beta=beta, omegas=omegas, eta=eta, opname="N", momentum=k,
        chi_thermal=200, chi_cv=100, dbeta=0.01, cutoff=1e-13, n_sweeps=6)
    ed = EDReference(m)
    I_ed = ed.spectral(momentum_operator_dense(m, "N", k), beta, omegas, eta)
    assert np.max(np.abs(res.I - I_ed)) < 2e-3
