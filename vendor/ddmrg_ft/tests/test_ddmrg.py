r"""The correction-vector solvers must reproduce the exact answer when nothing
is truncated, and the DDMRG functional must equal its dense value."""
import numpy as np
import pytest

from ddmrg_ft import HeisenbergChain, XXChain
from ddmrg_ft.algorithms.ddmrg import DDMRGSolver, streaming_mpo_expectation
from ddmrg_ft.algorithms.spectral import ThermalDDMRG


@pytest.fixture(scope="module")
def setup():
    L, beta = 4, 1.0
    m = HeisenbergChain(L)
    run = ThermalDDMRG(m)
    run.thermalize([beta], dbeta=0.005, chi_max=256, cutoff=1e-15)
    k = np.pi * 2 / (L + 1)
    src = run.source(beta, momentum=k, chi_max=256, cutoff=1e-15)
    Ld = run.pm.L_mpo.to_dense().real
    return m, run, src, Ld, beta, k


def exact_Y(Ld, a, w, eta):
    N = len(a)
    M = (w * np.eye(N) - Ld) @ (w * np.eye(N) - Ld) + eta ** 2 * np.eye(N)
    return np.linalg.solve(M, -eta * a), M


@pytest.mark.parametrize("solver", ["ddmrg", "krylov"])
@pytest.mark.parametrize("mixer", [0.0, 1e-2])
@pytest.mark.parametrize("w", [0.0, 0.7, 2.0])
def test_untruncated_solver_is_exact(setup, solver, mixer, w):
    m, run, src, Ld, beta, k = setup
    eta = 0.4
    a = src.to_dense()
    Yex, M = exact_Y(Ld, a, w, eta)
    I_exact = -(a @ Yex) / np.pi

    res = DDMRGSolver(run.pm.L_mpo, src, w, eta, chi_max=400, cutoff=1e-14,
                      solver=solver, mixer_alpha=mixer).run(n_sweeps=8, tol=1e-13)
    assert abs(res["I"] - I_exact) < 1e-7
    assert abs(res["I_direct"] - I_exact) < 1e-6
    assert res["I"] >= -1e-12, "a spectral function must be non-negative"


def test_functional_matches_dense_value(setup):
    m, run, src, Ld, beta, k = setup
    w, eta = 0.7, 0.4
    a = src.to_dense()
    Yex, M = exact_Y(Ld, a, w, eta)
    solver = DDMRGSolver(run.pm.L_mpo, src, w, eta, chi_max=400, cutoff=1e-14)
    res = solver.run(n_sweeps=8, tol=1e-13)
    yd = res["Y"].to_dense()
    W_dense = yd @ M @ yd + 2 * eta * (a @ yd)
    assert abs(res["W"] - W_dense) < 1e-9
    assert abs(res["W"] - (-np.pi * eta * (-a @ Yex / np.pi))) < 1e-8


def test_real_part_of_green_function(setup):
    m, run, src, Ld, beta, k = setup
    w, eta = 1.2, 0.4
    a = src.to_dense()
    N = len(a)
    c = np.linalg.solve((w + 1j * eta) * np.eye(N) - Ld, a)
    res = DDMRGSolver(run.pm.L_mpo, src, w, eta, chi_max=400,
                      cutoff=1e-14).run(n_sweeps=8, tol=1e-13)
    # Re G is only O(eps) accurate and carries a 1/eta amplification
    assert abs(res["ReG"] - np.real(a @ c)) < 1e-5
    assert abs(res["I"] - (-np.imag(a @ c) / np.pi)) < 1e-7


def test_streaming_expectation_matches_dense(setup):
    m, run, src, Ld, beta, k = setup
    a = src.to_dense()
    val = streaming_mpo_expectation(src, run.pm.L_mpo)
    assert abs(val - a @ Ld @ a) < 1e-9


def test_stationarity_and_chi_convergence():
    r"""Two separate facts.

    (a) At a stationary point ``I_var == I_direct`` identically, so their
        difference measures *sweep convergence*, not truncation.
    (b) The actual error against ED shrinks with ``chi``.
    """
    from ddmrg_ft import EDReference, momentum_operator_dense
    L, beta, eta, w = 8, 1.0, 0.3, 1.0
    m = XXChain(L)
    k = np.pi * 3 / (L + 1)
    run = ThermalDDMRG(m)
    run.thermalize([beta], dbeta=0.02, chi_max=200, cutoff=1e-13)
    src = run.source(beta, momentum=k, chi_max=200)
    I_ed = EDReference(m).spectral(momentum_operator_dense(m, "Sz", k), beta, [w], eta)[0]
    errs = []
    for chi in (8, 32, 256):
        r = DDMRGSolver(run.pm.L_mpo, src, w, eta, chi_max=chi,
                        cutoff=1e-12).run(n_sweeps=8, tol=1e-10)
        assert abs(r["I"] - r["I_direct"]) < 1e-6 * max(abs(r["I"]), 1e-6) + 1e-8
        errs.append(abs(r["I"] - I_ed))
    assert errs[-1] < errs[0]
    assert errs[-1] < 1e-5
