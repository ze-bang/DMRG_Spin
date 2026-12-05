"""QFI from a spectral function, against the Braunstein-Caves double sum."""

import numpy as np
import pytest

from ddmrg_ft.observables import QFIResult, qfi_from_spectrum, qfi_weight


def _exact_qfi(E, Ab, beta):
    """F_Q = 2 sum_{nm} (p_n-p_m)^2/(p_n+p_m) |A_nm|^2, the definition."""
    p = np.exp(-beta * (E - E[0]))
    p /= p.sum()
    dp = p[:, None] - p[None, :]
    sp = p[:, None] + p[None, :]
    ok = sp > 1e-300
    return 2.0 * np.sum(np.where(ok, dp ** 2 / np.where(ok, sp, 1.0), 0.0)
                        * np.abs(Ab) ** 2)


def _lehmann(E, Ab, beta):
    """Exact delta-function spectrum: positive frequencies and their weights."""
    p = np.exp(-beta * (E - E[0]))
    p /= p.sum()
    w = E[None, :] - E[:, None]                 # w[n,m] = E_m - E_n
    wt = p[:, None] * np.abs(Ab.T) ** 2         # weight of |<m|A|n>|^2
    pos = w > 1e-12
    return w[pos], wt[pos]


@pytest.fixture(scope="module")
def spectrum():
    rng = np.random.default_rng(7)
    N = 48
    H = rng.normal(size=(N, N))
    H = (H + H.T) / 2
    A = rng.normal(size=(N, N))
    A = (A + A.T) / 2
    E, V = np.linalg.eigh(H)
    return E, V.T @ A @ V


@pytest.mark.parametrize("beta", [0.3, 1.0, 3.0])
def test_kernel_reproduces_exact_qfi_on_delta_spectrum(spectrum, beta):
    """The weighted sum over exact poles IS the QFI -- no discretisation."""
    E, Ab = spectrum
    w, wt = _lehmann(E, Ab, beta)
    assert np.sum(qfi_weight(w, beta) * wt) == pytest.approx(
        _exact_qfi(E, Ab, beta), rel=1e-12)


@pytest.mark.parametrize("beta", [0.3, 1.0, 3.0])
def test_equivalent_forms_agree(spectrum, beta):
    """The tanh exponent depends on what it multiplies; pin both pairings.

    one tanh  with  chi''  =  pi (1 - e^{-bw}) S(w)
    two tanh  with  the symmetrised factor S(w) + S(-w)
    """
    E, Ab = spectrum
    w, wt = _lehmann(E, Ab, beta)
    exact = _exact_qfi(E, Ab, beta)
    boltz = -np.expm1(-beta * w)
    th = np.tanh(beta * w / 2)

    chi = np.pi * boltz * wt
    assert (4.0 / np.pi) * np.sum(th * chi) == pytest.approx(exact, rel=1e-12)

    sym = wt + np.exp(-beta * w) * wt          # S(w) + S(-w)
    assert 4.0 * np.sum(th ** 2 * sym) == pytest.approx(exact, rel=1e-12)


def test_tanh_squared_on_asymmetric_factor_is_wrong(spectrum):
    """Guard the convention: the literature weight on our S is a real error."""
    beta = 0.3
    E, Ab = spectrum
    w, wt = _lehmann(E, Ab, beta)
    wrong = 4.0 * np.sum(np.tanh(beta * w / 2) ** 2
                         * (-np.expm1(-beta * w)) * wt)
    exact = _exact_qfi(E, Ab, beta)
    assert wrong < 0.9 * exact          # ~15% low at this temperature


@pytest.mark.parametrize("beta", [0.5, 2.0])
def test_broadened_spectrum_converges_as_eta_shrinks(spectrum, beta):
    """Integrating a Lorentzian-broadened S recovers the exact QFI as eta->0."""
    E, Ab = spectrum
    w, wt = _lehmann(E, Ab, beta)
    exact = _exact_qfi(E, Ab, beta)
    span = float(E[-1] - E[0])
    grid = np.linspace(1e-4, 1.3 * span, 24000)

    errs = []
    for eta in (0.20, 0.10, 0.05):
        S = np.sum(wt[None, :] * (eta / np.pi)
                   / ((grid[:, None] - w[None, :]) ** 2 + eta ** 2), axis=1)
        res = qfi_from_spectrum(grid, S, beta, eta=eta)
        errs.append(abs(res.f_Q - exact) / exact)
    assert errs[-1] < errs[0]           # monotone improvement
    assert errs[-1] < 0.05


def test_result_reports_truncation(spectrum):
    """A window that misses the top of the band must flag it, not lie."""
    beta = 1.0
    E, Ab = spectrum
    w, wt = _lehmann(E, Ab, beta)
    eta = 0.1
    span = float(E[-1] - E[0])
    full = np.linspace(1e-4, 1.3 * span, 12000)
    short = np.linspace(1e-4, 0.35 * span, 4000)

    def broaden(g):
        return np.sum(wt[None, :] * (eta / np.pi)
                      / ((g[:, None] - w[None, :]) ** 2 + eta ** 2), axis=1)

    a = qfi_from_spectrum(full, broaden(full), beta, eta=eta)
    b = qfi_from_spectrum(short, broaden(short), beta, eta=eta)
    assert b.f_Q < a.f_Q                       # truncation loses weight
    assert b.tail_fraction > a.tail_fraction   # and is visible in the diagnostic


def test_entanglement_depth_is_the_floor():
    g = np.linspace(1e-6, 10.0, 2000)
    S = np.exp(-((g - 3.0) ** 2) / 0.5)
    r = qfi_from_spectrum(g, S, 1.0)
    assert r.entanglement_depth == max(1, int(np.floor(r.f_Q)))


def test_eta_extrapolation_beats_the_smallest_eta(spectrum):
    """Lorentzian bias is O(eta); the linear intercept should be far better."""
    from ddmrg_ft.observables import qfi_extrapolate
    beta = 0.5
    E, Ab = spectrum
    w, wt = _lehmann(E, Ab, beta)
    exact = _exact_qfi(E, Ab, beta)
    span = float(E[-1] - E[0])
    grid = np.linspace(1e-4, 1.4 * span, 40000)

    rs = []
    for eta in (0.10, 0.05):
        S = np.sum(wt[None, :] * (eta / np.pi)
                   / ((grid[:, None] - w[None, :]) ** 2 + eta ** 2), axis=1)
        rs.append(qfi_from_spectrum(grid, S, beta, eta=eta))

    ex = qfi_extrapolate(rs)
    assert ex.eta == 0.0
    assert abs(ex.f_Q - exact) < 0.3 * abs(rs[-1].f_Q - exact)


def test_extrapolate_rejects_inconsistent_inputs(spectrum):
    from ddmrg_ft.observables import qfi_extrapolate
    a = QFIResult(beta=1.0, f_Q=1.0, tail_fraction=0.0, norm=1.0, eta=0.1)
    b = QFIResult(beta=1.0, f_Q=0.9, tail_fraction=0.0, norm=1.0, eta=0.1)
    c = QFIResult(beta=2.0, f_Q=0.9, tail_fraction=0.0, norm=1.0, eta=0.05)
    with pytest.raises(ValueError, match="duplicate eta"):
        qfi_extrapolate([a, b])
    with pytest.raises(ValueError, match="several temperatures"):
        qfi_extrapolate([a, c])
    with pytest.raises(ValueError, match="needs 2 broadenings"):
        qfi_extrapolate([a])
