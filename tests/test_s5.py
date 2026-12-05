"""Time evolution, finite temperature and dynamics (``evolve``, ``thermal``, ``dynamics``, ``ddmrg``).

Tier 0 (seconds): Trotter schedules; TEBD (orders 1, 2, 4; with swap gates for longer-range pairs), TDVP (two-site;
one-site with the global subspace expansion) and imaginary-time norms against exact diagonalization (ED) of the same
spec; checkpoint and resume; the partner run; refusals; the doubled chain (L|1>> = 0 by ED, the MPS of |1>>);
purification against ED thermodynamics (TEBD, and TDVP with DDMRG_FT_Spin's warm-up on a J1-J2 chain); the free-fermion
references against ED; real-time correlations at T = 0 and T > 0 against them; the Fourier transform, sum rule,
detailed balance and the QFI port; the vendored DDMRG_FT_Spin (Lanczos fix, the spec adapter, its correction vector).
Tier 1 (minutes, marked slow): XX and transverse-field Ising chains of 32 sites, <S^z_i(t) S^z_j> to t = 10 by TEBD
and TDVP, thermodynamics by purification, S^zz(k, omega) by the correction vector and from real time, all against
the exact free-fermion results; the 64-site Neel chain on the fixed DDMRG_FT_Spin engine.

Set DMRG_SUITE_RECORDS=<file.jsonl> to append the measured numbers to a file."""
import json
import math
import os
import warnings

import numpy as np
import pytest
import scipy.linalg

from dmrg_suite import dynamics as D, ed, evolve as EV, exact as X, model as M, run, thermal as TH
from dmrg_suite.backends import Schedule, Unsupported


@pytest.fixture
def record():
    path = os.environ.get("DMRG_SUITE_RECORDS")

    def rec(row, **kw):
        if path:
            with open(path, "a") as f:
                f.write(json.dumps({"row": row, **kw}, default=lambda x: x.tolist() if hasattr(x, "tolist")
                                   else float(np.real(x))) + "\n")
    return rec


# ---- helpers ------------------------------------------------------------------------------------------------------
def heis_field(L, J2=0.0, h=0.3, Delta=1.0, dm=0.0):
    """Open XXZ chain with an optional J2 (next-nearest), a uniform field h along z and a DM-like complex coupling."""
    terms = []
    for i in range(L - 1):
        terms += M.xxz_terms([(i, i + 1)], 1.0, Delta)
        if dm:
            terms += [(0.5j * dm, (("Sp", i), ("Sm", i + 1))), (-0.5j * dm, (("Sm", i), ("Sp", i + 1)))]
    for i in range(L - 2):
        if J2:
            terms += M.xxz_terms([(i, i + 2)], J2, Delta)
    terms += [(complex(-h), (("Sz", i),)) for i in range(L)]
    return M.ModelSpec(N=L, terms=[(complex(c), o) for c, o in terms], symmetry=["U1:Sz"],
                       lattice={"kind": "chain", "boundary": "open", "L": L}, name=f"heis_L{L}_J2{J2}_h{h}_dm{dm}")


def op_ed(spec, op, i):
    s = M.ModelSpec(N=spec.N, terms=[(1.0 + 0j, ((op, i),))], sites=dict(spec.sites))
    return ed.hamiltonian(s)[0].toarray()


def H_ed(spec):
    return ed.hamiltonian(spec)[0].toarray()


def product_ed(spec, sz):
    d = int(round(2 * spec.S + 1))
    code = sum(int(round(spec.S - z)) * d ** s for s, z in enumerate(sz))
    v = np.zeros(d ** spec.N, dtype=complex)
    v[code] = 1.0
    return v


def sz_ed(spec, v):
    return np.array([np.real(np.vdot(v, op_ed(spec, "Sz", i) @ v)) / np.real(np.vdot(v, v)) for i in range(spec.N)])


NEEL8 = [0.5, -0.5] * 4


def _quench_error(spec, cfg, t=1.0, start=NEEL8):
    tr = EV.evolve(spec, start, [t], cfg, symmetry="U1:Sz")
    v = scipy.linalg.expm(-1j * t * H_ed(spec)) @ product_ed(spec, start)
    return float(np.max(np.abs(np.array(tr.records[-1]["Sz"]) - sz_ed(spec, v)))), tr


# ---- tier 0: schedules, TEBD, TDVP ------------------------------------------------------------------------------
@pytest.mark.tier0
def test_trotter_schedules_and_layers():
    assert EV.trotter_sequence(2, 1) == [(0, 1.0), (1, 1.0)]
    assert EV.trotter_sequence(2, 2) == [(0, 0.5), (1, 1.0), (0, 0.5)]
    for nl in (1, 2, 3):
        seq = EV.trotter_sequence(nl, 4)
        for l in range(nl):
            assert abs(sum(f for k, f in seq if k == l) - 1.0) < 1e-13
        assert all(seq[i][0] != seq[i + 1][0] for i in range(len(seq) - 1))
    lay = EV.layers([(i, i + 1) for i in range(7)])
    assert lay == [[(0, 1), (2, 3), (4, 5), (6, 7)], [(1, 2), (3, 4), (5, 6)]]
    pairs = [(i, i + 1) for i in range(7)] + [(i, i + 2) for i in range(6)]
    for layer in EV.layers(pairs):
        sites = [s for p in layer for s in p]
        assert len(sites) == len(set(sites))
    assert sorted(p for layer in EV.layers(pairs) for p in layer) == sorted(pairs)


@pytest.mark.tier0
@pytest.mark.parametrize("order", [1, 2, 4])
def test_tebd_converges_at_its_order_against_ed(order, record):
    """Heisenberg chain with a field and a DM coupling (complex), L = 8, Neel quench to t = 1, bond dimension exact
    (64 > 16): the Trotter error falls as dt^order."""
    spec = heis_field(8, h=0.3, dm=0.2)
    errs = []
    for dt in (0.1, 0.05):
        e, _ = _quench_error(spec, EV.Evolution(method="tebd", order=order, dt=dt, chi=64, cutoff=1e-14))
        errs.append(e)
    ratio = errs[0] / errs[1]
    record("tebd_order", order=order, err_dt01=errs[0], err_dt005=errs[1], ratio=ratio)
    assert ratio > 0.7 * 2 ** order
    if order == 4:
        assert errs[1] < 1e-6


@pytest.mark.tier0
def test_tebd_with_swaps_for_next_nearest_pairs(record):
    """J1-J2 chain (J2 pairs two apart: swap gates) with a field, L = 8: order 4 at dt = 0.05 against ED."""
    spec = heis_field(8, J2=0.5, h=0.2)
    e, tr = _quench_error(spec, EV.Evolution(method="tebd", order=4, dt=0.05, chi=64, cutoff=1e-14))
    record("tebd_swaps", err=e)
    assert e < 1e-5


@pytest.mark.tier0
@pytest.mark.parametrize("nsite,gse", [(2, 0), (1, 2)])
def test_tdvp_against_ed(nsite, gse, record):
    spec = heis_field(8, J2=0.5, h=0.2)
    cfg = EV.Evolution(method="tdvp", nsite=nsite, gse=gse, dt=0.02, chi=64, cutoff=1e-14)
    e, tr = _quench_error(spec, cfg)
    record("tdvp", nsite=nsite, gse=gse, err=e, chi=tr.records[-1]["chi"])
    assert e < (1e-5 if nsite == 2 else 1e-4)


HAVE_JULIA = bool(os.environ.get("DMRG_SUITE_JULIA") or __import__("shutil").which("julia"))


@pytest.mark.tier0
@pytest.mark.julia
@pytest.mark.skipif(not HAVE_JULIA, reason="no julia (set DMRG_SUITE_JULIA)")
def test_itensors_tdvp_through_the_verb(record):
    """The same verb on the ITensors backend (stage S4's real-time TDVP, CPU): J1-J2 chain with a field, L = 8,
    Neel quench to t = 1, against ED."""
    spec = heis_field(8, J2=0.5, h=0.2)
    tr = EV.evolve(spec, NEEL8, [0.5, 1.0], EV.Evolution(method="tdvp", nsite=2, dt=0.02, chi=64, cutoff=1e-14),
                   backend="itensors")
    v = scipy.linalg.expm(-1j * 1.0 * H_ed(spec)) @ product_ed(spec, NEEL8)
    e = float(np.max(np.abs(np.array(tr.records[-1]["Sz"]) - sz_ed(spec, v))))
    record("itensors_tdvp", err=e)
    assert tr.backend == "itensors" and e < 1e-5


def xfield_chain(L, J2, hx, hz=0.1):
    """Open Heisenberg chain with J2 and a field along x (and a little along z, so the ground state is unique): no
    conserved charge, as in Kitaev models."""
    terms = []
    for i in range(L - 1):
        terms += M.xxz_terms([(i, i + 1)], 1.0, 1.0)
    for i in range(L - 2):
        terms += M.xxz_terms([(i, i + 2)], J2, 1.0)
    terms += [(complex(-hx), (("Sx", i),)) for i in range(L)] + [(complex(-hz), (("Sz", i),)) for i in range(L)]
    return M.ModelSpec(N=L, terms=[(complex(c), o) for c, o in terms], symmetry=[],
                       lattice={"kind": "chain", "boundary": "open", "L": L}, name=f"xfield_L{L}_J2{J2}_hx{hx}")


@pytest.mark.tier0
@pytest.mark.julia
@pytest.mark.skipif(not HAVE_JULIA, reason="no julia (set DMRG_SUITE_JULIA)")
def test_itensors_kick_after_quench_against_ed(record):
    """A kick after a quench on the ITensors backend: start = the backend's DMRG ground
    state of H0, quench to H1, kicks S^z_3 and S^x_5; G_m[a, i](t) = <psi(t)| S^a_i |phi_m(t)> for a = x, y, z and
    every i, both states by two-site TDVP, against dense ED (L = 8, chi 64 = exact) to t = 1. The start's phase
    cancels (it enters bra and ket)."""
    from dmrg_suite.backends.itensors_backend import ItensorsBackend
    spec0, spec1 = xfield_chain(8, 0.3, 0.4), xfield_chain(8, 0.1, 0.7)
    be = ItensorsBackend("cpu")
    gs = be.ground_state(spec0, Schedule(chi=[16, 32, 64, 64, 64, 64, 64, 64], cutoff=1e-14, solver_tol=1e-14),
                         symmetry="none")
    ts = [0.0, 0.5, 1.0]
    kicks = [(3, "Sz"), (5, "Sx")]
    res = be.kick_quench(spec1, ts, 0.02, 64, kicks, psi=gs, cutoff=1e-14)
    E, V = np.linalg.eigh(H_ed(spec0))
    v0 = V[:, 0].astype(complex)
    H1 = H_ed(spec1)
    O = {a: [op_ed(spec0, a, i) for i in range(8)] for a in ("Sx", "Sy", "Sz")}
    err = 0.0
    for k, t in enumerate(ts):
        U = scipy.linalg.expm(-1j * t * H1)
        psi = U @ v0
        for m, (j, b) in enumerate(kicks):
            phi = U @ (O[b][j] @ v0)
            G = np.array([[np.vdot(psi, O[a][i] @ phi) for i in range(8)] for a in ("Sx", "Sy", "Sz")])
            err = max(err, float(np.max(np.abs(res["G"][k, m] - G))))
    dEq = abs(res["E_quench"] - float(np.real(np.vdot(v0, H1 @ v0))))
    record("itensors_kick_quench", err=err, dE_quench=dEq, dE0=gs.energy - E[0], chi=res["chi_phi"])
    assert abs(gs.energy - E[0]) < 1e-9 and dEq < 1e-9 and err < 1e-6


@pytest.mark.tier0
@pytest.mark.parametrize("method", ["tebd", "tdvp"])
def test_imaginary_time_keeps_the_norm(method, record):
    """exp(-tau H)|Neel>: log ||.|| and <S^z> against ED at tau = 1 (L = 8)."""
    spec = heis_field(8, h=0.3)
    cfg = EV.Evolution(method=method, order=4, nsite=2, dt=0.02, chi=64, cutoff=1e-14)
    tr = EV.evolve(spec, NEEL8, [0.5, 1.0], cfg, imaginary=True, observables=("Sz", "energy"))
    H = H_ed(spec)
    v = scipy.linalg.expm(-1.0 * H) @ product_ed(spec, NEEL8)
    const = tr.const
    logn_ed = math.log(np.linalg.norm(v))
    logn = tr.records[-1]["log_norm"] - 1.0 * const     # the evolution leaves out the constant
    dz = float(np.max(np.abs(np.array(tr.records[-1]["Sz"]) - sz_ed(spec, v))))
    E_ed = float(np.real(np.vdot(v, H @ v)) / np.real(np.vdot(v, v)))
    record("imag_norm", method=method, dlogn=logn - logn_ed, dSz=dz, dE=tr.records[-1]["energy"] - E_ed)
    assert abs(logn - logn_ed) < 1e-6 and dz < 1e-6 and abs(tr.records[-1]["energy"] - E_ed) < 1e-6


@pytest.mark.tier0
@pytest.mark.parametrize("method", ["tebd", "tdvp"])
def test_checkpoint_and_resume_reproduce_the_run(method, tmp_path):
    spec = heis_field(8, J2=0.3, h=0.2)
    times = [0.25, 0.5, 0.75]
    base = dict(method=method, order=2, nsite=2, dt=0.05, chi=32, cutoff=1e-12)
    full = EV.evolve(spec, NEEL8, times, EV.Evolution(**base))
    ck = str(tmp_path / "ck.h5")
    EV.evolve(spec, NEEL8, times[:2], EV.Evolution(**base, checkpoint=ck))
    res = EV.evolve(spec, NEEL8, times, EV.Evolution(**base, checkpoint=ck), resume=True)
    assert res.extra.get("resumed_at") == 0.5
    assert [r["t"] for r in res.records] == times
    assert np.max(np.abs(np.array(res.records[-1]["Sz"]) - np.array(full.records[-1]["Sz"]))) < 1e-10
    with pytest.raises(ValueError, match="other settings"):
        EV.evolve(spec, NEEL8, times, EV.Evolution(**{**base, "chi": 16}, checkpoint=ck), resume=True)


@pytest.mark.tier0
def test_partner_run_certifies(record):
    spec = heis_field(8, h=0.2)
    cfg = EV.Evolution(method="tebd", order=2, dt=0.05, chi=8, partner={"chi": 4, "dt": 0.5})
    out = EV.certify(spec, NEEL8, [0.5, 1.0, 2.0], cfg, keys=("Sz",), tol=1e-2)
    record("partner", max_diff=out["max_diff"]["Sz"], until=out["certified_until"]["Sz"])
    assert out["partner_config"]["chi"] == 32 and abs(out["partner_config"]["dt"] - 0.025) < 1e-15
    assert 0 < out["max_diff"]["Sz"] < 0.1
    assert out["certified_until"]["Sz"] is not None


@pytest.mark.tier0
def test_refusals_name_the_reason():
    spec = heis_field(6)
    three = M.ModelSpec(N=4, terms=[(1.0 + 0j, (("Sz", 0), ("Sz", 1), ("Sz", 2)))], symmetry=["U1:Sz"])
    cases = [(spec, "tebd", "block2", False, "block2"), (M.xxz_chain_infinite(2), "tdvp", "tenpy", False, "finite"),
             (three, "tebd", "tenpy", False, "three or more"), (spec, "tebd", "itensors", False, "TEBD"),
             (spec, "tdvp", "itensors-gpu", True, "imaginary")]
    for s, meth, be, imag, word in cases:
        ok, why = EV.support(s, meth, be, imag)
        assert not ok and word in why, (meth, be, why)
        with pytest.raises(Unsupported, match=word):
            EV.evolve(s, "neel", [0.1], EV.Evolution(method=meth), backend=be, imaginary=imag)
    assert EV.support(three, "tdvp")[0]


# ---- tier 0: purification --------------------------------------------------------------------------------------
def identity_ed(spec2):
    """|1>> = sum_a |a>_p F|a>_q in the ED basis of the doubled spec."""
    S = spec2.S
    d = int(round(2 * S + 1))
    one = M.ModelSpec(N=1, terms=[(1.0 + 0j, (("Sp", 0),))], sites={"type": "spin", "S": S})
    Sp = ed.hamiltonian(one)[0].toarray()
    Sy = (Sp - Sp.conj().T) / 2j
    F = scipy.linalg.expm(-1j * np.pi * Sy)
    n = spec2.N // 2
    v = np.zeros(d ** spec2.N, dtype=complex)
    for code in range(d ** spec2.N):
        dig = [(code // d ** s) % d for s in range(spec2.N)]
        v[code] = np.prod([F[dig[2 * i + 1], dig[2 * i]] for i in range(n)])
    return v


@pytest.mark.tier0
@pytest.mark.parametrize("S", [0.5, 1.0])
def test_liouvillian_annihilates_the_identity(S, record):
    N = 3 if S == 0.5 else 2
    terms = M.xxz_terms([(0, 1)], 1.0, 0.7) + [(0.3j, (("Sp", 0), ("Sm", N - 1))), (-0.3j, (("Sm", 0), ("Sp", N - 1)))]
    terms += [(0.4 + 0j, (("Sz", 1),)), (0.25 + 0j, (("Sz", 0), ("Sz", 0)))]
    if N == 3:
        terms += [(0.2 + 0j, (("Sz", 0), ("Sp", 1), ("Sm", 2))), (0.2 + 0j, (("Sz", 0), ("Sm", 1), ("Sp", 2)))]
    spec = M.ModelSpec(N=N, terms=[(complex(c), o) for c, o in terms], sites={"type": "spin", "S": S},
                       symmetry=["U1:Sz"], name="mix")
    v = identity_ed(TH.doubled(spec, 1, 0))
    L = H_ed(TH.doubled(spec, 1.0, -1.0))
    H_P, H_Q = H_ed(TH.doubled(spec, 1, 0)), H_ed(TH.doubled(spec, 0, 1))
    r = float(np.linalg.norm(L @ v) / np.linalg.norm(v))
    record("liouvillian_identity", S=S, residual=r)
    assert r < 1e-12 and np.linalg.norm(H_P @ v - H_Q @ v) < 1e-12 * np.linalg.norm(v)
    # the MPS of |1>> (normalized): <H_P> = Tr H / D and <L> = <L^2> = 0
    s2 = TH.doubled(spec, 1.0, -1.0)
    psi = TH.infinite_temperature_state(s2)
    ML, cL = EV.tenpy_model(s2)
    MP, cP = EV.tenpy_model(TH.doubled(spec, 1, 0))
    H = H_ed(spec)
    assert abs(float(np.real(ML.H_MPO.expectation_value(psi))) + cL) < 1e-12
    assert abs(float(np.real(ML.H_MPO.variance(psi)))) < 1e-12
    assert abs(float(np.real(MP.H_MPO.expectation_value(psi))) + cP - np.trace(H).real / H.shape[0]) < 1e-12


def thermal_ed(spec, beta):
    w = np.linalg.eigvalsh(H_ed(spec))
    lz = float(np.log(np.sum(np.exp(-beta * (w - w.min())))) - beta * w.min())
    p = np.exp(-beta * (w - w.min()))
    return float(np.sum(p * w) / np.sum(p)), lz


@pytest.mark.tier0
@pytest.mark.parametrize("case", ["tebd-nn", "tdvp-nn", "tdvp-j1j2-warmup", "tebd-j1j2"])
def test_purification_against_ed(case, record):
    meth, kind = case.split("-", 1)
    spec = heis_field(6, J2=0.5 if "j1j2" in kind else 0.0, h=0.3)
    cfg = EV.Evolution(method=meth, order=4, nsite=2, dt=0.0125, chi=256, cutoff=1e-14)
    betas = [0.0, 0.5, 1.0, 2.0]
    th = TH.cool(spec, betas, cfg, observables=("Sz", "C"))
    worst = 0.0
    for b, E, lz in zip(th.beta, th.energy, th.logZ):
        E_ed, lz_ed = thermal_ed(spec, b)
        worst = max(worst, abs(E - E_ed), abs(lz - lz_ed))
    record("purification_ed", case=case, worst=worst, warmup=th.extra["warmup"])
    assert ("warmup" in kind) == (th.extra["warmup"] is not None)
    assert worst < (1e-4 if meth == "tdvp" and "j1j2" in kind else 1e-6)


@pytest.mark.tier0
def test_metts_against_ed(record):
    """METTS on the 8-site chain with a field at beta = 1, collapses alternating z and x (grand canonical, no
    symmetry), against ED over the whole space: within 4 error bars. z-only collapses (basis "z", U(1)) keep the
    start's S^z sector, but mix slowly: on this chain, 150 samples sat 2-3 error bars below ED's canonical energy for
    two seeds and drifted up with more samples (dev probe 2026-12-03), so the bins understate their error; only their
    sector and the refusal are tested here."""
    spec = heis_field(8, h=0.3)
    out = TH.metts(spec, 1.0, 60, EV.Evolution(method="tebd", order=2, dt=0.05, chi=64), symmetry="none", basis="zx",
                   seed=11)
    E_ed = thermal_ed(spec, 1.0)[0]
    E, err = out["mean"]["energy"], out["err"]["energy"]
    record("metts", basis="zx", E=E, err=err, E_ed=E_ed, n=out["n"])
    assert err < 0.1 and abs(E - E_ed) < 4 * err
    z = TH.metts(spec, 1.0, 6, EV.Evolution(method="tebd", order=2, dt=0.05, chi=64), symmetry="U1:Sz", basis="z",
                 seed=1, burn_in=1)
    assert abs(sum(z["mean"]["Sz"])) < 1e-12
    with pytest.raises(Unsupported, match="breaks S\\^z"):
        TH.metts(spec, 1.0, 1, symmetry="U1:Sz", basis="zx")


# ---- tier 0: free-fermion references and correlations ----------------------------------------------------------
@pytest.mark.tier0
@pytest.mark.parametrize("which", ["xx", "tfi"])
def test_free_fermion_reference_against_ed(which, record):
    spec = X.xx_chain(8, 1.0, 0.25) if which == "xx" else X.tfi_chain(8, 1.0, 0.7)
    mj = X.Majorana.from_spec(spec)
    H = H_ed(spec)
    w, V = np.linalg.eigh(H)
    g = V[:, 0]
    worst = abs(mj.energy() - w[0])
    for beta in (0.7, 2.0):
        E_ed, lz_ed = thermal_ed(spec, beta)
        worst = max(worst, abs(mj.energy(beta) - E_ed), abs(mj.logZ(beta) - lz_ed))
    Z = [op_ed(spec, "Sz", i) for i in range(8)]
    t, j = 1.3, 3
    U = scipy.linalg.expm(-1j * t * H)
    for beta in (math.inf, 0.7):
        rho = np.outer(g, g.conj()) if math.isinf(beta) else scipy.linalg.expm(-beta * H) / np.exp(thermal_ed(spec, beta)[1])
        ref = np.array([np.trace(rho @ U.conj().T @ Z[i] @ U @ Z[j]) for i in range(8)])
        worst = max(worst, float(np.max(np.abs(mj.szsz_t(t, j, beta) - ref))))
        c = D.sine_mode(8, 3)[1]
        Ac = sum(ci * Zi for ci, Zi in zip(c, Z))
        refc = np.trace(rho @ U.conj().T @ Ac @ U @ Ac)
        worst = max(worst, abs(mj.szsz_c_t(t, c, beta) - refc))
        # Lorentzian spectrum against the Lehmann sum of ED
        ws = np.linspace(-1.0, 3.0, 9)
        Sx = mj.szsz_spectrum(ws, c, beta, eta=0.1)
        p = np.zeros(len(w))
        if math.isinf(beta):
            p[0] = 1.0
        else:
            p = np.exp(-beta * (w - w[0]))
            p /= p.sum()
        Am = V.conj().T @ Ac @ V
        lam = np.array([np.sum(p[None, :] * np.abs(Am) ** 2 * D.lorentzian(om - (w[:, None] - w[None, :]), 0.1))
                        for om in ws])
        worst = max(worst, float(np.max(np.abs(Sx - lam))))
    record("free_fermion_ed", which=which, worst=worst)
    assert worst < 1e-10


def _xx_gs(L, chi=64, h=0.0):
    spec = X.xx_chain(L, 1.0, h)
    gs, _, _ = run.ground_state(spec, "tenpy", Schedule(chi=[chi] * 10, mixer_sweeps=4, solver_tol=1e-13),
                                symmetry="U1:Sz")
    return spec, gs


@pytest.mark.tier0
@pytest.mark.parametrize("method", ["tebd", "tdvp"])
def test_ground_state_correlator_against_free_fermions(method, record):
    spec, gs = _xx_gs(8)
    mj = X.Majorana.from_spec(spec)
    cfg = EV.Evolution(method=method, order=4, nsite=2, dt=0.02, chi=64, cutoff=1e-14)
    ts = [0.0, 0.5, 1.0]
    cor = D.correlator(spec, gs, ts, cfg, j=3)
    err = max(float(np.max(np.abs(cor.G[k] - mj.szsz_t(t, 3)))) for k, t in enumerate(ts))
    c = D.sine_mode(8, 2)[1]
    cc = D.correlator(spec, gs, ts, cfg, coeffs=c)
    errc = max(abs(cc.G[k, 0] - mj.szsz_c_t(t, c)) for k, t in enumerate(ts))
    record("gs_correlator", method=method, err=err, err_mode=errc)
    assert err < 1e-6 and errc < 1e-6


@pytest.mark.tier0
def test_correlator_several_operators_from_one_evolution(record):
    """A = ("Sx", "Sy", "Sz") gives G[t, a, i] from one evolution (a kick correlator G^{ab}_ij needs all three):
    equal to three single-operator runs, and its Sz part equal to the free-fermion <S^z_i(t) S^z_j> (TFI chain, no
    symmetry, TDVP)."""
    spec = X.tfi_chain(8, 1.0, 1.0)
    mj = X.Majorana.from_spec(spec)
    gs, _, _ = run.ground_state(spec, "tenpy", Schedule(chi=[64] * 10, mixer_sweeps=4, solver_tol=1e-13),
                                symmetry="none")
    cfg = EV.Evolution(method="tdvp", nsite=2, dt=0.02, chi=64, cutoff=1e-14)
    ts = [0.0, 0.5, 1.0]
    cor = D.correlator(spec, gs, ts, cfg, A=("Sx", "Sy", "Sz"), j=3, symmetry="none")
    assert cor.G.shape == (3, 3, 8) and cor.extra["A"] == ["Sx", "Sy", "Sz"]
    same = max(float(np.max(np.abs(cor.G[:, a] - D.correlator(spec, gs, ts, cfg, A=op, j=3, symmetry="none").G)))
               for a, op in enumerate(("Sx", "Sy", "Sz")))
    err = max(float(np.max(np.abs(cor.G[k, 2] - mj.szsz_t(t, 3)))) for k, t in enumerate(ts))
    record("correlator_several_ops", same=same, err_szsz=err)
    assert same < 1e-10 and err < 1e-6
    with pytest.raises(ValueError):
        D.correlator(spec, gs, ts, cfg, A=("Sz", "Sz"), coeffs=np.ones(8), symmetry="none")


@pytest.mark.tier0
def test_thermal_correlator_against_free_fermions(record):
    spec = X.xx_chain(6, 1.0, 0.2)
    mj = X.Majorana.from_spec(spec)
    beta, ts = 1.0, [0.0, 0.5, 1.0]
    cool = EV.Evolution(method="tebd", order=4, dt=0.0125, chi=128, cutoff=1e-14)
    cfg = EV.Evolution(method="tebd", order=4, dt=0.02, chi=128, cutoff=1e-14)
    cor = D.thermal_correlator(spec, beta, ts, cfg, j=2, cool_cfg=cool)
    err = max(float(np.max(np.abs(cor.G[k] - mj.szsz_t(t, 2, beta)))) for k, t in enumerate(ts))
    record("thermal_correlator", err=err)
    assert err < 1e-6


@pytest.mark.tier0
def test_fourier_transform_sum_rule_and_detailed_balance():
    f = np.array([0.4, 1.1, 2.5])
    a = np.array([0.3, 0.5, 0.2])
    t = np.linspace(0, 40, 4001)
    G = (a[None, :] * np.exp(-1j * f[None, :] * t[:, None])).sum(1)
    ws = np.linspace(-1, 4, 51)
    S = D.spectrum_from_time(t, G, ws, sigma_t=8.0)
    ref = sum(ai * D.gaussian(ws - fi, 1 / 8.0) for ai, fi in zip(a, f))
    assert np.max(np.abs(S - ref)) < 1e-6
    sr = D.sum_rule(np.linspace(-3, 6, 2001), D.spectrum_from_time(t, G, np.linspace(-3, 6, 2001), 8.0), G[0].real)
    assert abs(sr["coverage"] - 1) < 1e-4
    w = np.linspace(-3, 3, 61)
    beta = 1.3
    Sdb = np.where(w > 0, np.exp(-w ** 2), np.exp(beta * w) * np.exp(-w ** 2))
    assert np.max(np.abs(D.detailed_balance_residual(w, Sdb, beta))) < 1e-12


@pytest.mark.tier0
def test_qfi_port_equals_ddmrg_ft():
    from ddmrg_ft.observables.fisher import qfi_from_spectrum as ref
    rng = np.random.default_rng(3)
    w = np.linspace(-2, 5, 141)
    S = np.abs(rng.normal(size=w.size))
    for beta in (0.3, 2.0):
        a, b = D.qfi_from_spectrum(w, S, beta, warn=False), ref(w, S, beta)
        assert a.f_Q == b.f_Q and a.tail_fraction == b.tail_fraction and a.norm == b.norm
    with pytest.warns(UserWarning, match="first order in eta"):
        q = D.qfi_from_spectrum(w, S, 1.0, eta=0.1)
    assert q.eta_bias_warning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qs = [D.qfi_from_spectrum(w, S + e, 1.0, eta=e) for e in (0.05, 0.1)]
    assert D.qfi_extrapolate(qs).eta == 0.0


# ---- tier 0: the vendored DDMRG_FT_Spin engine ----------------------------------------------------------------------
@pytest.mark.tier0
def test_ddmrg_ft_lanczos_breakdown_at_the_first_iteration():
    """DDMRG_FT_Spin 49d795c divided by zero when Lanczos broke down at its first iteration (b = 0: the start vector is an
    eigenvector) before min_iter; the suite's copy stops there with the exact eigenvalue."""
    from ddmrg_ft import SpinHalfSite
    from ddmrg_ft.algorithms.krylov import lanczos_ground_state
    from ddmrg_ft.linalg.symtensor import SymTensor
    leg = SpinHalfSite(None).leg
    v0 = SymTensor.from_ndarray(np.array([0.6, 0.8]), [leg], labels=["p"])
    with np.errstate(all="raise"):
        E, psi, info = lanczos_ground_state(lambda v: v * 2.5, v0, min_iter=2)
    assert E == pytest.approx(2.5, abs=1e-14) and np.all(np.isfinite(psi.to_ndarray()))
    assert info.n_iter == 1


_POOL_CHILD = """
import json
import numpy as np
from ddmrg_ft import HeisenbergChain
from ddmrg_ft.algorithms.spectral import POOL_START_METHOD, ThermalDDMRG
a = np.random.default_rng(0).standard_normal((800, 800))
a = a @ a                                    # a BLAS (OpenMP) thread team now exists in this process
run = ThermalDDMRG(HeisenbergChain(4))
run.thermalize([0.5], dbeta=0.05, chi_max=32)
w = np.linspace(0.0, 2.0, 4)
out = {str(n): run.spectrum(0.5, w, 0.3, momentum=2 * np.pi / 5, chi_max=16, n_jobs=n, n_sweeps=3).I.tolist()
       for n in (1, 2)}
print(json.dumps({"method": POOL_START_METHOD, **out}))
"""


@pytest.mark.tier0
def test_ddmrg_ft_parallel_frequencies_do_not_hang(record, tmp_path):
    """dmrg_suite fix 2 in the vendored DDMRG_FT_Spin: ``spectrum(n_jobs > 1)`` spawns its workers, each with one BLAS
    thread. The source forked them, and on a cluster with FlexiBLAS/AOCL (OMP_NUM_THREADS = 4) a forked child of a
    process whose BLAS had run a thread team hung at its first BLAS call: DDMRG_FT_Spin's own
    test_parallel_matches_serial, its README ledger and the 10-site correction vector all hung to their time limits.
    The child below runs a threaded BLAS product first, then 2 workers against 1; a hang fails at the timeout instead
    of holding the job. The child is a script without a ``__main__`` guard: spawned workers must not re-run it (the
    fork pool never did). Serial and parallel differ only by the warm starts across frequency blocks (DDMRG_FT_Spin's
    own test: 1e-8)."""
    pytest.importorskip("ddmrg_ft", reason="needs ddmrg_ft installed (pip install ./vendor/ddmrg_ft)")
    import subprocess
    import sys
    script = tmp_path / "pool_child.py"
    script.write_text(_POOL_CHILD)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300, env=env,
                       cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    diff = float(np.max(np.abs(np.array(out["1"]) - np.array(out["2"]))))
    record("ddmrg_ft_pool", method=out["method"], diff=diff)
    assert out["method"] == "spawn" and diff < 1e-8


@pytest.mark.tier0
def test_ddmrg_adapter_spectrum_equals_ed():
    from dmrg_suite import ddmrg
    for spec in (heis_field(6, J2=0.4, h=0.3, dm=0.2),
                 M.ModelSpec(N=4, terms=M.xxz_terms([(0, 1), (1, 2), (2, 3), (0, 3)], 1.0, 0.8)
                             + [(0.3 + 0j, (("Sz", 1), ("Sz", 1)))], sites={"type": "spin", "S": 1.0},
                             symmetry=["U1:Sz"], name="s1")):
        chain, const = ddmrg.to_chain(spec)
        a = np.sort(np.linalg.eigvalsh(chain.dense_H())) + const
        b = np.sort(np.linalg.eigvalsh(H_ed(spec)))
        assert np.max(np.abs(a - b)) < 1e-12


@pytest.mark.tier0
def test_ddmrg_correction_vector_against_free_fermions(record):
    """XX chain L = 8, T = 0 and beta = 2, S^zz of a standing wave, Lorentzian eta = 0.2, at exact bond dimension."""
    from dmrg_suite import ddmrg
    spec = X.xx_chain(8, 1.0, 0.0)
    mj = X.Majorana.from_spec(spec)
    k, c = D.sine_mode(8, 3)
    ws = np.linspace(-0.5, 2.5, 7)
    g = ddmrg.ground_state_spectrum(spec, ws, 0.2, c, chi_gs=64, chi_cv=64)
    e0 = float(np.max(np.abs(g["I"] - mj.szsz_spectrum(ws, c, eta=0.2))))
    t = ddmrg.thermal_spectrum(spec, 2.0, ws, 0.2, coeffs=c, chi_thermal=256, chi_cv=128, dbeta=0.01)
    e2 = float(np.max(np.abs(t["I"] - mj.szsz_spectrum(ws, c, 2.0, eta=0.2))))
    eE = abs(t["energy"] - mj.energy(2.0))
    record("ddmrg_cv_free_fermion", err_T0=e0, err_beta2=e2, err_E=eE, peak=float(np.max(g["I"])))
    # DDMRG_FT_Spin's own cooling is ~1e-4 off in <H> at beta = 2 (its README: 9e-5 on the L = 8 Heisenberg chain); the
    # suite's native purification is checked in test_purification_against_ed
    assert e0 < 1e-5 and e2 < 1e-4 and eE < 1e-3


@pytest.mark.tier0
def test_ddmrg_thermal_spectrum_warns_when_a_frequency_is_unconverged(record):
    """Campaign t5-s5-validate3: the 12-site Heisenberg chain's T > 0 spectrum (chi_cv 128, 6 sweeps) had every
    correction vector flagged unconverged and was 4-9% of the peak off, with no warning (ground_state_spectrum warned;
    thermal_spectrum did not). It now warns exactly when a frequency is unconverged: forced here with chi_cv 2 and one
    sweep, and absent at exact bond dimension when everything converges."""
    from dmrg_suite import ddmrg
    spec = heis_field(4, h=0.0)
    k, c = D.sine_mode(4, 2)
    ws = np.array([0.5, 1.5])
    seen = {}
    for chi_cv, sweeps in ((2, 1), (64, 8)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = ddmrg.thermal_spectrum(spec, 1.0, ws, 0.3, coeffs=c, chi_thermal=64, chi_cv=chi_cv, dbeta=0.05,
                                       n_sweeps=sweeps)
        warned = any("did not converge" in str(x.message) for x in w)
        seen[chi_cv] = (warned, np.asarray(r["converged"]).tolist())
        assert warned == (not np.all(r["converged"]))
    record("ddmrg_thermal_unconverged_warning", seen={str(a): b for a, b in seen.items()})
    assert seen[2][0]


# ---- tier 1: free-fermion chains of 32 sites ------------------------------------------------------------------
def _gs(spec, chi, symmetry):
    gs, _, _ = run.ground_state(spec, "tenpy", Schedule(chi=[chi] * 12, mixer_sweeps=6, solver_tol=1e-13),
                                symmetry=symmetry)
    return gs


CHAINS = {"xx": (lambda L: X.xx_chain(L, 1.0, 0.0), "U1:Sz"), "tfi": (lambda L: X.tfi_chain(L, 1.0, 1.0), "none")}


@pytest.mark.tier1
@pytest.mark.slow
@pytest.mark.parametrize("which", ["xx", "tfi"])
@pytest.mark.parametrize("method", ["tebd", "tdvp"])
def test_szsz_to_t10_against_free_fermions(which, method, record):
    """<S^z_i(t) S^z_j(0)>, j = 15 (the middle of 32 sites), every i, t = 0 .. 10 (step 0.5), from the DMRG ground
    state at chi 256; TEBD order 4 / two-site TDVP at dt = 0.05, chi 256. Bar 1e-5 (absolute)."""
    L, j = 32, 15
    build, sym = CHAINS[which]
    spec = build(L)
    mj = X.Majorana.from_spec(spec)
    gs = _gs(spec, 256, sym)
    cfg = EV.Evolution(method=method, order=4, nsite=2, dt=0.05, chi=256, cutoff=1e-12)
    ts = [0.5 * k for k in range(21)]
    cor = D.correlator(spec, gs, ts, cfg, j=j, symmetry=sym)
    errs = [float(np.max(np.abs(cor.G[k] - mj.szsz_t(t, j)))) for k, t in enumerate(ts)]
    record("szsz_t10", which=which, method=method, errs=errs, chi=[r["chi"] for r in cor.records],
           trunc=cor.records[-1]["trunc_err"], wall=cor.records[-1]["wall_s"], E0_err=gs.energy - mj.energy())
    assert max(errs) < 1e-5


@pytest.mark.tier1
@pytest.mark.slow
@pytest.mark.parametrize("which", ["xx", "tfi"])
@pytest.mark.parametrize("method", ["tebd", "tdvp"])
def test_thermodynamics_by_purification(which, method, record):
    """Energy and log Z per site at beta = 0.5, 1, 2, 4, 8 on 32 sites (TEBD order 4) or 16 sites (two-site TDVP),
    dtau = 0.0125, chi 256, against the free-fermion result. Bar 1e-6 per site."""
    L = 32 if method == "tebd" else 16
    build, sym = CHAINS[which]
    spec = build(L)
    mj = X.Majorana.from_spec(spec)
    cfg = EV.Evolution(method=method, order=4, nsite=2, dt=0.0125, chi=256, cutoff=1e-12)
    betas = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    th = TH.cool(spec, betas, cfg, symmetry=sym, observables=())
    dE = [abs(E - mj.energy(b)) / L for b, E in zip(th.beta, th.energy)]
    dZ = [abs(z - mj.logZ(b)) / L for b, z in zip(th.beta, th.logZ)]
    record("purification", which=which, method=method, L=L, betas=list(th.beta), dE=dE, dlogZ=dZ,
           chi=[r["chi"] for r in th.records], trunc=th.records[-1]["trunc_err"])
    assert max(dE) < 1e-6 and max(dZ) < 1e-6


@pytest.mark.tier1
@pytest.mark.slow
@pytest.mark.parametrize("n", [4, 8, 12])
def test_szz_k_omega_from_real_time(n, record):
    """S^zz(k, omega) of the XX chain (32 sites, k = pi n / 33) from <A_k(t) A_k> to t = 20 (TEBD order 4, dt 0.05,
    chi 256), Gaussian window sigma_t = 5 (resolution 0.2), against the free-fermion spectrum broadened alike.
    Bar 1e-4 absolute; the sum rule of the spectrum is recorded."""
    L = 32
    spec = X.xx_chain(L)
    mj = X.Majorana.from_spec(spec)
    gs = _gs(spec, 256, "U1:Sz")
    k, c = D.sine_mode(L, n)
    ts = [0.1 * m for m in range(201)]
    cfg = EV.Evolution(method="tebd", order=4, dt=0.05, chi=256, cutoff=1e-12)
    cor = D.correlator(spec, gs, ts, cfg, coeffs=c)
    ws = np.linspace(-1.0, 3.0, 81)
    S = D.spectrum_from_time(cor.t, cor.G[:, 0], ws, sigma_t=5.0)
    ref = mj.szsz_spectrum(ws, c, sigma=0.2)
    err = float(np.max(np.abs(S - ref)))
    sr = D.sum_rule(ws, S, cor.G[0, 0].real)
    record("szz_k_omega_time", n=n, k=k, err=err, peak=float(np.max(ref)), coverage=sr["coverage"])
    assert err < 1e-4


@pytest.mark.tier1
@pytest.mark.slow
@pytest.mark.parametrize("beta", [math.inf, 2.0])
def test_szz_k_omega_by_correction_vector(beta, record):
    """S^zz(k, omega) of the XX chain by the correction vector (DDMRG_FT_Spin engine): 16 sites at T = 0, 10 sites at
    beta = 2; eta = 0.1, three momenta, 13 frequencies; against the free-fermion Lorentzian. Bar 1e-4 of the peak.
    T = 0 takes the adapter's solver "auto" (variational here): a first validation run used the Krylov solver,
    whose 120-vector local space never converged at chi_cv 128 (9e-4 of the peak at the top momentum). At beta = 2 the
    error is set by DDMRG_FT_Spin's cooling (its <H> is ~1e-4 off; dev probe at the top momentum n = 8, 4 frequencies: 2.9e-5 of the peak)."""
    from dmrg_suite import ddmrg
    L = 16 if math.isinf(beta) else 10
    spec = X.xx_chain(L)
    mj = X.Majorana.from_spec(spec)
    ws = np.linspace(-0.5, 2.5, 13)
    worst = 0.0
    rows = []
    for n in (2, L // 2, L - 2):
        k, c = D.sine_mode(L, n)
        if math.isinf(beta):
            r = ddmrg.ground_state_spectrum(spec, ws, 0.1, c, chi_gs=128, chi_cv=128)
            ref = mj.szsz_spectrum(ws, c, eta=0.1)
        else:
            r = ddmrg.thermal_spectrum(spec, beta, ws, 0.1, coeffs=c, chi_thermal=256, chi_cv=128, dbeta=0.02,
                                       n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
            ref = mj.szsz_spectrum(ws, c, beta, eta=0.1)
        e = float(np.max(np.abs(r["I"] - ref)) / np.max(ref))
        rows.append({"n": n, "k": k, "rel_err": e, "peak": float(np.max(ref)),
                     "converged": bool(np.all(r["converged"])), "chi": int(np.max(r["chi"]))})
        worst = max(worst, e)
    record("szz_k_omega_cv", beta=beta, L=L, solver=r.get("solver", r["meta"].get("solver") if "meta" in r else None),
           rows=rows)
    assert worst < 1e-4


@pytest.mark.tier1
@pytest.mark.slow
def test_ddmrg_ft_neel_64_chain_no_longer_crashes(record):
    """The case DDMRG_FT_Spin 49d795c crashed on: two-site DMRG of the 64-site Heisenberg chain from a
    Neel start at chi 128. On the fixed engine it runs, and its energy agrees with the suite's TeNPy run."""
    from ddmrg_ft import HeisenbergChain, MPS
    from ddmrg_ft.algorithms.dmrg import dmrg_ground_state
    model = HeisenbergChain(L=64)
    vecs = []
    for i, s in enumerate(model.sites):
        d = np.real(np.diag(s.get_dense("Sz")))
        v = np.zeros(s.dim)
        v[int(np.argmin(abs(d - (0.5 if i % 2 == 0 else -0.5))))] = 1.0
        vecs.append(v)
    psi = MPS.from_product_state(model.sites, vecs)
    E, info = dmrg_ground_state(psi, model.H, chi_max=128, n_sweeps=6)
    from dmrg_suite import lattice
    spec = M.j_xxz(lattice.chain(64), (1.0,), 1.0)
    gs = _gs(spec, 128, "U1:Sz")
    record("ddmrg_ft_neel64", E=E, E_tenpy=gs.energy, sweeps=info["sweeps"])
    assert np.isfinite(E) and abs(E - gs.energy) < 1e-6
