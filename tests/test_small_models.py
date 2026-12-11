"""Models of one and two sites: the ``support/1`` answer and the runs agree, and what runs equals exact results.

TeNPy's two-site DMRG asserts that a finite chain has more than 2 sites and iDMRG that the unit cell has at least 2;
block2, ITensorMPS, two-site TDVP and the correction vector fail on a single site. The suite therefore solves a finite
chain of 1 or 2 sites exactly on TeNPy (one two-site block; ``tenpy_backend`` "Short chains") and refuses the rest in
each engine's own check, which the answer asks. Models: a spin 1/2 in a field along z (1 site, U(1)) and in a tilted
field (1 site, no symmetry); the Heisenberg dimer in a field h = 0.2 along z (2 sites, H = J S_0 . S_1 - h (S^z_0 +
S^z_1), E_0 = -3J/4); a spin-1 dimer with single-ion anisotropy and a field (2 sites, S = 1); the open 3-site chain
(control: DMRG as before). For every engine the answer lists for ground_state, spectrum, quench/dynamics and
thermodynamics: a "can" verdict runs and equals dense exact diagonalization (ED) to 1e-9 (levels, gaps, every S^z
sector's levels) or 1e-6 (time evolution, purification, correction vector); a "cannot" verdict is the reason the run
raises before it computes. Infinite chains: a 1-site unit cell is refused with its reason, a 2-site cell is not.
Tier 0 (seconds); the ITensors runs need Julia (marked julia).

Set DMRG_SUITE_RECORDS=<file.jsonl> to append the measured numbers to a file."""
import json
import os
import shutil

import numpy as np
import pytest
import scipy.linalg

sm = pytest.importorskip("spin_model")
from dmrg_suite import ed, evolve, run, spinmodel, thermal  # noqa: E402
from dmrg_suite.backends import Unsupported, available_backends, chi_ramp, get_backend, ichi_ramp, neel  # noqa: E402
from spin_model import examples  # noqa: E402

HAVE_JULIA = bool(os.environ.get("DMRG_SUITE_JULIA") or shutil.which("julia"))
SCH = chi_ramp(16, chi0=4, final_sweeps=2, solver_tol=1e-13)
TOL = 1e-9          # energies, levels, gaps
TOL_EVO = 1e-6      # time evolution, purification, correction vector


@pytest.fixture
def record():
    path = os.environ.get("DMRG_SUITE_RECORDS")

    def rec(row, **kw):
        if path:
            with open(path, "a") as f:
                f.write(json.dumps({"row": row, **kw}, default=lambda x: x.tolist() if hasattr(x, "tolist")
                                   else float(np.real(x))) + "\n")
    return rec


def _doc(name, N, S, terms):
    return {"format": "spin_model/1", "name": name, "energy_unit": "J", "N": N, "S": S, "terms": terms,
            "constant": 0.0}


def _sz(i, c):
    return {"c": c, "ops": [["Sz", i]]}


DOCS = {
    "spin_in_field": _doc("spin_in_field", 1, 0.5, [_sz(0, -0.2)]),
    "spin_in_tilted_field": _doc("spin_in_tilted_field", 1, 0.5, [_sz(0, -0.2), {"c": 0.3, "ops": [["Sx", 0]]}]),
    "dimer_field": _doc("dimer_field", 2, 0.5, [{"exchange": 1.0, "sites": [0, 1]}, _sz(0, -0.2), _sz(1, -0.2)]),
    "spin1_dimer": _doc("spin1_dimer", 2, 1, [{"exchange": 1.0, "sites": [0, 1]}, {"single_ion": 0.4, "sites": [0]},
                                              {"single_ion": 0.4, "sites": [1]}, _sz(0, -0.1), _sz(1, -0.1)]),
    "chain3": _doc("chain3", 3, 0.5, [{"exchange": 1.0, "sites": [0, 1]}, {"exchange": 1.0, "sites": [1, 2]},
                                      _sz(0, -0.2)]),
}
NAMES = list(DOCS)
SMALL = [n for n in NAMES if DOCS[n]["N"] <= 2]


def _setup(name):
    doc = json.loads(json.dumps(DOCS[name]))
    spec = spinmodel.load(doc)
    ans = spinmodel.support_answer(doc)
    sym = "U1:Sz" if "U1:Sz" in spec.symmetry else "none"
    sector = int(round(2 * spec.S)) * (spec.N % 2)       # the lowest |2 S^z| of the model
    return spec, ans, sym, sector


def _d(spec):
    return int(round(2 * spec.S + 1))


def _levels(spec, sym, sector):
    """Every level of the sector (U1:Sz) or of the whole space (none), ascending, by dense ED."""
    H, _ = ed.hamiltonian(spec, sector if sym == "U1:Sz" else None)
    return np.linalg.eigvalsh(H.toarray())


def _raises_reason(fn, reason):
    """The run raises before it computes, with the reason the answer gives."""
    with pytest.raises((Unsupported, ValueError)) as e:
        fn()
    assert reason and (reason in str(e.value) or str(e.value) in reason), (str(e.value), reason)


def _engines(ans, task):
    return ans["tasks"][task]["engines"]


# ---- the answer itself --------------------------------------------------------------------------------------------
@pytest.mark.tier0
@pytest.mark.parametrize("name", NAMES)
def test_ground_state_and_spectrum_answered_by_tenpy(name):
    spec, ans, sym, _ = _setup(name)
    for task, suffix in (("ground_state", ""), ("spectrum", "/excited")):
        t = ans["tasks"][task]
        assert t["can"] and t["engine"] == f"tenpy/{sym}{suffix}", (task, t)
    if spec.N > 1:
        assert _engines(ans, "quench")["tenpy/tdvp"]["can"] and ans["tasks"]["quench"]["engine"] == "tenpy/tdvp"
        return
    # one site: block2 and ITensors refuse (some rows already for the symmetry), as do two-site TDVP and the
    # correction vector; the quench runs on TEBD
    rows = {k: v for k, v in {**_engines(ans, "ground_state"), **_engines(ans, "spectrum")}.items()
            if k.split("/")[0] in ("block2", "itensors")}
    assert rows and not any(v["can"] for v in rows.values()), rows
    assert any("2 or more sites" in v["reason"] for v in rows.values()), rows
    for key in ("tenpy/tdvp", "itensors/tdvp"):
        v = _engines(ans, "quench")[key]
        assert not v["can"] and "2 or more sites" in v["reason"], (key, v)
    assert ans["tasks"]["quench"]["engine"] == "tenpy/tebd"
    v = _engines(ans, "dynamics")["ddmrg"]
    assert not v["can"] and "2 or more sites" in v["reason"]


# ---- ground states ------------------------------------------------------------------------------------------------
@pytest.mark.tier0
@pytest.mark.parametrize("name", NAMES)
def test_ground_state_runs_agree_with_the_answer(name, record):
    spec, ans, _, sector = _setup(name)
    for key, v in _engines(ans, "ground_state").items():
        be, sym = key.split("/")

        def go():
            return run.ground_state(spec, be, SCH, symmetry=sym, sector=sector)[0]
        if not v["can"]:
            _raises_reason(go, v["reason"])
            continue
        if be.startswith("itensors"):
            continue                       # runs in test_itensors_on_small_models (Julia)
        gs = go()
        ref, _ = run.gate_reference(spec, sym, sector)
        record("small_gs", model=name, engine=key, E=gs.energy, E_ed=ref, dE=gs.energy - ref)
        assert abs(gs.energy - ref) <= TOL, (key, gs.energy, ref)
        assert ("exact" in gs.extra) == (be == "tenpy" and spec.N <= 2), (key, gs.extra.get("exact"))


@pytest.mark.tier0
def test_exact_path_state_and_records():
    """The exact path returns what a DMRG run returns: a TeNPy MPS of the spec's N sites (measurements work), one
    sweep record with no discarded weight, the sector of the start state, and refusals of impossible requests."""
    spec, _, _, _ = _setup("dimer_field")
    gs, obs, _ = run.ground_state(spec, "tenpy", SCH, symmetry="U1:Sz", sector=0, measure=("Sz", "SzSz"))
    assert gs.psi.L == 2 and gs.psi.finite and len(gs.sweeps) == 1
    assert gs.sweeps[0]["max_discarded_weight"] == 0.0 and gs.extra["sector_twoSz"] == 0
    assert abs(gs.energy + 0.75) <= TOL                                  # the singlet, -3J/4
    assert np.allclose(obs["Sz"], 0.0, atol=1e-12) and abs(obs["SzSz"][0, 1] + 0.25) <= 1e-12
    gs2, _, _ = run.ground_state(spec, "tenpy", SCH, symmetry="U1:Sz", sector=2)
    assert abs(gs2.energy - (0.25 - 0.2)) <= TOL and gs2.extra["sector_twoSz"] == 2     # triplet m = 1: J/4 - h
    one, _, _, _ = _setup("spin_in_field")
    g = run.ground_state(one, "tenpy", SCH, symmetry="U1:Sz", sector=0)[0]   # 2 S^z = 0 does not exist: the start
    assert g.extra["sector_twoSz"] == -1 and abs(g.energy - 0.1) <= TOL      # state is one step below, as for DMRG
    st = run.excited(one, "tenpy", SCH, symmetry="U1:Sz", sector=1, n_states=2)[0]   # the sector has 1 state: it
    assert len(st) == 1 and st[0].extra["sector_states"] == 1 and abs(st[0].energy + 0.1) <= TOL   # alone returns
    chain3, _, _, _ = _setup("chain3")                                   # 3 sites: DMRG as before
    assert "exact" not in run.ground_state(chain3, "tenpy", SCH, symmetry="U1:Sz", sector=1)[0].extra


# ---- spectra ------------------------------------------------------------------------------------------------------
@pytest.mark.tier0
@pytest.mark.parametrize("name", NAMES)
def test_spectrum_runs_agree_with_the_answer(name, record):
    spec, ans, _, sector = _setup(name)
    for key, v in _engines(ans, "spectrum").items():
        parts = key.split("/")
        if len(parts) != 3:                # the excitation ansatz: infinite MPS only (test_support_answer)
            continue
        be, sym, _ = parts
        # block2's penalty weight must exceed the gap (its docstring); give it one that does
        kw = {"weight": 10.0} if be == "block2" else {}
        if not v["can"]:
            _raises_reason(lambda: run.excited(spec, be, SCH, symmetry=sym, sector=sector, n_states=1, **kw),
                           v["reason"])
            continue
        ref = _levels(spec, sym, sector)
        k = min(2, len(ref))
        E = np.array([g.energy for g in run.excited(spec, be, SCH, symmetry=sym, sector=sector, n_states=k,
                                                    **kw)[0]])
        record("small_spectrum", model=name, engine=key, E=E, E_ed=ref[:k], dE=E - ref[:k])
        assert np.max(np.abs(E - ref[:k])) <= TOL, (key, E, ref[:k])
        if k > 1:
            assert abs((E[1] - E[0]) - (ref[1] - ref[0])) <= TOL


@pytest.mark.tier0
@pytest.mark.parametrize("name", [n for n in SMALL if "U1:Sz" in spinmodel.load(DOCS[n]).symmetry])
def test_every_sector_level_on_tenpy(name, record):
    """Every level of every S^z sector, by TeNPy's excited states, equals ED."""
    spec, _, _, _ = _setup(name)
    top = int(round(2 * spec.S)) * spec.N
    for m in range(-top, top + 1, 2):
        ref = _levels(spec, "U1:Sz", m)
        E = np.array([g.energy for g in run.excited(spec, "tenpy", SCH, symmetry="U1:Sz", sector=m,
                                                    n_states=len(ref))[0]])
        record("small_sector_levels", model=name, twoSz=m, E=E, E_ed=ref)
        assert np.max(np.abs(E - ref)) <= TOL, (m, E, ref)


def _brute_sector(S_list, twoSz=None):
    """States with 2 S^z_total = twoSz (None: all), counted over every product state."""
    import itertools
    vals = [[int(round(2 * S)) - 2 * k for k in range(int(round(2 * S)) + 1)] for S in S_list]
    return sum(1 for c in itertools.product(*vals) if twoSz is None or sum(c) == twoSz)


@pytest.mark.tier0
def test_sector_states_counts():
    """``model.sector_states`` equals a count over every product state (uniform and mixed spins); its SU(2)
    multiplets fill the space: sum over S of (2S + 1) x multiplets(S) = the dimension."""
    from dmrg_suite.model import sector_states
    for S_list in ([0.5] * 3, [0.5] * 6, [1.0] * 4, [0.5, 1.0, 1.5, 2.0], [2.0, 2.0, 0.5]):
        tot = int(round(2 * sum(S_list)))
        assert sector_states(S_list) == _brute_sector(S_list)
        for m in range(-tot - 2, tot + 3):
            assert sector_states(S_list, m) == _brute_sector(S_list, m), (S_list, m)
        assert sum((m + 1) * sector_states(S_list, m, multiplets=True) for m in range(tot % 2, tot + 1, 2)) \
            == _brute_sector(S_list), S_list
    assert [sector_states([0.5] * 4, m, multiplets=True) for m in (0, 2, 4)] == [2, 3, 1]
    assert sector_states([0.5] * 3, 3, multiplets=True) == 1 and sector_states([0.5] * 3, 1, multiplets=True) == 2


XY_TRIANGLE = _doc("xy_triangle", 3, 0.5, [{"exchange": [1.0, 1.0, 0.0], "sites": [0, 1]},
                                         {"exchange": [1.0, 1.0, 0.0], "sites": [1, 2]},
                                         {"exchange": [1.0, 1.0, 0.0], "sites": [0, 2]}])
HEIS_TRIANGLE = _doc("heisenberg_triangle", 3, 0.5, [{"exchange": 1.0, "sites": [0, 1]},
                                                     {"exchange": 1.0, "sites": [1, 2]},
                                                     {"exchange": 1.0, "sites": [0, 2]}])


@pytest.mark.tier0
def test_excited_states_beyond_the_sector(record):
    """Asked for more levels than a sector has, ``run.excited`` returns every state of the sector (as spin_model's
    ED returns at most a sector's levels), each with ``extra["sector_states"]``. Before: the 2-site exact path raised
    ValueError (the dimer in a field, 2 S^z = 2, has one state: a caller asking 2 levels per sector met it); TeNPy DMRG
    on 3 sites returned the sector's one state twice, the second time (overlap 1) at the energy -shift (1.0 for the
    XY triangle, whose 2 S^z = 3 level is 0); block2 returned an earlier state again, uncertified, with a warning."""
    import warnings
    dimer = spinmodel.load(json.loads(json.dumps(DOCS["dimer_field"])))
    st = run.excited(dimer, "tenpy", SCH, symmetry="U1:Sz", sector=2, n_states=2)[0]
    assert len(st) == 1 and st[0].extra["sector_states"] == 1 and abs(st[0].energy - (0.25 - 0.2)) <= TOL
    tri = spinmodel.load(json.loads(json.dumps(XY_TRIANGLE)))
    st = run.excited(tri, "tenpy", SCH, symmetry="U1:Sz", sector=3, n_states=2)[0]
    record("beyond_sector", model="xy_triangle", engine="tenpy", twoSz=3, E=[g.energy for g in st])
    assert len(st) == 1 and st[0].extra["sector_states"] == 1 and abs(st[0].energy) <= TOL
    ref = _levels(tri, "U1:Sz", 1)                                       # 3 states
    st = run.excited(tri, "tenpy", SCH, symmetry="U1:Sz", sector=1, n_states=5)[0]
    E = np.array([g.energy for g in st])
    assert len(st) == 3 and all(g.extra["sector_states"] == 3 for g in st), [g.extra for g in st]
    assert np.max(np.abs(E - ref)) <= TOL, (E, ref)
    st = run.excited(tri, "tenpy", SCH, symmetry="U1:Sz", sector=1, n_states=3)[0]   # n_states = the sector: as
    assert len(st) == 3 and not any("sector_states" in g.extra for g in st)          # before, no record
    if "block2" not in available_backends():
        return
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)                   # no uncertified state any more
        st = run.excited(tri, "block2", SCH, symmetry="U1:Sz", sector=3, n_states=2)[0]
        assert len(st) == 1 and st[0].extra["sector_states"] == 1 and abs(st[0].energy) <= TOL
        heis = spinmodel.load(json.loads(json.dumps(HEIS_TRIANGLE)))
        st = run.excited(heis, "block2", SCH, symmetry="SU2", sector=3, n_states=2)[0]   # one S = 3/2 multiplet
        assert len(st) == 1 and st[0].extra["sector_states"] == 1 and abs(st[0].energy - 0.75) <= TOL
    record("beyond_sector", model="heisenberg_triangle", engine="block2/SU2", twoS=3, E=[g.energy for g in st])


# ---- time evolution, thermodynamics, correction vector ------------------------------------------------------------
def _start(spec, sector):
    """The Neel product state of ``sector`` as S^z values (given to evolve as a list, for every backend)."""
    return [float(z) for z in neel(spec, sector)]


def _exact_sz(spec, sector, t):
    """<S^z_i(t)> from ``_start(spec, sector)``, by dense ED of the whole space."""
    d, S = _d(spec), spec.S
    H, states = ed.hamiltonian(spec, None)
    code = sum(int(round(S - z)) * d ** s for s, z in enumerate(_start(spec, sector)))
    psi = np.zeros(len(states), dtype=complex)
    psi[code] = 1.0
    psi = scipy.linalg.expm(-1j * t * H.toarray()) @ psi
    z = np.stack([S - (states // d ** s) % d for s in range(spec.N)])
    return z @ np.abs(psi) ** 2


@pytest.mark.tier0
@pytest.mark.parametrize("name", NAMES)
def test_time_evolution_runs_agree_with_the_answer(name, record):
    spec, ans, sym, sector = _setup(name)
    t = 0.2
    for key, v in _engines(ans, "quench").items():
        be, method = key.split("/")
        cfg = evolve.Evolution(method=method, dt=0.01, chi=16, order=4, nsite=2)

        def go():
            return evolve.evolve(spec, _start(spec, sector), [0.0, t], cfg, backend=be, symmetry=sym, sector=sector)
        if not v["can"]:
            _raises_reason(go, v["reason"])
            continue
        if be.startswith("itensors"):
            continue                       # runs in test_itensors_on_small_models (Julia)
        sz = np.asarray(go().records[-1]["Sz"], dtype=float)
        ref = _exact_sz(spec, sector, t)
        record("small_quench", model=name, engine=key, Sz=sz, Sz_ed=ref, err=np.max(np.abs(sz - ref)))
        assert np.max(np.abs(sz - ref)) <= TOL_EVO, (key, sz, ref)
    assert _engines(ans, "dynamics")["tenpy/tdvp"] == _engines(ans, "quench")["tenpy/tdvp"]


@pytest.mark.tier0
@pytest.mark.parametrize("name", NAMES)
def test_thermodynamics_runs_agree_with_the_answer(name, record):
    spec, ans, sym, _ = _setup(name)
    beta = 0.5
    w = np.linalg.eigvalsh(ed.hamiltonian(spec, None)[0].toarray())
    p = np.exp(-beta * (w - w.min()))
    E_ref = float(np.sum(w * p) / np.sum(p))
    eng = _engines(ans, "thermodynamics")
    assert eng["tenpy/purification"]["can"] and eng["tenpy/metts"]["can"]
    th = thermal.cool(spec, [0.0, beta], symmetry=sym)
    record("small_purification", model=name, E=th.energy[-1], E_ed=E_ref, dE=th.energy[-1] - E_ref)
    assert abs(th.energy[-1] - E_ref) <= TOL_EVO, (th.energy[-1], E_ref)
    m = thermal.metts(spec, beta, 4, burn_in=1)
    assert np.isfinite(m["mean"]["energy"])


@pytest.mark.tier0
@pytest.mark.parametrize("name", NAMES)
def test_correction_vector_agrees_with_the_answer(name, record):
    pytest.importorskip("ddmrg_ft")
    from dmrg_suite import ddmrg
    spec, ans, sym, sector = _setup(name)
    v = _engines(ans, "dynamics")["ddmrg"]
    coeffs = [(-1.0) ** j for j in range(spec.N)]
    omegas, eta = [0.5, 1.0, 1.5], 0.1

    def go():
        return ddmrg.ground_state_spectrum(spec, omegas, eta, coeffs, symmetry=sym, chi_gs=16, gs_sweeps=6,
                                           chi_cv=16, n_sweeps=6)
    if not v["can"]:
        _raises_reason(go, v["reason"])
        return
    if sym != "U1:Sz":
        return
    out = go()
    # exact: -(1/pi) Im sum_n |<n|A|0>|^2 / (omega + i eta - (E_n - E_0)) in the start state's sector
    d, S = _d(spec), spec.S
    H, states = ed.hamiltonian(spec, sector)
    E, V = np.linalg.eigh(H.toarray())
    a = sum(c * (S - (states // d ** j) % d) for j, c in enumerate(coeffs))
    amp = np.abs(V.conj().T @ (a * V[:, 0])) ** 2
    ref = np.array([-np.imag(np.sum(amp / (w + 1j * eta - (E - E[0])))) / np.pi for w in omegas])
    record("small_correction_vector", model=name, I=out["I"], I_ed=ref, E0=out["E0"], E0_ed=E[0])
    assert abs(out["E0"] - E[0]) <= 1e-8
    assert np.max(np.abs(out["I"] - ref)) <= TOL_EVO * np.max(np.abs(ref)), (out["I"], ref)


# ---- infinite chains ----------------------------------------------------------------------------------------------
@pytest.mark.tier0
def test_one_site_unit_cell_refused_two_site_cell_runs():
    doc = examples.document("xxz_chain")
    one = spinmodel.load(doc, {"L": [1], "bc": "infinite"})
    ans = spinmodel.support_answer(doc, {"L": [1], "bc": "infinite"})
    assert one.N == 1 and not ans["tasks"]["ground_state"]["can"] and not ans["tasks"]["spectrum"]["can"]
    for key, v in _engines(ans, "ground_state").items():
        be, _, sym = key.partition("/")
        if be == "tenpy":
            assert "unit cell of 2 or more sites" in v["reason"]
            _raises_reason(lambda: run.ground_state(one, "tenpy", ichi_ramp([8], final_sweeps=2), symmetry=sym),
                           v["reason"])
    assert "unit cell of 2 or more sites" in _engines(ans, "spectrum")["tenpy/excitation-ansatz"]["reason"]
    two = spinmodel.support_answer(doc, {"L": [2], "bc": "infinite"})
    assert two["tasks"]["ground_state"]["can"] and two["tasks"]["spectrum"]["can"]
    get_backend("tenpy").check(spinmodel.load(doc, {"L": [2], "bc": "infinite"}), "U1:Sz")


# ---- ITensors (Julia) ---------------------------------------------------------------------------------------------
@pytest.mark.julia
@pytest.mark.itensors
@pytest.mark.skipif(not HAVE_JULIA, reason="no julia (set DMRG_SUITE_JULIA)")
@pytest.mark.parametrize("name", ["dimer_field", "chain3"])
def test_itensors_on_small_models(name, record):
    """The ITensors rows the answer claims on two and three sites: ground states equal ED, real-time TDVP equals the
    exact evolution."""
    spec, ans, _, sector = _setup(name)
    for key, v in _engines(ans, "ground_state").items():
        be, sym = key.split("/")
        if be != "itensors":
            continue
        assert v["can"], (key, v)
        gs = run.ground_state(spec, "itensors", SCH, symmetry=sym, sector=sector)[0]
        ref, _ = run.gate_reference(spec, sym, sector)
        record("small_gs_itensors", model=name, engine=key, E=gs.energy, E_ed=ref, dE=gs.energy - ref)
        assert abs(gs.energy - ref) <= TOL, (key, gs.energy, ref)
    assert _engines(ans, "quench")["itensors/tdvp"]["can"]
    sym = "U1:Sz" if "U1:Sz" in spec.symmetry else "none"
    tr = evolve.evolve(spec, _start(spec, sector), [0.0, 0.2], evolve.Evolution(method="tdvp", dt=0.01, chi=16),
                       backend="itensors", symmetry=sym, sector=sector)
    sz = np.asarray(tr.records[-1]["Sz"], dtype=float)
    ref = _exact_sz(spec, sector, 0.2)
    record("small_quench_itensors", model=name, Sz=sz, Sz_ed=ref, err=np.max(np.abs(sz - ref)))
    assert np.max(np.abs(sz - ref)) <= TOL_EVO, (sz, ref)
