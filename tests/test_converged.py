"""Chi stages, the variance of the kept state and random U(1) starts on ITensors.

Tier 0: the stage rules (``backends.stage_bounds``, ``mixer_on``, ``stage_converged``, ``Schedule.check_stages``),
the records of runs without the new options (unchanged), and on block2: the variance of the kept state at each chi
stage against |H psi|^2 - <H>^2 with H|psi> fitted at the full bond dimension (16 sites, chi 8, 32 and 256), the
stop rule (stages end early, entries skipped, the truncation analysis follows the entries), the measurement not
changing the run, and TeNPy's refusal. ITensors rows (CPU; GPU with ``DMRG_SUITE_GPU=1``): random starts with U(1),
the stop rule and the variance per stage, and local-solver options with chi stages.
"""
import os
import shutil

import numpy as np
import pytest

from dmrg_suite import ed, lattice as L, model as M, run, truncation
from dmrg_suite.backends import (Schedule, Unsupported, mixer_on, stage_bounds, stage_converged)
from dmrg_suite.model import ModelSpec, canonical_terms

HAVE_JULIA = bool(os.environ.get("DMRG_SUITE_JULIA") or shutil.which("julia"))
HAVE_GPU = os.environ.get("DMRG_SUITE_GPU") == "1"
needs_julia = pytest.mark.skipif(not HAVE_JULIA, reason="no julia (set DMRG_SUITE_JULIA)")
needs_gpu = pytest.mark.skipif(not (HAVE_JULIA and HAVE_GPU), reason="no GPU (set DMRG_SUITE_GPU=1 on a GPU node)")
JULIA_DEVICES = [pytest.param("itensors", marks=[pytest.mark.julia, needs_julia]),
                 pytest.param("itensors-gpu", marks=[pytest.mark.julia, pytest.mark.gpu, needs_gpu])]


def ring16():
    """16-site ring, XXZ on first- and third-neighbour bonds, a field on every site (no symmetry beyond U(1))."""
    N = 16
    terms = (M.xxz_terms([(i, (i + 1) % N) for i in range(N)], 2.0, 2.2664)
             + M.xxz_terms([(i, (i + 3) % N) for i in range(N)], 2.0, 2.2664)
             + [(complex(0.3 * (i % 4)), (("Sz", i),)) for i in range(N)])
    return ModelSpec(N=N, terms=terms, symmetry=["U1:Sz"], name="ring16_nn3_field")


def chain(N=12, Delta=1.0):
    return M.j_xxz(L.chain(N), (1.0,), Delta)


def ed_energy(spec, twoSz):
    return float(ed.ground_state(spec, twoSz=twoSz)[0])


# ---- the stage rules ----------------------------------------------------------------------------------------------
@pytest.mark.tier0
def test_stage_bounds_mixer_and_stop_rule():
    assert stage_bounds([8, 8, 8, 16, 16, 32]) == [(0, 3), (3, 5), (5, 6)]
    assert stage_bounds([8]) == [(0, 1)]
    sch = Schedule(chi=[8] * 3 + [16] * 3, mixer_sweeps=2, stage_mixer_sweeps=1)
    on = [mixer_on(sch, k, a) for a, b in stage_bounds(sch.chi) for k in range(a, b)]
    assert on == [True, True, False, True, False, False]
    plain = Schedule(chi=[8] * 3 + [16] * 3, mixer_sweeps=2)
    assert [mixer_on(plain, k, a) for a, b in stage_bounds(plain.chi) for k in range(a, b)] == [k < 2 for k in range(6)]
    assert stage_converged([-1.0, -1.5, -1.5000004, -1.5000006], 1e-6)
    assert not stage_converged([-1.0, -1.5, -1.5000004], 1e-6)          # the change before is large
    assert not stage_converged([-1.5, -1.5000004], 1e-6)                # two changes needed
    assert not stage_converged([-1.5, -1.5, -1.5], 0.0)                 # 0 = off


@pytest.mark.tier0
def test_schedule_records_unchanged_without_stage_options():
    old_keys = {"chi", "mixer", "mixer_sweeps", "cutoff", "solver_tol", "init", "seed", "stop_after_s", "check_every",
                "E_tol", "S_tol", "degeneracy_tol", "raw_options"}
    assert set(Schedule(chi=[4]).to_dict()) == old_keys
    d = Schedule(chi=[4] * 5, stage_E_tol=1e-6, stage_mixer_sweeps=2).to_dict()
    assert d["stage_E_tol"] == 1e-6 and d["stage_mixer_sweeps"] == 2
    assert Schedule(**d) == Schedule(chi=[4] * 5, stage_E_tol=1e-6, stage_mixer_sweeps=2)
    assert not Schedule(chi=[4]).staged() and Schedule(chi=[4] * 3, stage_mixer_sweeps=1).staged()


@pytest.mark.tier0
def test_check_stages_refuses_unusable_settings():
    with pytest.raises(ValueError, match="needs at least 3"):
        Schedule(chi=[8] * 4, stage_E_tol=1e-6, stage_mixer_sweeps=2).check_stages()
    with pytest.raises(ValueError):
        Schedule(chi=[8] * 4, stage_E_tol=-1.0).check_stages()
    Schedule(chi=[8] * 5, stage_E_tol=1e-6, stage_mixer_sweeps=2).check_stages()


# ---- block2 -------------------------------------------------------------------------------------------------------
def _block2_h_psi(psi, spec, sector, scratch):
    """<H> (without the constant), <H^2> as |H psi|^2 with H|psi> fitted at bond dimension 256 (exact for 16 sites),
    and the norm of a kept block2 state, in a driver of its own on a copy of the state."""
    from pyblock2.driver.core import DMRGDriver, MPOAlgorithmTypes, SymmetryTypes
    from dmrg_suite.backends.block2_backend import LETTER, blas_for_block2, openmp_restored
    shutil.copytree(psi.path, scratch, dirs_exist_ok=True)
    terms, _ = canonical_terms(spec)
    with openmp_restored(), blas_for_block2():
        drv = DMRGDriver(scratch=str(scratch), symm_type=SymmetryTypes.SGB, n_threads=1, stack_mem=2 * 1024 ** 3)
        drv.initialize_system(n_sites=spec.N, heis_twos=1, heis_twosz=sector)
        b = drv.expr_builder()
        for c, ops in terms:
            b.add_term("".join(LETTER[o] for o, _ in ops), [s for _, s in ops], float(np.real(c)))
        mpo = drv.get_mpo(b.finalize(adjust_order=True, fermionic_ops=""), algo_type=MPOAlgorithmTypes.FastBipartite,
                          iprint=0)
        ket = drv.load_mps(psi.tag)
        impo = drv.get_identity_mpo()
        nn = float(np.real(drv.expectation(ket, impo, ket)))
        e = float(np.real(drv.expectation(ket, mpo, ket))) / nn
        bra = drv.get_random_mps(tag="BRA", bond_dim=256, nroots=1)
        drv.multiply(bra, mpo, ket, n_sweeps=20, tol=1e-12, bond_dims=[256], bra_bond_dims=[256], cutoff=0)
        hh = float(np.real(drv.expectation(bra, impo, bra))) / nn
    return e, hh, nn


@pytest.mark.tier0
@pytest.mark.parametrize("chi", [8, 32, 256])
def test_block2_variance_equals_h_psi_norm(chi, tmp_path):
    spec = ring16()
    sch = Schedule(chi=[chi] * 8, mixer=1e-4, mixer_sweeps=4, seed=1, init="random")
    gs, obs, _ = run.ground_state(spec, "block2", sch, sector=0, measure=("variance",), keep_state=True, threads=1)
    try:
        e, hh, nn = _block2_h_psi(gs.psi, spec, 0, tmp_path / "b2")
    finally:
        gs.psi.discard()
    row = gs.extra["stages"][-1]
    const = float(np.real(canonical_terms(spec)[1]))
    var_fit = hh - e * e
    assert abs(row["E"] - (e + const)) < 1e-10 * max(1.0, abs(e))
    assert abs(row["variance"] - var_fit) <= 1e-8 * max(1.0, abs(e) ** 2), (row["variance"], var_fit)
    assert obs["variance"] == row["variance"] and abs(row["norm"] - 1.0) < 1e-10
    if chi == 256:      # the full bond dimension of 16 sites: an eigenstate
        assert abs(row["variance"]) < 1e-9
        assert abs(row["E"] - ed_energy(spec, 0)) < 1e-9
    else:
        assert row["variance"] > 1e-6


@pytest.mark.tier0
def test_block2_stage_stop_and_entries():
    spec = chain(12)
    E_ed = ed_energy(spec, 0)
    chis = [8, 16, 32]
    sch = Schedule(chi=[c for c in chis for _ in range(14)], mixer=1e-4, stage_mixer_sweeps=2, stage_E_tol=1e-8,
                   seed=3, init="random", solver_tol=1e-12)
    gs, _, _ = run.ground_state(spec, "block2", sch, sector=0, threads=1)
    rows = gs.extra["stages"]
    assert [r["chi"] for r in rows] == chis and [r["first_entry"] for r in rows] == [1, 15, 29]
    for r in rows:
        assert r["stop"] == "E_tol" and 5 <= r["n_sweeps"] < 14 and r["max_sweeps"] == 14
        assert all(abs(d) <= 1e-8 for d in r["dE"][-2:]) and len(r["dE"]) == r["n_sweeps"] - 3
    entries = [s["entry"] for s in gs.sweeps]
    assert [s["sweep"] for s in gs.sweeps] == list(range(1, len(gs.sweeps) + 1))
    assert entries[rows[0]["n_sweeps"]] == 15                       # the rest of stage 1 was skipped
    assert [s["mixer"] for s in gs.sweeps[:3]] == [True, True, False]
    assert all(s["chi"] <= sch.chi[s["entry"] - 1] for s in gs.sweeps)
    assert abs(gs.energy - E_ed) < 1e-5
    # the truncation analysis reads each sweep's stage from its entry
    tr = truncation.analyse(gs, n_fit=3)
    assert [p["chi"] for p in tr["stages"]] == chis and [p["n_sweeps"] for p in tr["stages"]] == [r["n_sweeps"]
                                                                                                   for r in rows]
    assert not any(p["mixer"] for p in tr["stages"])
    # a stage that cannot meet the rule runs all its sweeps
    sch = Schedule(chi=[8] * 3, mixer=1e-4, stage_E_tol=1e-15, seed=3, init="random")
    gs, _, _ = run.ground_state(spec, "block2", sch, sector=0, threads=1)
    assert gs.extra["stages"][0]["stop"] == "max_sweeps" and len(gs.sweeps) == 3


@pytest.mark.tier0
def test_block2_records_unchanged_and_variance_does_not_change_the_run():
    spec = chain(12, Delta=0.8)
    sch = Schedule(chi=[8, 8, 16, 16, 16], mixer=1e-4, mixer_sweeps=2, seed=5, init="random")
    a, _, _ = run.ground_state(spec, "block2", sch, sector=2, threads=1)
    assert "stages" not in a.extra and len(a.sweeps) == 5
    assert all(list(s) == ["sweep", "energy", "max_discarded_weight", "chi", "wall_s"] for s in a.sweeps)
    assert "stage_E_tol" not in a.extra["schedule"]
    b, obs, _ = run.ground_state(spec, "block2", sch, sector=2, measure=("variance",), threads=1)
    assert [s["energy"] for s in b.sweeps] == [s["energy"] for s in a.sweeps]          # bit for bit
    assert [s["max_discarded_weight"] for s in b.sweeps] == [s["max_discarded_weight"] for s in a.sweeps]
    assert [r["chi"] for r in b.extra["stages"]] == [8, 16] and obs["variance"] == b.extra["stages"][-1]["variance"]
    assert all(r["stop"] == "max_sweeps" for r in b.extra["stages"])


@pytest.mark.tier0
def test_block2_measure_without_variance_run_and_other_observables():
    spec = chain(8)
    gs, _, _ = run.ground_state(spec, "block2", Schedule(chi=[8] * 3), sector=0, threads=1)
    from dmrg_suite.backends import get_backend
    be = get_backend("block2")
    with pytest.raises(ValueError, match="during the run"):
        be.measure(gs, ["variance"])
    with pytest.raises(Unsupported):
        be.measure(gs, ["Sz"])


@pytest.mark.tier0
@pytest.mark.engines("tenpy")      # BackendNotInstalled is an Unsupported: without TeNPy it would meet the match below
def test_tenpy_refuses_stage_options():
    spec = chain(8)
    for sch in (Schedule(chi=[8] * 5, stage_E_tol=1e-8), Schedule(chi=[8] * 5, stage_mixer_sweeps=1)):
        with pytest.raises(Unsupported, match="chi-stage"):
            run.ground_state(spec, "tenpy", sch)


# ---- ITensors ----------------------------------------------------------------------------------------------------
@pytest.mark.tier0
@pytest.mark.parametrize("backend", JULIA_DEVICES)
def test_itensors_random_start_with_u1(backend):
    spec = M.j_xxz(L.chain(10), (1.0,), 0.5)
    E_ed = ed_energy(spec, 2)
    first, final = {}, {}
    for seed in (1, 2, 1):      # a first sweep at chi 4 keeps a trace of the start
        sch = Schedule(chi=[4] + [32] * 6, mixer=1e-4, mixer_sweeps=2, init="random", seed=seed, solver_tol=1e-12)
        gs, obs, _ = run.ground_state(spec, backend, sch, symmetry="U1:Sz", sector=2, measure=["Sz"])
        assert abs(gs.energy - E_ed) < 1e-9
        assert abs(float(np.sum(obs["Sz"])) - 1.0) < 1e-10        # 2 S^z = 2 kept
        first.setdefault(seed, []).append(gs.sweeps[0]["energy"])
        final[seed] = gs.energy
    assert abs(first[1][0] - first[1][1]) < 1e-12                    # the same seed, the same start
    assert abs(first[1][0] - first[2][0]) > 1e-9                     # another seed, another random start


@pytest.mark.tier0
@pytest.mark.parametrize("backend", JULIA_DEVICES)
def test_itensors_stage_stop_and_variance(backend):
    spec = chain(12)
    E_ed = ed_energy(spec, 0)
    chis = [8, 16, 32]
    sch = Schedule(chi=[c for c in chis for _ in range(14)], mixer=1e-4, stage_mixer_sweeps=2, stage_E_tol=1e-8,
                   seed=3, init="random", solver_tol=1e-12)
    gs, obs, _ = run.ground_state(spec, backend, sch, symmetry="U1:Sz", sector=0, measure=("variance",))
    rows = gs.extra["stages"]
    assert [r["chi"] for r in rows] == chis
    for r in rows:
        assert r["stop"] == "E_tol" and r["n_sweeps"] < 14 and all(abs(d) <= 1e-8 for d in r["dE"][-2:])
        assert r["variance"] >= -1e-10
    assert [s["entry"] for s in gs.sweeps][rows[0]["n_sweeps"]] == 15
    assert [s["sweep"] for s in gs.sweeps] == list(range(1, len(gs.sweeps) + 1))
    assert abs(rows[-1]["E"] - gs.energy) < 1e-12 and abs(gs.energy - E_ed) < 1e-5
    # the last row's variance is the final state's: the Julia measure verb on the kept state agrees
    st = gs.psi
    direct = st.session.call({"verb": "measure", "state": st.id, "observables": ["variance"]})["observables"]
    assert abs(obs["variance"] - float(direct["variance"])) < 1e-10
    assert rows[0]["variance"] > rows[-1]["variance"]
    # raw options that set the sweeps cannot go with chi stages; local-solver options can
    bad = Schedule(chi=[8] * 5, stage_E_tol=1e-8, raw_options={"maxdim": [8] * 5})
    with pytest.raises(Unsupported, match="set"):
        run.ground_state(spec, backend, bad, symmetry="U1:Sz", sector=0)


@pytest.mark.tier0
@pytest.mark.parametrize("backend", JULIA_DEVICES)
def test_itensors_stages_with_local_solver_options(backend):
    spec = M.j_xxz(L.chain(12), (1.0, 0.4), 1.0)                      # frustrated J1-J2 chain
    E_ed = ed_energy(spec, 0)
    raw = {"eigsolve_krylovdim": 10, "eigsolve_maxiter": 2}
    first = set()
    for seed in (1, 2):
        sch = Schedule(chi=[c for c in (8, 16, 64) for _ in range(14)], mixer=1e-4, stage_mixer_sweeps=2,
                       stage_E_tol=1e-7, init="random", seed=seed, solver_tol=1e-10, cutoff=1e-12, raw_options=raw)
        gs, _, rec = run.ground_state(spec, backend, sch, symmetry="U1:Sz", sector=0, measure=("variance",))
        assert rec["schedule"]["raw_options"] == raw
        assert [r["chi"] for r in gs.extra["stages"]] == [8, 16, 64]
        assert E_ed - 1e-10 <= gs.energy < E_ed + 1e-5, (seed, gs.energy - E_ed)   # chi 64 holds 12 sites exactly
        first.add(gs.sweeps[0]["energy"])
    assert len(first) == 2                                             # two different random starts
