"""iDMRG of infinite MPS on the ITensors route (``dmrg_suite.infinite_gpu``), on the CPU and on an NVIDIA GPU.

Before this route existed, an infinite spec on the ITensors backends was refused ("finite MPS only (infinite MPS run on
tenpy)"), so iDMRG ran on CPUs only. The rows here hold the route to TeNPy's iDMRG at the same bond dimension:
- tier 0 (no Julia): the block format that carries TeNPy's MPO and iMPS to Julia and back is lossless;
- tier 1 (Julia): the Heisenberg chain (energy to 1e-8 per site of TeNPy's at the same chi, entropy to 1e-6, overlap
  per cell 1 - 1e-6, and the Bethe ansatz value), the toric code on a cylinder in a small field (four sectors: loops
  equal to the label, energies to 1e-8 of TeNPy's), a complex model from a complex warm start (a TeNPy state at a
  smaller chi), converged states kept by a warm start at their own chi (fixed-point start environments, as TeNPy's),
  the mixer, a checkpoint resumed, and the TeNPy route unchanged (``anyons.solve`` default engine).
GPU rows (``itensors-gpu``) need ``DMRG_SUITE_GPU=1`` on a GPU node; run with ``-rs`` and check that nothing skipped.
"""
import math
import os
import shutil

import numpy as np
import pytest

from dmrg_suite import anyons, infinite_gpu, model as M, run
from dmrg_suite.backends import Schedule

HAVE_JULIA = bool(os.environ.get("DMRG_SUITE_JULIA") or shutil.which("julia"))
HAVE_GPU = os.environ.get("DMRG_SUITE_GPU") == "1"
needs_julia = pytest.mark.skipif(not HAVE_JULIA, reason="no julia (set DMRG_SUITE_JULIA)")
needs_gpu = pytest.mark.skipif(not (HAVE_JULIA and HAVE_GPU), reason="no GPU (set DMRG_SUITE_GPU=1 on a GPU node)")
DEVICES = [pytest.param("cpu", marks=[pytest.mark.julia, needs_julia]),
           pytest.param("gpu", marks=[pytest.mark.julia, pytest.mark.gpu, needs_gpu])]
BETHE = 0.25 - math.log(2)          # Heisenberg chain, energy per site


def tenpy_gs(spec, sch, psi0=None, symmetry="U1:Sz"):
    gs, _, _ = run.ground_state(spec, "tenpy", sch, symmetry=symmetry, psi0=psi0)
    return gs


def overlap_per_cell(a, b):
    return float(abs(a.overlap(b, understood_infinite=True)))


# ---- tier 0 ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("complex_state", [False, True])
def test_block_format_roundtrip(tmp_path, complex_state):
    """TeNPy MPO and iMPS -> problem file -> TeNPy iMPS again: every block, charge and Schmidt value back."""
    from dmrg_suite.backends.tenpy_backend import TenpyBackend
    spec = M.xxz_chain_infinite(cell=4, Jz=0.7)
    gs = tenpy_gs(spec, Schedule(chi=[16] * 6))
    psi = anyons._complex(gs.psi) if complex_state else gs.psi
    Mo, _ = TenpyBackend().build(spec, "U1:Sz")
    infinite_gpu.write_problem(tmp_path / "p.h5", Mo, psi)
    back = infinite_gpu.read_imps(tmp_path / "p.h5", Mo.lat.mps_sites())
    assert back.L == psi.L and list(back.chi) == list(psi.chi)
    for i in range(psi.L):
        assert np.allclose(back.get_SL(i), psi.get_SL(i), atol=0, rtol=1e-15)
        d = back.get_B(i, "B") - psi.get_B(i, "B")
        assert d.norm() < 1e-14
    assert abs(overlap_per_cell(back, psi) - 1) < 1e-12


def test_mpo_bonds_bunched(tmp_path):
    """Regression (a width-6 chi-512 sweep took 550 s on a 40 GB slice of an H100, 5 times TeNPy's
    on 4 CPU cores): TeNPy's MPO legs have one block per entry (width 6: 32-41 blocks for 3 charges), and the GPU pays per
    block. The problem file now carries every MPO bond sorted by charge with one block per charge, and it is
    the same operator: each W equals TeNPy's with its two bonds permuted, the identities sit where IdL and IdR say,
    and the file holds exactly these tensors."""
    import h5py
    from dmrg_suite.backends.tenpy_backend import TenpyBackend
    spec = M.bfg_cylinder(2, 2, J=1.0, Delta=4.0)
    Mo, _ = TenpyBackend().build(spec, "U1:Sz")
    H, L = Mo.H_MPO, Mo.H_MPO.L
    def ncharges(leg):
        return len(set(leg.to_qflat()[:, 0].tolist()))
    assert any(H.get_W(b).get_leg("wL").block_number > ncharges(H.get_W(b).get_leg("wL")) for b in range(L))
    Ws, idl, idr, perms = infinite_gpu.bunched_mpo(H)
    order = ["wL", "wR", "p", "p*"]
    for b in range(L):
        leg = Ws[b].get_leg("wL")
        assert leg.block_number == ncharges(leg) and leg.is_bunched()
        old = H.get_W(b).copy().itranspose(order).to_ndarray()
        new = Ws[b].copy().itranspose(order).to_ndarray()
        assert np.array_equal(new, old[perms[b]][:, perms[(b + 1) % L]])
        for ids in (idl, idr):
            if ids[b] is not None and ids[(b + 1) % L] is not None:
                assert np.array_equal(new[ids[b], ids[(b + 1) % L]], np.eye(new.shape[2]))
    psi = tenpy_gs(spec, Schedule(chi=[8] * 4, init=M.hexagon_rule_start(2, 2, 1))).psi
    infinite_gpu.write_problem(tmp_path / "p.h5", Mo, psi)
    chinfo = psi.chinfo
    with h5py.File(tmp_path / "p.h5", "r") as f:
        assert list(f["mpo/IdL"][()]) == [0 if x is None else x + 1 for x in idl]
        assert list(f["mpo/IdR"][()]) == [0 if x is None else x + 1 for x in idr]
        for b in range(L):
            g = f[f"mpo/W{b}"]
            legs = [infinite_gpu._read_leg(g, k, chinfo, True) for k in range(4)]
            assert legs[0].block_number == ncharges(legs[0]) and legs[1].block_number == ncharges(legs[1])
            W = infinite_gpu.read_npc(g, legs, order, True)
            assert np.array_equal(W.to_ndarray(), Ws[b].copy().itranspose(order).to_ndarray())


def test_unknown_option_finite_spec_and_small_cell_refused():
    from dmrg_suite.backends import Unsupported
    sch = Schedule(chi=[8])
    with pytest.raises(ValueError, match="finite"):
        infinite_gpu.ground_state(M.ModelSpec(N=2, terms=[(1.0, (("Sz", 0), ("Sz", 1)))]), sch, device="cpu")
    with pytest.raises(Unsupported, match="3 or more sites"):
        infinite_gpu.ground_state(M.xxz_chain_infinite(cell=2), sch, device="cpu")
    with pytest.raises(ValueError, match="unknown option"):
        infinite_gpu._schedule_job(sch, {"nope": 1})


def test_warm_start_problem_carries_fixed_point_envs(tmp_path):
    """A warm start's problem file carries TeNPy's fixed-point environments (``_fixed_point_envs``) with MPO bond 0 in
    the bunched order of the file's W tensors; a product start carries none (its environments start at the boundary).
    Read back, LP and RP equal TeNPy's with that bond permuted, and their MPO legs contract with W0 and W(L-1)."""
    import h5py
    from dmrg_suite.backends.tenpy_backend import TenpyBackend
    spec = M.bfg_cylinder(2, 2, J=1.0, Delta=4.0)
    Mo, _ = TenpyBackend().build(spec, "U1:Sz")
    psi = tenpy_gs(spec, Schedule(chi=[8] * 4, init=M.hexagon_rule_start(2, 2, 1))).psi
    assert infinite_gpu.write_problem(tmp_path / "cold.h5", Mo, psi)["start_envs"] == "boundary"
    with h5py.File(tmp_path / "cold.h5", "r") as f:
        assert "env" not in f
    info = infinite_gpu.write_problem(tmp_path / "warm.h5", Mo, psi, warm=True)
    assert info["start_envs"] == "fixed point" and info["fixed_point_envs_s"] >= 0
    LP, RP, _, _ = infinite_gpu._fixed_point_envs(Mo.H_MPO, psi)
    Ws, _, _, perms = infinite_gpu.bunched_mpo(Mo.H_MPO)
    chinfo = psi.chinfo
    with h5py.File(tmp_path / "warm.h5", "r") as f:
        for name, T, labels in (("LP", LP.permute(perms[0], "wR"), ["vR", "wR", "vR*"]),
                                ("RP", RP.permute(perms[0], "wL"), ["vL", "wL", "vL*"])):
            g = f["env"][name]
            legs = [infinite_gpu._read_leg(g, k, chinfo, True) for k in range(3)]
            back = infinite_gpu.read_npc(g, legs, labels, True)
            assert np.array_equal(back.to_ndarray(), T.copy().itranspose(labels).to_ndarray())
    Ws[0].get_leg("wL").test_contractible(LP.permute(perms[0], "wR").get_leg("wR"))
    Ws[-1].get_leg("wR").test_contractible(RP.permute(perms[0], "wL").get_leg("wL"))


# ---- tier 1 ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("Jz", [1.0, 2.0])
def test_xxz_chain_matches_tenpy(device, Jz):
    """The regression row: an infinite spec on the ITensors route (refused before) runs TeNPy's iDMRG: without the
    mixer every sweep's energy per site equals TeNPy's to 1e-9 (the same schedule, environments and estimate; the first
    sweep's estimate differs: TeNPy counts its start-up sweep). Heisenberg chain (gapless; also near the Bethe ansatz
    energy) and a gapped XXZ chain (there also the state: overlap per cell, entropies, canonical form)."""
    spec = M.xxz_chain_infinite(cell=4, Jz=Jz)
    sch = Schedule(chi=[16] * 4 + [32] * 6 + [48] * 14, mixer=0.0, cutoff=1e-12, solver_tol=1e-12, check_every=1)
    gs = infinite_gpu.ground_state(spec, sch, device=device)
    ref = tenpy_gs(spec, sch)
    assert gs.extra["bc"] == "infinite" and gs.psi.L == 4 and not gs.psi.finite
    assert len(gs.sweeps) == len(ref.sweeps) == len(sch.chi)
    dE = [abs(a["energy"] - b["energy"]) for a, b in zip(gs.sweeps[1:], ref.sweeps[1:])]
    assert max(dE) < 1e-9, dE
    for key in ("energy", "max_discarded_weight", "chi", "wall_s", "entropy", "state_env_bytes"):
        assert key in gs.sweeps[-1]
    if Jz == 1.0:
        assert abs(gs.energy - BETHE) < 2e-5
        return
    S, Sref = gs.psi.entanglement_entropy(), ref.psi.entanglement_entropy()
    assert np.max(np.abs(np.asarray(S) - np.asarray(Sref))) < 1e-6
    assert overlap_per_cell(gs.psi, ref.psi) > 1 - 1e-9
    assert gs.extra["norm_err"] < 1e-6 and np.linalg.norm(gs.psi.norm_test()) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_mixer_reaches_tenpy_state(device):
    """With the density-matrix mixer on for the first sweeps (a different path from TeNPy's mixer), a gapped chain
    still ends in TeNPy's state at the same chi: energy per site to 1e-9, overlap per cell 1 - 1e-8."""
    spec = M.xxz_chain_infinite(cell=4, Jz=2.0)
    sch = Schedule(chi=[8] * 4 + [32] * 26, mixer=1e-4, mixer_sweeps=8, cutoff=1e-12, solver_tol=1e-12, check_every=1)
    gs = infinite_gpu.ground_state(spec, sch, device=device)
    ref = tenpy_gs(spec, sch)
    assert abs(gs.energy - ref.energy) < 1e-9, (gs.energy, ref.energy)
    assert overlap_per_cell(gs.psi, ref.psi) > 1 - 1e-8
    assert gs.sweeps[0]["mixer"] == 1e-4 and gs.sweeps[-1]["mixer"] == 0.0


def toric_warm(Ly, label, chi):
    """An entangled toric-code state of sector ``label`` (TeNPy, grown from the sector's product start by the mixer).
    Without a mixer two-site iDMRG never leaves that product state (chi 1: the star terms flip spins outside the two
    sites), so a comparison from it compares nothing (the first version of the two toric rows below did that)."""
    spec = M.toric_code_cylinder(Ly, 2, hz=0.05, hx=0.05, sectors=label)
    sch = Schedule(chi=[chi] * 12, mixer=1e-3, mixer_sweeps=8, init=M.toric_code_start(Ly, 2, label))
    psi = tenpy_gs(spec, sch, symmetry=None).psi
    assert max(psi.chi) >= chi // 2, list(psi.chi)
    return spec, psi


@pytest.mark.parametrize("device", DEVICES)
def test_toric_code_four_sectors(device):
    """Toric code on an Ly = 3 cylinder (two columns per cell) in a small field, each sector from an entangled TeNPy
    state at chi 16 continued at chi 32 without the mixer: each label is held (loops equal to the label), the state
    stays entangled, and the energy and entropies equal TeNPy's continuation of the same state (1e-8 per site,
    1e-6)."""
    for label in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        spec, warm = toric_warm(3, label, 16)
        sch = Schedule(chi=[32] * 12, mixer=0.0, cutoff=1e-12, solver_tol=1e-12)
        gs = infinite_gpu.ground_state(spec, sch, symmetry=None, psi0=warm, device=device)
        ref = tenpy_gs(spec, Schedule(**{**sch.to_dict(), "check_every": 1}), psi0=warm, symmetry=None)
        assert abs(gs.energy - ref.energy) < 1e-8, (label, gs.energy, ref.energy)
        S, Sref = np.asarray(gs.psi.entanglement_entropy()), np.asarray(ref.psi.entanglement_entropy())
        assert np.max(np.abs(S - Sref)) < 1e-6 and max(gs.psi.chi) >= 8 and min(S) > 0.1, (label, S, Sref)
        vals = [float(np.real(anyons.I.string_expectation(gs.psi.copy(), op))) for op in anyons.loops(spec)]
        assert anyons._loops_ok(vals, label), (label, vals)


@pytest.mark.parametrize("device", DEVICES)
def test_complex_warm_start(device):
    """A complex Hamiltonian (BFG kagome cylinder, Ly = 2, with a flux phi = 0.7 through it) from a complex TeNPy
    state at chi 24 grown to chi 48: the energy equals TeNPy's continuation of the same state to 1e-8 per site."""
    spec = M.bfg_cylinder(2, 2, J=1.0, Delta=4.0, phi=0.7)
    start = M.hexagon_rule_start(2, 2, 1)
    warm = tenpy_gs(spec, Schedule(chi=[24] * 12, mixer=1e-5, mixer_sweeps=6, init=start)).psi
    assert np.iscomplexobj(warm.get_B(0).to_ndarray())
    sch = Schedule(chi=[48] * 16, mixer=1e-6, mixer_sweeps=4, cutoff=1e-12, solver_tol=1e-12)
    gs = infinite_gpu.ground_state(spec, sch, psi0=warm, device=device)
    ref = tenpy_gs(spec, Schedule(**{**sch.to_dict(), "check_every": 1}), psi0=warm)
    assert np.iscomplexobj(gs.psi.get_B(0).to_ndarray())
    assert abs(gs.energy - ref.energy) < 1e-8, (gs.energy, ref.energy)
    assert gs.extra["norm_err"] < 1e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["heisenberg chi 16", "spin-1 chi 32"])
def test_warm_start_keeps_converged_state(device, case):
    """Regression: a converged iMPS restarted at its own chi with the mixer off moved far from itself, because a warm
    start's environments were one unit cell deep; TeNPy starts from their fixed point. Restarted with the default
    settings for 4 sweeps, the state stays: overlap per cell with the start above 1 - 1e-6 and the last sweep's energy
    per site within 1e-7 of the start's (one cell deep: Heisenberg chain at chi 16, gapless, 0.987 and 5e-5; spin-1
    chain at chi 32, Haldane gap, 3.7e-5), and every sweep after the first equals TeNPy's continuation of the same state
    to 1e-8 per site (a second method)."""
    spec, chi = {"heisenberg chi 16": (M.xxz_chain_infinite(cell=4, Jz=1.0), 16),
                 "spin-1 chi 32": (M.xxz_chain_infinite(cell=3, Jz=1.0, S=1.0), 32)}[case]
    start = tenpy_gs(spec, Schedule(chi=[chi] * 60, mixer=1e-5, mixer_sweeps=10, cutoff=1e-10, degeneracy_tol=1e-8,
                                    solver_tol=1e-12))
    sch = Schedule(chi=[chi] * 4, mixer=0.0, cutoff=1e-10, degeneracy_tol=1e-8, E_tol=1e-15, S_tol=1e-15, check_every=5)
    gs = infinite_gpu.ground_state(spec, sch, psi0=start.psi, device=device, options={"min_sweeps": 4})
    ref = tenpy_gs(spec, Schedule(**{**sch.to_dict(), "check_every": 1}), psi0=start.psi)
    assert len(gs.sweeps) == len(ref.sweeps) == 4
    assert overlap_per_cell(gs.psi, start.psi) > 1 - 1e-6
    assert abs(gs.energy - start.energy) < 1e-7, (gs.energy, start.energy)
    dE = [abs(a["energy"] - b["energy"]) for a, b in zip(gs.sweeps[1:], ref.sweeps[1:])]
    assert max(dE) < 1e-8, dE
    assert gs.extra["start_envs"] == "fixed point" and gs.extra["io_s"]["fixed_point_envs"] > 0


@pytest.mark.parametrize("device", DEVICES)
def test_checkpoint_resume(device, tmp_path):
    """Six sweeps, then a resumed run to twelve, against twelve sweeps at once: the same state (energy to 1e-9)."""
    spec = M.xxz_chain_infinite(cell=4, Jz=1.5)
    sch = Schedule(chi=[24] * 12, mixer=0.0, cutoff=1e-12, solver_tol=1e-12)
    ck = tmp_path / "ck.h5"
    first = infinite_gpu.ground_state(spec, Schedule(**{**sch.to_dict(), "chi": [24] * 6}), device=device,
                                      checkpoint=ck)
    assert ck.exists() and len(first.sweeps) == 6
    resumed = infinite_gpu.ground_state(spec, sch, device=device, checkpoint=ck, resume=True)
    assert resumed.extra["resumed_at"] == 6 and len(resumed.sweeps) == 12
    straight = infinite_gpu.ground_state(spec, sch, device=device)
    assert abs(resumed.energy - straight.energy) < 1e-9


@pytest.mark.parametrize("device", DEVICES)
def test_stop_after_s_from_product_start(device):
    """Regression: the time budget predicted the next sweep from the chi the last
    sweep reached, wall x (chi_next / chi_reached)^3. From a product state the first sweep ends far below the schedule's
    chi, so a width-6 run with stop_after_s 2400 stopped after one 53 s sweep at chi 8 (predicted 53 s x 16^3). The
    prediction now scales by the schedule's chi: every sweep runs."""
    spec = M.xxz_chain_infinite(cell=4, Jz=1.0)
    sch = Schedule(chi=[512] * 4, mixer=0.0, cutoff=1e-12, solver_tol=1e-12, stop_after_s=600)
    gs = infinite_gpu.ground_state(spec, sch, device=device)
    assert gs.sweeps[0]["chi"] <= 16                 # the case: the first sweep ends far below chi 512
    assert len(gs.sweeps) == 4 and not gs.extra["stopped_early"], [r["chi"] for r in gs.sweeps]


@pytest.mark.parametrize("device", DEVICES)
def test_offload_envs_same_run(device):
    """``offload_envs`` (environments in host memory between uses, for the largest states) gives the same run, sweep by
    sweep, with the mixer on for the first sweeps."""
    spec = M.xxz_chain_infinite(cell=4, Jz=2.0)
    sch = Schedule(chi=[16] * 4 + [32] * 6, mixer=1e-4, mixer_sweeps=4, cutoff=1e-12, solver_tol=1e-12)
    a = infinite_gpu.ground_state(spec, sch, device=device)
    b = infinite_gpu.ground_state(spec, sch, device=device, options={"offload_envs": True})
    assert b.extra["offload_envs"] is True and a.extra["offload_envs"] is False
    assert max(abs(x["energy"] - y["energy"]) for x, y in zip(a.sweeps[1:], b.sweeps[1:])) < 1e-12
    assert abs(overlap_per_cell(a.psi, b.psi) - 1) < 1e-12


@pytest.mark.parametrize("device", DEVICES)
def test_mixer_memory_within_matvec(device):
    """The mixer's terms (LP θ W P, RP θ W P) are contracted environment first: no tensor they make is larger than the
    eigensolver's own H x intermediates. Before 2026-12-16 the right-side term contracted θ with W first (both MPO bonds
    of a site in one tensor, ~2w/3 times larger, w the MPO bond dimension): a 23.9 GiB allocation at width 6, chi 2048
    and 9.4 GiB at width 4, chi 1536, the out-of-memory stops seen on a 40 GB GPU. Small BFG cylinder
    (MPO bond dimension well above 3) from the hexagon-rule start, the mixer on in every sweep."""
    spec = M.bfg_cylinder(2, 2, J=1.0, Delta=4.0)
    sch = Schedule(chi=[24] * 4, mixer=1e-5, mixer_sweeps=4, init=M.hexagon_rule_start(2, 2, 1))
    res = infinite_gpu.ground_state(spec, sch, device=device)
    assert res.extra["mpo_bond_dim"] >= 6
    for r in res.sweeps:
        assert r["mixer"] > 0 and r["matvec_peak_bytes"] > 0 and r["mixer_peak_bytes"] > 0, r
        assert r["mixer_peak_bytes"] <= 2 * r["matvec_peak_bytes"], (r["mixer_peak_bytes"], r["matvec_peak_bytes"])
    assert math.isfinite(res.energy) and max(res.extra["chi"]) > 1


@pytest.mark.parametrize("device", DEVICES)
def test_anyons_solve_engine(device):
    """``anyons.solve`` runs its chi stages on the route and records the same stage fields (from an entangled TeNPy
    state: ``toric_warm``)."""
    spec, warm = toric_warm(2, (1, -1), 8)
    kw = dict(psi0=warm, sweeps=12, mixer=0.0, measure=True, check_every=1)
    sec = anyons.solve(spec, (1, -1), [16], engine="itensors-gpu" if device == "gpu" else "itensors", **kw)
    ref = anyons.solve(spec, (1, -1), [16], **kw)
    assert set(sec.stages[0]) == set(ref.stages[0])
    assert abs(sec.stages[0]["E"] - ref.stages[0]["E"]) < 1e-8
    assert abs(sec.stages[0]["vn"] - ref.stages[0]["vn"]) < 1e-6 and ref.stages[0]["vn"] > 0.2, (sec.stages, ref.stages)
    assert sec.purity["label_ok"] and not sec.purity["superposition"]


@pytest.mark.parametrize("device", DEVICES)
def test_flux_ramp_engine(device):
    """``anyons.flux_ramp`` on the route (complex states from the first step): every step's energy equals the TeNPy
    ramp's to 1e-8 per site (small fluxed BFG cylinder, three steps to phi = pi / 2)."""
    spec = M.bfg_cylinder(2, 2, J=1.0, Delta=4.0)
    start = tenpy_gs(spec, Schedule(chi=[24] * 12, mixer=1e-5, mixer_sweeps=6, init=M.hexagon_rule_start(2, 2, 1))).psi
    kw = dict(nphi=2, chi=24, phi_end=math.pi / 2, sweeps=12, mixer=0.0, cutoff=1e-12, solver_tol=1e-12)
    got = anyons.flux_ramp(spec, start, engine="itensors-gpu" if device == "gpu" else "itensors", **kw)
    ref = anyons.flux_ramp(spec, start, check_every=1, **kw)
    assert len(got["rows"]) == len(ref["rows"]) == 3
    for a, b in zip(got["rows"], ref["rows"]):
        assert abs(a["E"] - b["E"]) < 1e-8, (a["phi"], a["E"], b["E"])

