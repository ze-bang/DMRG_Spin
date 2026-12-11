"""Truncation analysis (extrapolation in the discarded weight with an error bar), excited
states by orthogonality on TeNPy and block2, warm starts, the scan protocol and its hysteresis flag, the BFG kagome
model in pair form, SU(2) kagome cylinders on block2, the structure factor (tier 0).

Set DMRG_SUITE_RECORDS=<file.jsonl> to append the measured numbers to a file."""
import json
import os

import numpy as np
import pytest

from dmrg_suite import ed, lattice as L, model as M, observables as O, run, scan as SC, truncation as T
from dmrg_suite.backends import Schedule, chi_ramp, get_backend

pytestmark = pytest.mark.tier0


@pytest.fixture
def record():
    path = os.environ.get("DMRG_SUITE_RECORDS")

    def rec(row, **kw):
        if path:
            with open(path, "a") as f:
                f.write(json.dumps({"row": row, **kw}, default=float) + "\n")
    return rec


# ---- truncation analysis ----------------------------------------------------------------------------------------
def test_trunc_ramp_layout():
    sch = T.trunc_ramp([8, 16, 32], sweeps_per_stage=3, mixer_stages=1)
    assert sch.chi == [8] * 3 + [16] * 3 + [32] * 3 and sch.mixer_sweeps == 3
    with pytest.raises(ValueError):
        T.trunc_ramp([16, 8])


def test_extrapolation_recovers_a_known_curve():
    E0, a, b = -10.0, 3.0, 40.0
    pts = [{"chi": c, "E": E0 + a * w + b * w * w, "w": w} for c, w in ((64, 4e-3), (128, 1e-3), (256, 3e-4),
                                                                      (512, 1e-4))]
    r = T.extrapolate(pts, n_fit=4)
    assert abs(r["E0"] - E0) <= r["error"] and r["error"] < 1e-3 and r["monotone"] and r["n_used"] == 4
    quad = [f for f in r["fits"] if f["kind"] == "quadratic" and f["k"] == 4][0]
    assert abs(quad["E0"] - E0) < 1e-10            # the exact model is in the family
    assert T.extrapolate(pts[:1]) is None
    bumpy = [{"chi": 32, "E": E0 + 0.01, "w": 1e-4}] + pts    # w rises from chi 32 to 64: not in the tail
    assert T.extrapolate(bumpy)["dropped"] == [32] and not T.extrapolate(bumpy)["monotone"]


def test_unsettled_stages_are_flagged():
    """Regression: two recorded TeNPy ramps on 24-site cylinders, the stages
    (chi, w, E, dE_last) as the runs wrote them, the first stage with the mixer on. On the triangular YC4
    (Delta = 1) every stage is settled and the bar covers ED. On the BFG kagome cylinder at Delta = 4 the stages at
    chi 256 and 384 still moved by 6e-5 and 2e-4 in their last sweep (5 % and 12 % of their step from the previous
    stage), and the bar (1.2e-3) missed ED by 1.5e-3: the analysis must say the stages are unsettled."""
    def usable(stages):                  # the first stage ran with the mixer on, so analyse() would leave it out
        return [{"chi": c, "w": w, "E": E, "dE_last": d} for c, w, E, d in stages[1:]]
    tri = [(64, 1.597188944931092e-05, -12.55746151257956, -7.551574565667352e-07),
           (96, 1.3750832582748243e-06, -12.557773340368499, 1.7254931705679155e-08),
           (128, 4.046615610826902e-07, -12.557840596554826, -7.217098030309899e-09),
           (192, 9.446527570723356e-08, -12.557862864483742, -1.6313386197452928e-09),
           (256, 3.635006037250829e-08, -12.557866805083606, -3.348432642269472e-12),
           (384, 5.046002750786919e-09, -12.557868102642416, 7.352340958277637e-12)]
    bfg_kag = [(64, 0.0004909861915942132, -25.73604249356272, -0.006612937667654251),
           (96, 0.00012190180420870496, -25.831675307758548, -0.030396461480595605),
           (128, 4.574824100206456e-05, -25.844424896958497, -8.613364341414353e-05),
           (192, 2.778889133540259e-05, -25.846708795276314, -9.076390725226702e-06),
           (256, 2.1219000876401614e-05, -25.847959037682582, -6.0121657970313436e-05),
           (384, 1.2560009599223536e-05, -25.84963909144574, -0.00020403712410654862)]
    E_ed_tri, E_ed_bfg = -12.557868278150764, -25.850546793248387         # ED (QED_Spin), S^z = 0 ground levels
    r = T.extrapolate(usable(tri))
    assert r["settled"] and r["unsettled"] == [] and abs(r["E0"] - E_ed_tri) <= r["error"]
    assert max(x["ratio"] for x in r["settle_ratios"]) < 1e-3
    r = T.extrapolate(usable(bfg_kag))
    assert not r["settled"] and r["unsettled"] == [256, 384]
    assert abs(r["E0"] - E_ed_bfg) > r["error"]          # the bar that the flag warns about
    assert T.extrapolate(usable(bfg_kag), settle_frac=0.2)["settled"]
    # points without dE_last (older records, synthetic curves) are never called unsettled
    assert T.extrapolate([{k: v for k, v in p.items() if k != "dE_last"} for p in usable(bfg_kag)])["settled"]


@pytest.mark.parametrize("backend,sym,chis", [("tenpy", "U1:Sz", [48, 64, 96, 128, 192]),
                                              ("block2", "U1:Sz", [48, 64, 96, 128, 192]),
                                              ("block2", "SU2", [16, 24, 32, 48, 64])])
def test_truncation_bar_covers_exact_energy(backend, sym, chis, record):
    """Low chi on the 24-site YC4 (J2 = 0.125; exact energy from ED by QED_Spin, tier 2): the extrapolated energy's error
    bar covers the exact value."""
    E_ex = -12.557868278150764
    spec = M.j_xxz(L.triangular(6, 4), (1.0, 0.125), 1.0)
    sch = T.trunc_ramp(chis, sweeps_per_stage=3, mixer_stages=1, solver_tol=1e-12, seed=1)
    gs, _, _ = run.ground_state(spec, backend, sch, symmetry=sym, truncation={})
    tr = gs.extra["truncation"]
    record("s3_truncation_yc4_24", backend=backend, symmetry=sym, E_ex=E_ex, E_best=gs.energy, E0=tr["E0"],
           error=tr["error"], spread=tr["spread"], distance=tr["distance"], monotone=tr["monotone"],
           points=[(p["chi"], p["w"], p["E"]) for p in tr["points"]], settled=tr["settled"],
           settle_ratios=tr["settle_ratios"])
    assert gs.energy - E_ex > 1e-7                  # not converged at these chi: the analysis has work to do
    assert abs(tr["E0"] - E_ex) <= tr["error"]
    assert tr["settled"]                            # ratios <= 4e-3 on these ramps (S3 probes, 3 sweeps per stage)
    assert tr["error"] < 10 * (gs.energy - E_ex)
    assert len(tr["stages"]) == 5 and tr["n_used"] >= 3


@pytest.mark.parametrize("infinite", [False, True])
def test_tenpy_mixer_switches_off_after_mixer_sweeps(infinite):
    """Regression: TeNPy re-activated the mixer at every chi_list entry, so it never switched off. On the
    18-site BFG cylinder in S^z = 1 at chi 512 (the exact state needs 386) the old backend stayed 9e-9 above ED with
    a discarded weight of 5e-8 in every sweep; with the mixer off after mixer_sweeps the energy is exact."""
    if infinite:
        spec = M.xxz_chain_infinite(cell=2)
        sch = Schedule(chi=[16] * 6 + [32] * 6, mixer=1e-5, mixer_sweeps=4, check_every=2)
        gs, _, _ = run.ground_state(spec, "tenpy", sch)
        assert gs.extra.get("mixer_on_at_end") is False
        return
    spec = M.bfg_kagome(L.kagome(2, 3, "cylinder"), J=1.0, Delta=1.5)
    sch = chi_ramp(512, chi0=64, final_sweeps=4, solver_tol=1e-12)
    gs, _, _ = run.ground_state(spec, "tenpy", sch, sector=2)
    assert abs(gs.energy - float(ed.ground_state(spec, twoSz=2)[0])) < 1e-11
    assert gs.sweeps[-1]["max_discarded_weight"] < 1e-20 and gs.sweeps[-1]["chi"] <= 386
    assert gs.extra.get("mixer_on_at_end") is False


# ---- excited states ---------------------------------------------------------------------------------------------
def _ed_levels(spec, twoSz, k):
    H, _ = ed.hamiltonian(spec, twoSz)
    return np.linalg.eigvalsh(H.toarray())[:k]


def _singlet_levels(spec, k, tol=1e-8):
    """S = 0 levels: those of S^z = 0 not repeated in S^z = 1 (dense ED)."""
    e0 = list(np.linalg.eigvalsh(ed.hamiltonian(spec, 0)[0].toarray()))
    e1 = list(np.linalg.eigvalsh(ed.hamiltonian(spec, 2)[0].toarray()))
    out = []
    for e in e0:
        m = next((j for j, f in enumerate(e1) if abs(f - e) < tol), None)
        if m is None:
            out.append(e)
        else:
            e1.pop(m)
        if len(out) == k:
            break
    return np.array(out)


@pytest.mark.parametrize("backend,sym,sector", [("tenpy", "U1:Sz", 0), ("tenpy", "U1:Sz", 2),
                                                ("block2", "U1:Sz", 0), ("block2", "U1:Sz", 2),
                                                ("block2", "SU2", 0)])
def test_excited_states_against_ed(backend, sym, sector, record):
    spec = M.j_xxz(L.chain(12), (1.0, 0.25), 1.0)
    ref = _singlet_levels(spec, 3) if sym == "SU2" else _ed_levels(spec, sector, 3)
    sch = chi_ramp(64, chi0=16, final_sweeps=4, solver_tol=1e-12, seed=1)
    states, _ = run.excited(spec, backend, sch, symmetry=sym, sector=sector, n_states=3)
    E = np.array([g.energy for g in states])
    ov = max(max(g.extra["overlaps"], default=0.0) for g in states)
    record("s3_excited_chain12", backend=backend, symmetry=sym, sector=sector, E=E.tolist(), E_ed=ref.tolist(),
           max_overlap=ov)
    assert np.max(np.abs(E - ref)) < 1e-8, (E, ref)
    assert ov < 1e-6
    if backend == "block2":     # the default weight holds here: every state certified at the first weight
        assert all(g.extra["weight_check"]["certified"] and len(g.extra["weight_check"]["tries"]) == 1
                   for g in states[1:])


def _field_model(N, J, fields, symmetry=("U1:Sz",)):
    """Open Heisenberg chain of N sites, coupling J, plus sum_i h_i S^z_i for the (site, h_i) in ``fields``."""
    spec = M.bond_list(N, [(i, i + 1, J) for i in range(N - 1)], symmetry=symmetry, name=f"chain{N}_J{J}")
    spec.terms = spec.terms + [(complex(h), (("Sz", i),)) for i, h in fields]
    return spec


# (spec, sector 2S^z, n_states, ED levels or None, tries per state k >= 1 with the default weight 1)
WEIGHT_CASES = {
    # levels -0.75, 0.25: the gap equals the default weight; the old run returned 0.1379 for 0.25
    "dimer_field": (lambda: _field_model(2, 1.0, [(0, -0.2), (1, -0.2)]), 0, 2, [-0.75, 0.25], [2]),
    # gap 1.059 above the default weight; the old run returned E_0 for the second level
    "chain3_field": (lambda: _field_model(3, 1.0, [(0, -0.2)]), 1, 2, None, [2]),
    # levels -0.75, 0, 0.375: E_1 - E_0 = 0.75 below the default weight, E_2 - E_0 = 1.125 above it; the old run
    # returned E_0 for the third level
    "chain3_J0.75": (lambda: _field_model(3, 0.75, []), 1, 3, [-0.75, 0.0, 0.375], [1, 2]),
}


@pytest.mark.parametrize("case", list(WEIGHT_CASES))
def test_block2_default_weight_below_a_gap(case, record):
    """Regression: block2's excited states with the default weight max(1, |E_0| / 2) returned a wrong level, silently,
    when E_k - E_0 was not below it. Now a state whose penalised energy is not certified (``weight_certified``) is
    rerun with the weight doubled, and every level equals ED."""
    build, sector, n, ref, n_tries = WEIGHT_CASES[case]
    spec = build()
    ref = np.array(ref) if ref is not None else _ed_levels(spec, sector, n)
    sch = chi_ramp(16, chi0=4, final_sweeps=2, solver_tol=1e-13, seed=1)
    states, _ = run.excited(spec, "block2", sch, sector=sector, n_states=n)
    E = np.array([g.energy for g in states])
    record("block2_excited_default_weight", case=case, E=E.tolist(), E_ed=ref.tolist(),
           tries=[g.extra.get("weight_check", {}).get("tries") for g in states[1:]],
           overlaps=[g.extra["overlaps"] for g in states])
    assert np.max(np.abs(E - ref)) < 1e-9, (E, ref)
    chk = [g.extra["weight_check"] for g in states[1:]]
    assert all(c["certified"] and not c["weight_given"] for c in chk)
    assert [len(c["tries"]) for c in chk] == n_tries
    for c in chk:               # the default 1, doubled after each try that failed the check
        assert [t["weight"] for t in c["tries"]] == [2.0 ** i for i in range(len(c["tries"]))]
        assert [t["certified"] for t in c["tries"]] == [False] * (len(c["tries"]) - 1) + [True]
    assert max(max(g.extra["overlaps"], default=0.0) for g in states) < 1e-6


def test_block2_given_weight_is_kept_and_checked(record):
    """A weight given is used as given: above the gap the level equals ED in one try; at or below it the state is
    flagged (``weight_check`` certified False, with the reason) and a RuntimeWarning is raised; w <= 0 is refused."""
    spec = _field_model(2, 1.0, [(0, -0.2), (1, -0.2)])           # levels -0.75, 0.25
    sch = chi_ramp(16, chi0=4, final_sweeps=2, solver_tol=1e-13, seed=1)
    states, _ = run.excited(spec, "block2", sch, sector=0, n_states=2, weight=10.0)
    c = states[1].extra["weight_check"]
    assert abs(states[1].energy - 0.25) < 1e-9 and c["certified"] and c["weight_given"] and len(c["tries"]) == 1
    with pytest.warns(RuntimeWarning, match="not certified"):
        bad, _ = run.excited(spec, "block2", sch, sector=0, n_states=2, weight=0.5)
    c = bad[1].extra["weight_check"]
    record("block2_excited_given_weight", E_w10=[g.energy for g in states], E_w05=[g.energy for g in bad],
           tries_w05=c["tries"])
    assert not c["certified"] and len(c["tries"]) == 1 and "weight given" in c["reason"]
    assert bad[1].extra["weight"] == 0.5
    for w in (0.0, -1.0):
        with pytest.raises(ValueError, match="weight must be > 0"):
            run.excited(spec, "block2", sch, sector=0, n_states=2, weight=w)


def test_weight_certified_rule():
    from dmrg_suite.backends.block2_backend import WEIGHT_MARGIN, weight_certified
    assert WEIGHT_MARGIN == 0.2
    assert weight_certified(0.25, -0.75, 2.0)            # 1.0 <= 1.6
    assert not weight_certified(0.25, -0.75, 1.0)        # the level sits at E_0 + w: a mix
    assert not weight_certified(-0.75 + 1.0, -0.75, 1.0)  # collapsed onto psi_0 (penalised energy E_0 + w)
    assert weight_certified(-0.75, -0.75, 1.0)           # a level degenerate with E_0


def test_tenpy_excited_state_where_the_ground_state_leaves_the_local_space(record):
    """Regression: on the 3 x 4 periodic cluster of the ring-exchange example (12 spins 1/2, bond dimension exact),
    TeNPy's second S^z = 0 level reached the exact level during the mixer sweeps; once the mixer was off it rose and
    wandered 1e-5 to 3e-4 above it, a different amount each run, the last sweeps still moving by 1e-4. Next to the
    chain ends the ground state has no weight in the local two-site space, and TeNPy's orthogonality projection
    normalised rounding noise (norm 1e-13 to 3e-11) into a random direction that the update then had to avoid
    (tenpy_backend docstring, "Excited-state trap")."""
    pytest.importorskip("spin_model")
    from spin_model import examples
    from dmrg_suite import spinmodel
    spec = spinmodel.load(examples.path("square_ring_exchange"), {"L": [3, 4], "bc": "periodic"})
    ref = _ed_levels(spec, 0, 2)
    sch = chi_ramp(256, chi0=32, final_sweeps=12)
    states, _ = run.excited(spec, "tenpy", sch, symmetry="U1:Sz", sector=0, n_states=2)
    g = states[1]
    after_mixer = [s["energy"] - ref[1] for s in g.sweeps[sch.mixer_sweeps:]]
    record("s3_excited_ring_exchange_3x4", E=[s.energy for s in states], E_ed=ref.tolist(),
           dE_after_mixer=after_mixer, overlap=g.extra["overlaps"][0], ortho_dropped=g.extra.get("ortho_dropped"),
           chi=g.sweeps[-1]["chi"])
    assert abs(states[0].energy - ref[0]) < 1e-9
    assert abs(g.energy - ref[1]) < 1e-9, (g.energy, ref[1])
    assert max(abs(d) for d in after_mixer) < 1e-9, after_mixer       # every sweep without the mixer stays on it
    assert abs(g.sweeps[-1]["energy"] - g.sweeps[-2]["energy"]) < 1e-10
    assert g.extra["overlaps"][0] < 1e-8
    assert g.extra["ortho_dropped"] > 0      # the run passes through updates where the projection is dropped


def test_tenpy_shift_leaves_energies_unchanged():
    spec = M.j_xxz(L.chain(10), (1.0,), 0.7)
    be = get_backend("tenpy")
    sch = chi_ramp(32, chi0=8, final_sweeps=3)
    a = be._ground_state_finite(spec, sch, "U1:Sz", 0)
    b = be._ground_state_finite(spec, sch, "U1:Sz", 0, shift=-7.5)
    assert abs(a.energy - b.energy) < 1e-10


# ---- warm starts and the scan protocol ----------------------------------------------------------------------------
@pytest.mark.parametrize("backend", ["tenpy", "block2"])
def test_warm_start_reaches_the_cold_energy(backend):
    a, b = M.j_xxz(L.chain(12), (1.0,), 1.0), M.j_xxz(L.chain(12), (1.0,), 1.2)
    sch = chi_ramp(64, chi0=16, final_sweeps=3, solver_tol=1e-12, seed=1)
    g1, _, _ = run.ground_state(a, backend, sch, keep_state=True)
    assert g1.psi is not None
    g2, _, _ = run.ground_state(b, backend, sch, psi0=g1.psi)
    cold, _, _ = run.ground_state(b, backend, sch)
    assert abs(g2.energy - cold.energy) < 1e-9
    assert abs(g2.energy - _ed_levels(b, 0, 1)[0]) < 1e-9
    if backend == "block2":
        with pytest.raises(ValueError):          # another sector than the kept state's
            run.ground_state(b, backend, sch, sector=2, psi0=g1.psi)
        g1.psi.discard()


@pytest.mark.parametrize("backend", ["tenpy", "block2"])
def test_scan_smooth_is_not_flagged(backend, tmp_path):
    specs = [M.j_xxz(L.chain(12), (1.0,), D) for D in (0.9, 1.0, 1.1)]
    sch = T.trunc_ramp([16, 32, 64], sweeps_per_stage=2, solver_tol=1e-12)
    cold = ({"init": "neel", "seed": 1},) if backend == "tenpy" else ({"seed": 1}, {"seed": 2})
    res = SC.scan(specs, [0.9, 1.0, 1.1], backend, sch, cold=cold, truncation={}, out=tmp_path / "scan.json",
                  allow_dirty=True)
    for p, spec in zip(res["points"], specs):
        assert not p["hysteresis"], p["worst_pair"]
        kinds = [s["kind"] for s in p["starts"]]
        assert kinds.count("cold") == len(cold) and len(kinds) == len(cold) + (1 if p is res["points"][0]
                                                                              or p is res["points"][-1] else 2)
        assert abs(p["best"]["E"] - _ed_levels(spec, 0, 1)[0]) < 1e-9
    assert json.loads((tmp_path / "scan.json").read_text())["schema"] == "dmrg_suite.scan/1"


def test_scan_flags_metastable_starts(record):
    """A first-order switch: Ising-like XXZ chain (Delta = 20) with a field on its first site. The two Neel patterns
    cross at h = 0. Cold starts from both patterns; each warm chain starts from the better pattern at its end and
    stays in it across the crossing (a metastable state: the deliberately unconverged starts). Every point must be
    flagged, and the lowest start must be the ED ground state.
    Metastability needs care (measured): with the mixer, or with the default cutoff 1e-12, every start
    tunnels to the ground state at Delta = 4, 20 and 50 (a domain wall hops at no energy cost, so the other pattern
    keeps a small Schmidt weight at every bond and two-site DMRG reaches it). Without the mixer and with cutoff 1e-6
    (singular values below it dropped) Delta = 20 and 50 stay metastable (Delta = 8 at chi 8-16 does not), and the
    best start is ED to 1e-10 (Delta = 20) and 1e-9 (Delta = 50)."""
    hs = [-0.3, -0.1, 0.1, 0.3]
    lat = L.chain(16)

    def spec(h):
        s = M.j_xxz(lat, (1.0,), 20.0)
        s.terms.append((complex(h), (("Sz", 0),)))
        s.name = f"xxz16_D20_end{h}"
        return s
    specs = [spec(h) for h in hs]
    sch = T.trunc_ramp([16, 32], sweeps_per_stage=3, mixer_stages=0, solver_tol=1e-12, cutoff=1e-6)
    up = [0.5 if i % 2 == 0 else -0.5 for i in range(16)]
    res = SC.scan(specs, hs, "tenpy", sch, cold=({"init": up}, {"init": [-z for z in up]}), truncation={})
    gaps = []
    for p, s in zip(res["points"], specs):
        Eed = _ed_levels_sparse(s)
        record("s3_scan_metastable", h=p["value"], hysteresis=p["hysteresis"], worst=p["worst_pair"],
               starts=[(x["kind"], x["E"], x["error"]) for x in p["starts"]], E_ed=Eed, unsettled=p["unsettled"])
        assert p["hysteresis"], p
        warm = [x for x in p["starts"] if x["kind"].startswith("warm")]
        assert all(abs(x["E"] - Eed) > 0.05 for x in warm if (x["kind"] == "warm_fwd") == (p["value"] > 0))
        assert abs(p["best"]["E"] - Eed) < 1e-8
        gaps.append(max(x["E"] for x in p["starts"]) - p["best"]["E"])
    assert min(gaps) > 0.05


def _ed_levels_sparse(spec):
    return float(ed.ground_state(spec, twoSz=0)[0])


# ---- models -----------------------------------------------------------------------------------------------------
def test_bfg_pairs_on_a_torus_and_a_cylinder():
    tor = L.kagome(3, 3, "torus", nshells=2)
    hexes = L.kagome_hexagons(tor)
    assert len(hexes) == tor.N // 3 and all(len(h) == 6 for h in hexes)
    pairs = [(a, b) for h in hexes for k, a in enumerate(h) for b in h[k + 1:]]
    assert len(pairs) == len(set(pairs)) == 5 * tor.N            # each pair in exactly one hexagon
    spec = M.bfg_kagome(tor, J=1.0, Delta=2.0)
    assert spec.params["n_ising_pairs"] == 5 * tor.N and spec.symmetry == ["U1:Sz"]
    nn = {tuple(sorted(b)) for b in tor.bonds[1]} | {tuple(sorted(b)) for b in tor.bonds[2]}
    assert nn <= set(pairs)                                       # NN and 2NN pairs all share a hexagon
    cyl = L.kagome(2, 3, "cylinder")                              # the 18-site open cylinder
    hc = L.kagome_hexagons(cyl)
    assert sum(len(h) == 6 for h in hc) == len(cyl.plaquettes["hexagon"]) == 3
    pc = {(a, b) for h in hc for k, a in enumerate(h) for b in h[k + 1:]}
    assert {tuple(sorted(b)) for b in cyl.bonds[1]} <= pc          # every NN bond keeps its Ising term at the edges
    assert len(L.kagome_hexagons(cyl, partial=False)) == 3
    with pytest.raises(M.SymmetryError):
        M.check_symmetry(M.bfg_kagome(cyl, Delta=1.0), "SU2")


@pytest.mark.engines("tenpy", "block2")
def test_bfg_cylinder_spec_gate():
    """chi 512 = 2^9: the 18-site state is exact on every bond (at the default chi 256 the middle bond truncates,
    1.5e-6 on TeNPy and 1.5e-8 on block2)."""
    spec = M.bfg_kagome(L.kagome(2, 3, "cylinder"), J=1.0, Delta=1.5)
    rows = run.spec_gate(spec, tol=1e-9, chi=512)
    assert {(r["backend"], r["symmetry"]) for r in rows} >= {("tenpy", "U1:Sz"), ("block2", "U1:Sz")}


@pytest.mark.engines("tenpy", "block2")
def test_kagome_heisenberg_su2_spec_gate():
    """SU(2) on block2 for the kagome builder: the 18-site cylinder through every claiming backend against ED, at
    chi 512 (exact for 18 sites; see test_bfg_cylinder_spec_gate)."""
    spec = M.j_xxz(L.kagome(2, 3, "cylinder"), (1.0,), 1.0)
    rows = run.spec_gate(spec, tol=1e-9, chi=512)
    assert ("block2", "SU2") in {(r["backend"], r["symmetry"]) for r in rows} and len(rows) == 4


def test_remove_sites_renumbers():
    full = M.j_xxz(L.chain(8), (1.0,), 1.0)
    cut = M.remove_sites(full, [0, 7])
    assert cut.N == 6
    assert M.canonical_terms(cut)[0] == M.canonical_terms(M.j_xxz(L.chain(6), (1.0,), 1.0))[0]


def test_structure_factor_and_momenta():
    lat = L.chain(8)
    sz = np.array([0.5 if i % 2 == 0 else -0.5 for i in range(8)])
    S = O.structure_factor(lat.positions, np.outer(sz, sz), [[np.pi, 0.0], [0.0, 0.0]])
    assert S[0] == pytest.approx(8 / 4) and S[1] == pytest.approx(0.0, abs=1e-14)
    tri = L.triangular(4, 4)
    b1, b2 = L.reciprocal(tri)
    a1, a2 = np.array(L._DEFS["triangular"][0]), np.array(L._DEFS["triangular"][1])
    assert np.allclose([a1 @ b1, a1 @ b2, a2 @ b1, a2 @ b2], [2 * np.pi, 0, 0, 2 * np.pi])
    assert len(L.cluster_momenta(tri)) == 16
