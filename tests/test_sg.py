"""General models: dmrg_suite reads spin_model/1 files (needs the optional spin_model package; skipped without it).

Tier 0: every ModelSpec builder round-trips through a spin_model document to an identical spec (same dmrg_suite
hash), the lattice form of the j_xxz / AKLT / infinite-chain builders has the same spin_model hash as the builder,
old dmrg_suite.model/1 files load, each backend claims or refuses every example with a reason, and dmrg_suite's ED
equals spin_model's reference ED. Tier 1: the spec gate (DMRG against ED to 1e-9, absolute) on every example of the
library through every claiming backend; iDMRG of the lattice-form XXZ chain against the Bethe ansatz; the
spin-1 Haldane chain by iDMRG against White and Huse (docs/haldane_chain.md).

The ITensors rows of the gate (``itensors`` on the CPU, ``itensors-gpu`` on CUDA; opt-in backends) need Julia and,
for the GPU, ``DMRG_SUITE_GPU=1`` on a machine with an NVIDIA GPU.

Set DMRG_SUITE_RECORDS=<file.jsonl> to append the measured numbers of the tier-1 rows to a file."""
import json
import math
import os
import shutil

import numpy as np
import pytest

sm = pytest.importorskip("spin_model")
from dmrg_suite import ed, lattice as L, model as M, run, spinmodel  # noqa: E402
from dmrg_suite.backends import Schedule, Unsupported, chi_ramp, get_backend, neel  # noqa: E402
from spin_model import examples  # noqa: E402

E_BETHE = 0.25 - math.log(2)
E_HALDANE = -1.401484038971          # White and Huse, PRB 48, 3844 (1993), +-4e-12; docs/haldane_chain.md
GATE_BAR = 1e-9                      # absolute, energy units of the model


@pytest.fixture
def record():
    path = os.environ.get("DMRG_SUITE_RECORDS")

    def rec(row, **kw):
        if path:
            with open(path, "a") as f:
                f.write(json.dumps({"row": row, **kw}, default=str) + "\n")
    return rec


def _builders():
    tri = M.j_xxz(L.triangular(6, 4, "cylinder"), (1.0, 0.125), 1.0)
    return {
        "chain_open": M.j_xxz(L.chain(10), (1.0, 0.25), 1.0),
        "chain_ring": M.j_xxz(L.chain(10, "ring"), (1.0,), 0.5),
        "square_torus": M.j_xxz(L.square(4, 4, "torus"), (1.0, 0.5), 1.0),
        "square_row": M.j_xxz(L.square(4, 3, "cylinder", order="row", nshells=1), (1.0,), 0.7),
        "triangular_cyl": tri,
        "honeycomb_cyl": M.j_xxz(L.honeycomb(3, 3, "cylinder", nshells=1), (1.0,), 1.0),
        "kagome_cyl": M.j_xxz(L.kagome(2, 3, "cylinder"), (1.0,), 1.0),
        "bond_list": M.bond_list(4, [(0, 1, 1.0), (1, 2, 0.5), (0, 3, -0.3)]),
        "aklt": M.aklt_chain(6),
        "mg": M.majumdar_ghosh_chain(8),
        "bfg_kagome": M.bfg_kagome(L.kagome(2, 3, "cylinder"), J=1.0, Delta=1.5, h=0.1),
        "removed": M.remove_sites(M.j_xxz(L.chain(8), (1.0,), 1.0), [0, 7]),
        "xxz_inf": M.xxz_chain_infinite(2),
        "aklt_inf": M.aklt_chain_infinite(2),
        "tri_inf": M.to_infinite(tri, start=8, cell=4),
        "toric": M.toric_code_cylinder(3, hz=0.1, sectors=(1, -1)),
        "tiled": M.tile(M.xxz_chain_infinite(2), 4),
        # builders of the anyon and excitation modules: complex couplings (flux, chiral
        # ring), four-spin ring terms, infinite kagome cells, a spin-1 ladder, a one-column cut
        "bfg_flux": M.bfg_kagome(L.kagome(2, 3, "cylinder"), J=1.0, Delta=1.5, phi=0.7),
        "bfg_cyl_inf": M.bfg_cylinder(4, 2, Delta=3.0, phi=0.7),
        "bfg_ring_chiral_inf": M.bfg_ring_cylinder(4, 2, A=-0.4 - 0.3j, A_dn=-0.4 + 0.3j),
        "bfg_ring_flux_ring": M.tile(M.with_flux(M.bfg_ring_cylinder(4, 2), 1.1), 1, "ring"),
        "kagome_toric_inf": M.kagome_toric_code_cylinder(2, 1, hz=0.3, hx=0.2),
        "tfi_inf": M.tfi_chain_infinite(2, 1.0, 1.5),
        "ladder_inf": M.ladder_infinite(2, 1.0, 3.0),
        "ladder_inf_S1": M.ladder_infinite(1, 1.0, 2.0, S=1.0),
        "one_column": M.one_column(M.ladder_infinite(2, 1.0, 3.0)),
    }


# ---- tier 0 -----------------------------------------------------------------------------------------------------
@pytest.mark.tier0
@pytest.mark.parametrize("name", list(_builders()))
def test_every_builder_roundtrips_with_the_same_hash(name, tmp_path):
    spec = _builders()[name]
    doc = spinmodel.to_document(spec)
    back = spinmodel.from_document(json.loads(json.dumps(doc)))
    assert back.to_json() == spec.to_json() and back.hash() == spec.hash()
    p = tmp_path / "m.json"
    p.write_text(json.dumps(doc))
    assert spinmodel.load(p).hash() == spec.hash()
    # the spin_model hash is the same from the document and from its explicit form written back out
    m = sm.load(doc)
    assert sm.load(m.to_dict()).hash == m.hash == spinmodel.spin_model_hash(spec)
    # the physics is the same: spin_model's canonical terms equal dmrg_suite's
    t_sm, c_sm = m.canonical()
    t_ds, c_ds = M.canonical_terms(spec)
    assert {k: c for c, k in t_sm} == pytest.approx({k: c for c, k in t_ds}, abs=1e-15) and c_sm == c_ds


@pytest.mark.tier0
def test_old_dmrg_suite_files_still_load(tmp_path):
    spec = M.j_xxz(L.triangular(4, 4, "cylinder"), (1.0, 0.125), 1.0)
    p = tmp_path / "old.json"
    spec.save(p)
    assert spinmodel.load(p).hash() == spec.hash() == M.ModelSpec.load(p).hash()
    assert json.loads(p.read_text())["spec"] == M.SPEC


LATTICE_CASES = [("chain", 10, 1, "open", (1.0,), 1.0, "column"), ("chain", 10, 1, "ring", (1.0, 0.25), 0.5, "column"),
                 ("square", 4, 4, "torus", (1.0, 0.5), 1.0, "column"), ("square", 4, 3, "cylinder", (1.0,), 0.7, "row"),
                 ("triangular", 4, 4, "cylinder", (1.0, 0.125), 1.0, "column"),
                 ("honeycomb", 3, 3, "cylinder", (1.0,), 1.0, "column"), ("kagome", 2, 3, "cylinder", (1.0,), 1.0, "column"),
                 ("kagome", 2, 2, "torus", (1.0,), 1.0, "column"), ("triangular", 4, 4, "torus", (1.0,), 0.5, "column")]


@pytest.mark.tier0
@pytest.mark.parametrize("kind,Lx,Ly,bc,J,Delta,order", LATTICE_CASES)
def test_lattice_form_equals_the_builder(kind, Lx, Ly, bc, J, Delta, order):
    """The lattice form of a builder expands to the same canonical terms, hence the same spin_model hash."""
    if kind == "chain":
        lat = L.chain(Lx, bc, nshells=len(J))
    else:
        lat = L.build(kind, Lx, Ly, bc, order=order, nshells=len(J))
    spec = M.j_xxz(lat, J, Delta)
    doc = spinmodel.lattice_document(kind, Lx, Ly, bc, J, Delta, order)
    assert sm.load(doc).hash == spinmodel.spin_model_hash(spec)
    assert spinmodel.load(doc).N == spec.N


@pytest.mark.tier0
def test_open_chain_j2_matches_the_lattice_form():
    """Regression (fixed in 0.1.0): an open chain's shell 2 joins sites two apart,
    so J2 is present and the builder equals spin_model's lattice form of the 1D chain."""
    spec = M.j_xxz(L.chain(10, nshells=2), (1.0, 0.25), 1.0)
    assert len(L.chain(10, nshells=2).bonds[2]) == 8
    assert sm.load(spinmodel.lattice_document("chain", 10, 1, "open", (1.0, 0.25), 1.0)).hash == \
        spinmodel.spin_model_hash(spec)


@pytest.mark.tier0
def test_lattice_form_of_infinite_and_aklt_builders_and_examples():
    h = spinmodel.spin_model_hash
    assert sm.load(spinmodel.lattice_document("chain", 2, 1, "infinite")).hash == h(M.xxz_chain_infinite(2))
    tri = M.j_xxz(L.triangular(6, 4, "cylinder"), (1.0,), 1.0)
    assert sm.load(spinmodel.lattice_document("triangular", 1, 4, "infinite")).hash == \
        h(M.to_infinite(tri, start=8, cell=4))
    assert sm.load(spinmodel.aklt_document(6)).hash == h(M.aklt_chain(6))
    assert sm.load(spinmodel.aklt_document(2, "infinite")).hash == h(M.aklt_chain_infinite(2))
    # four library examples are dmrg_suite builders
    assert examples.load("xxz_chain").hash == h(M.j_xxz(L.chain(16, "ring", nshells=1), (1.0,), 0.5))
    assert examples.load("square_j1j2").hash == h(M.j_xxz(L.square(4, 4, "torus"), (1.0, 0.5), 1.0))
    assert examples.load("triangular_xxz").hash == h(M.j_xxz(L.triangular(4, 4, "torus", nshells=1), (1.0,), 0.5))
    assert examples.load("kagome_heisenberg").hash == h(M.j_xxz(L.kagome(2, 2, "torus", nshells=1), (1.0,), 1.0))


@pytest.mark.tier0
@pytest.mark.parametrize("name", examples.names())
def test_examples_read_into_specs(name):
    spec = spinmodel.load(examples.path(name))
    spec.validate()
    m = examples.load(name)
    assert spec.N == m.N and spec.params["spin_model_hash"] == m.hash and spec.S_list == m.S
    hints = sm.check(m)["hints"]
    assert ("U1:Sz" in spec.symmetry) == hints["U1:Sz"] and ("SU2" in spec.symmetry) == hints["SU2"]
    for sym in spec.symmetry:
        if sym == "U1:Sz":
            M.check_symmetry(spec, sym)        # dmrg_suite verifies the hint in its own terms


@pytest.mark.tier0
@pytest.mark.parametrize("name", examples.names())
def test_every_example_claimed_or_refused_with_a_reason(name, record):
    spec = spinmodel.load(examples.path(name))
    rows = spinmodel.support(spec)
    assert any(r["claims"] for r in rows if r["backend"] == "tenpy"), rows     # any S: tenpy takes every example
    for r in rows:
        assert r["claims"] or len(r["reason"]) > 20, r
    record("support", model=name, rows=rows)
    b2 = {r["symmetry"]: r for r in rows if r["backend"] == "block2"}
    if spec.mixed_S or spec.S_list[0] != 0.5:
        assert not any(r["claims"] for r in b2.values()) and "spin 1/2" in b2["U1:Sz"]["reason"]
    it = {r["symmetry"]: r for r in rows if r["backend"] == "itensors"}
    if spec.mixed_S or spec.S_list[0] not in (0.5, 1.0):
        assert not any(r["claims"] for r in it.values())


@pytest.mark.tier0
def test_backend_refusals_name_the_reason():
    s32 = spinmodel.load(examples.path("spin32_chain"))
    mix = spinmodel.load(examples.path("mixed_spin_chain"))
    chi = spinmodel.load(examples.path("triangular_chirality"))
    get_backend("tenpy").check(s32, "U1:Sz")
    get_backend("tenpy").check(mix, "none")
    with pytest.raises(Unsupported, match="spin 1/2"):
        get_backend("block2").check(s32, "U1:Sz")
    with pytest.raises(Unsupported, match="spin 1/2"):
        get_backend("block2").check(mix, "U1:Sz")
    with pytest.raises(Unsupported, match="complex"):
        get_backend("block2").check(chi, "U1:Sz")
    with pytest.raises(Unsupported, match="S = 1/2 or 1"):
        get_backend("itensors").check(s32, "U1:Sz")
    with pytest.raises(Unsupported, match="S = 1/2 or 1"):
        get_backend("itensors").check(mix, "none")
    # ITensors' translator multiplies factors on one site for spin 1/2 only, so check() refuses a spin-1 single-ion
    # term up front (it used to be claimed and fail at run time); spin 1 without one is claimed
    s1d = spinmodel.load(examples.path("spin1_chain_d"))
    s1 = examples.document("spin1_chain_d")
    s1["terms"] = [t for t in s1["terms"] if "single_ion" not in t]
    s1 = spinmodel.load(s1)
    for be in ("itensors", "itensors-gpu"):
        for sym in ("U1:Sz", "none"):
            with pytest.raises(Unsupported, match="several factors on one site need spin 1/2"):
                get_backend(be).check(s1d, sym)
            get_backend(be).check(s1, sym)
    assert ("itensors", "U1:Sz") not in [(r["backend"], r["symmetry"]) for r in spinmodel.support(s1d) if r["claims"]]
    # Neel start on mixed spins: +S_i, -S_i alternating, then raised site by site to the sector
    assert neel(mix, 0) == [0.5, 1.0, 0.5, 0.0, 0.5, -1.0, 0.5, -1.0, 0.5, -1.0, 0.5, -1.0]
    sz = neel(mix, 2)
    assert round(2 * sum(sz)) == 2 and all(abs(z) <= S for z, S in zip(sz, mix.S_list))


@pytest.mark.tier0
@pytest.mark.parametrize("name,twoSz", [("xxz_chain", 0), ("xxz_chain_field", 2), ("spin32_chain", 0),
                                        ("spin1_chain_d", 0), ("tfim_chain", None), ("triangular_chirality", 0)])
def test_suite_ed_equals_reference_ed(name, twoSz):
    spec = spinmodel.load(examples.path(name))
    E_suite = float(ed.ground_state(spec, twoSz=twoSz)[0])
    E_ref = float(sm.ed.ground_state(examples.load(name), twoSz)[0])
    assert abs(E_suite - E_ref) < 1e-10


@pytest.mark.tier0
def test_gate_reference_follows_the_run_symmetry():
    """Regression: the spec gate judged a run without symmetry against the
    lowest level of its start sector. In a field along z (xxz_chain_field, ground state in 2 S^z = +-2) TeNPy
    without charges left sector 0 for the true ground state and failed the gate by 0.0298. A run that conserves S^z
    is judged in its sector; a run without symmetry against the whole space."""
    spec = spinmodel.load(examples.path("xxz_chain_field"))
    E_all = float(sm.ed.ground_state(examples.load("xxz_chain_field"), None)[0])
    E0 = float(ed.ground_state(spec, twoSz=0)[0])
    assert E_all < E0 - 0.01
    E, m = run.gate_reference(spec, "U1:Sz", 0)
    assert abs(E - E0) < 1e-10 and m == 0
    E, m = run.gate_reference(spec, "none", 0)
    assert abs(E - E_all) < 1e-10 and abs(m) == 2
    # S^z not conserved: the whole space for every run; XXZ chain without field: both references are sector 0
    tfim = spinmodel.load(examples.path("tfim_chain"))
    E, m = run.gate_reference(tfim, "none", 0)
    assert m is None and abs(E - float(sm.ed.ground_state(examples.load("tfim_chain"), None)[0])) < 1e-10
    xxz = spinmodel.load(examples.path("xxz_chain"))
    (Eu, mu), (En, mn) = run.gate_reference(xxz, "U1:Sz", 0), run.gate_reference(xxz, "none", 0)
    assert mu == mn == 0 and abs(Eu - En) < 1e-10


@pytest.mark.tier0
def test_gate_reference_with_a_spin_two_site():
    """Regression: the reference ED of a spec with mixed spins (spin_model's ed) raised ValueError in every S^z
    sector with K = (sum 2S - 2 S^z) / 2 >= 2 spin flips and a site with 2S >= K + 2, so the gate reference of a run
    without symmetry, which visits every sector, failed on any mixed-spin spec with a site of spin 2 or more. The
    open chain S = 1/2, 2, 1/2, 2 with Heisenberg bonds has the Lieb-Mattis ground multiplet S_tot = |4 - 1| = 3:
    the lowest levels of sectors 2 S^z = 0 and 6 (K = 2) are equal, and equal the lowest level of the whole space
    (100 states, no sectors); sector 8 lies above."""
    doc = {"format": "spin_model/1", "name": "ferrimagnet_half_two", "N": 4, "S": [0.5, 2, 0.5, 2],
           "terms": [{"exchange": 1.0, "sites": [i, i + 1]} for i in range(3)]}
    spec = spinmodel.load(doc)
    assert spec.mixed_S
    E_all = float(sm.ed.ground_state(sm.load(doc), None)[0])
    (E0, m0), (E6, m6) = run.gate_reference(spec, "U1:Sz", 0), run.gate_reference(spec, "U1:Sz", 6)
    assert (m0, m6) == (0, 6) and abs(E0 - E_all) < 1e-10 and abs(E6 - E_all) < 1e-10
    E, m = run.gate_reference(spec, "none", 0)
    assert abs(E - E_all) < 1e-10 and m % 2 == 0 and abs(m) <= 6        # the multiplet: any sector from -6 to 6
    assert float(sm.ed.ground_state(sm.load(doc), 8)[0]) > E_all + 1e-6


@pytest.mark.tier0
def test_a_disordered_model_file_is_refused_and_its_realizations_run():
    """spin_model 1.1 adds quenched disorder (format spin_model/1.1 with a 'disorder' block: random couplings or
    fields). dmrg_suite does not average over disorder, so its reader and the support/1 answer refuse such a file, and
    spin_model's own reader refuses the block in either format. A drawn realization is a plain spin_model/1 model that
    dmrg_suite runs: the 12-site random-field Ising chain of spin_model's examples, realization 0, by TeNPy without
    symmetry at the exact bond dimension 64, equals spin_model's ED within the gate bar."""
    if not hasattr(sm, "disorder"):
        pytest.skip("spin_model before 1.1 has no disorder")
    doc = examples.disordered_document("tfim_chain_random_field")
    for d in (doc, json.dumps(doc)):
        with pytest.raises(ValueError, match="neither"):
            spinmodel.load(d)
        with pytest.raises(ValueError, match="neither"):
            spinmodel.support_answer(d)
    as10 = {**doc, "format": "spin_model/1"}
    with pytest.raises(ValueError, match="quenched disorder"):
        spinmodel.load(as10)
    with pytest.raises(ValueError, match="quenched disorder"):
        spinmodel.support_answer(as10)
    m = sm.disorder.draw(doc, realization=0)
    spec = spinmodel.load(m.to_dict())
    assert spec.params["spin_model_hash"] == m.hash and "U1:Sz" not in spec.symmetry
    E_ed = sm.ed.ground_energy(m)["E0"]
    gs, _, _ = run.ground_state(spec, "tenpy", chi_ramp(64, chi0=16, solver_tol=1e-12), symmetry=None)
    assert abs(gs.energy - E_ed) < GATE_BAR


@pytest.mark.tier0
def test_tenpy_starts_in_the_requested_sector():
    """Regression: a U(1) spin-1/2 run in sector 2 S^z = 2 with a field
    along z reaches ED's sector +2, not -2, and a start list of S^z values is the state it names."""
    spec = M.j_xxz(L.chain(8), (1.0,), 1.0)
    spec.terms += [(-0.3 + 0j, (("Sz", i),)) for i in range(8)]
    Ep, Em = float(ed.ground_state(spec, twoSz=2)[0]), float(ed.ground_state(spec, twoSz=-2)[0])
    assert abs(Ep - Em) > 0.1
    gs, _, _ = run.ground_state(spec, "tenpy", chi_ramp(16, chi0=16, solver_tol=1e-12), symmetry="U1:Sz", sector=2)
    assert abs(gs.energy - Ep) < 1e-9 and abs(np.sum(gs.psi.expectation_value("Sz")) - 1.0) < 1e-9
    up = Schedule(chi=[4], init=[0.5] * 7 + [-0.5], mixer=0.0)
    gs, _, _ = run.ground_state(spec, "tenpy", up, symmetry="U1:Sz", sector=6)
    assert abs(np.sum(gs.psi.expectation_value("Sz")) - 3.0) < 1e-9
    # mixed spins: the Neel start of the ferrimagnet is in sector 0 on both symmetries
    mix = spinmodel.load(examples.path("mixed_spin_chain"))
    M_, _ = get_backend("tenpy").build(mix, "U1:Sz")
    psi = get_backend("tenpy")._product_state(mix, M_, Schedule(chi=[4]), 0)
    assert np.allclose(psi.expectation_value("Sz"), neel(mix, 0))
    psi = get_backend("tenpy")._product_state(mix, M_, Schedule(chi=[4], init="random", seed=3), 0)
    assert abs(np.sum(psi.expectation_value("Sz"))) < 1e-12


# ---- tier 1 -----------------------------------------------------------------------------------------------------
def exact_chi(spec, cap=1024):
    """The bond dimension at which an MPS of the spec's sites is exact on every bond (capped)."""
    d = [round(2 * S + 1) for S in spec.S_list]
    best = 1
    for k in range(1, spec.N):
        best = max(best, min(math.prod(d[:k]), math.prod(d[k:])))
    return min(best, cap)


@pytest.mark.tier1
@pytest.mark.parametrize("name", examples.names())
def test_spec_gate_on_every_example(name, record):
    """Every (backend, symmetry) that claims the example, DMRG at the exact bond dimension against ED, |dE| <= 1e-9."""
    spec = spinmodel.load(examples.path(name))
    chi = exact_chi(spec)
    sch = chi_ramp(chi, chi0=16, final_sweeps=8, solver_tol=1e-12, cutoff=1e-14)
    sector = sum(round(2 * S) for S in spec.S_list) % 2
    rows = run.spec_gate(spec, tol=1.0, sector=sector, schedule=sch)       # judged below on the absolute bar
    for r in rows:
        record("gate", model=name, spin_model_hash=spec.params["spin_model_hash"], chi=chi, sector=sector,
               **{k: r[k] for k in ("backend", "symmetry", "E", "E_ed", "dE", "ref", "ref_twoSz")})
    assert rows and all(abs(r["dE"]) <= GATE_BAR for r in rows), rows


HAVE_JULIA = bool(os.environ.get("DMRG_SUITE_JULIA") or shutil.which("julia"))
HAVE_GPU = os.environ.get("DMRG_SUITE_GPU") == "1"
needs_julia = pytest.mark.skipif(not HAVE_JULIA, reason="no julia (set DMRG_SUITE_JULIA)")
needs_gpu = pytest.mark.skipif(not (HAVE_JULIA and HAVE_GPU), reason="no GPU (set DMRG_SUITE_GPU=1 on a GPU node)")
ITENSORS_FULL_SOLVER = {"eigsolve_krylovdim": 10, "eigsolve_maxiter": 2}     # ITensors dmrg keywords, verbatim


@pytest.mark.tier1
@pytest.mark.julia
@needs_julia
@pytest.mark.parametrize("backend", ["itensors", pytest.param("itensors-gpu", marks=[pytest.mark.gpu, needs_gpu])])
@pytest.mark.parametrize("name", examples.names())
def test_spec_gate_on_every_example_itensors(name, backend, record):
    """The ITensors backends (opt-in, so not in run.claims) on every example they claim, as in
    test_spec_gate_on_every_example: DMRG at the exact bond dimension against ED, |dE| <= 1e-9 absolute. They claim
    exactly the examples with one S on every site, 1/2, or 1 without several factors on one site (no single-ion
    term); the others are refused with the reason.

    The schedule is the TeNPy/block2 one plus a full local eigensolver (``raw_options``: Krylov dimension 10, two
    restarts). The backend keeps ITensors' default (Krylov dimension 3, one restart), whose error shrinks only ~4x per
    sweep on the frustrated clusters: 8 sweeps at the exact bond dimension left triangular_xxz 3.5e-7 and
    kagome_heisenberg 1.1e-9 above ED; with the full solver both reach 1e-14 in the first
    sweep at that bond dimension, at no extra cost."""
    spec = spinmodel.load(examples.path(name))
    sup = spinmodel.support(spec, backends=(backend,))
    pairs = [(backend, r["symmetry"]) for r in sup if r["claims"]]
    S = spec.S_list[0]
    same_site = any(len({s for o, s in ops if o != "Id"}) != len([s for o, s in ops if o != "Id"])
                    for _, ops in spec.terms)
    assert bool(pairs) == (not spec.mixed_S and (S == 0.5 or (S == 1.0 and not same_site))), sup
    if not pairs:
        assert all("S = 1/2 or 1" in r["reason"] or "need spin 1/2" in r["reason"] for r in sup), sup
        record("gate_refused", model=name, backend=backend, reasons=[r["reason"] for r in sup])
        return
    chi = exact_chi(spec)
    sch = chi_ramp(chi, chi0=16, final_sweeps=8, solver_tol=1e-12, cutoff=1e-14, raw_options=ITENSORS_FULL_SOLVER)
    sector = sum(round(2 * S) for S in spec.S_list) % 2
    rows = run.spec_gate(spec, tol=1.0, sector=sector, schedule=sch, pairs=pairs)
    for r in rows:
        record("gate", model=name, spin_model_hash=spec.params["spin_model_hash"], chi=chi, sector=sector,
               **{k: r[k] for k in ("backend", "symmetry", "E", "E_ed", "dE", "ref", "ref_twoSz")})
    assert len(rows) == len(pairs) and all(abs(r["dE"]) <= GATE_BAR for r in rows), rows


@pytest.mark.tier1
def test_bethe_ansatz_energy_by_idmrg_from_the_lattice_form(record):
    """The Bethe-ansatz row on the lattice-form file: e_inf = 1/4 - ln 2; |e(chi) - e_inf| decreases with chi, < 5e-7 at 256."""
    spec = spinmodel.load(spinmodel.lattice_document("chain", 2, 1, "infinite"))
    assert spec.infinite and spec.params["spin_model_hash"] == spinmodel.spin_model_hash(M.xxz_chain_infinite(2))
    devs = []
    for chi in (32, 64, 128, 256):
        gs, _, _ = run.ground_state(spec, "tenpy", Schedule(chi=[chi] * 150, mixer_sweeps=20, E_tol=1e-12,
                                                            cutoff=1e-12, solver_tol=1e-12), symmetry="U1:Sz")
        devs.append(gs.energy - E_BETHE)
        record("bethe_lattice_form", chi=chi, e=gs.energy, dev=gs.energy - E_BETHE, sweeps=gs.extra["n_sweeps"],
               wall_s=gs.wall_s)
    assert all(d > 0 for d in devs)
    assert all(b < a for a, b in zip(devs, devs[1:])), devs
    assert devs[-1] < 5e-7, devs


@pytest.mark.tier1
def test_haldane_chain_energy_by_idmrg(record):
    """The spin-1 example with D = 0 on an infinite chain (iDMRG, TeNPy, S = 1): e converges with chi to White and
    Huse's -1.401484038971(4); |e - e_WH| <= 1e-9 at chi 256."""
    doc = examples.document("spin1_chain_d")
    doc["terms"] = [t for t in doc["terms"] if "single_ion" not in t]
    spec = spinmodel.load(doc, cluster={"L": [2], "bc": "infinite"})
    assert spec.infinite and spec.S_list == [1.0, 1.0] and "SU2" in spec.symmetry
    devs = []
    for chi in (32, 64, 128, 256):
        gs, _, _ = run.ground_state(spec, "tenpy", Schedule(chi=[chi] * 200, mixer_sweeps=20, E_tol=1e-13,
                                                            cutoff=1e-14, solver_tol=1e-13), symmetry="U1:Sz")
        devs.append(gs.energy - E_HALDANE)
        record("haldane", chi=chi, e=gs.energy, dev=gs.energy - E_HALDANE, sweeps=gs.extra["n_sweeps"],
               wall_s=gs.wall_s, spin_model_hash=spec.params["spin_model_hash"])
    assert abs(devs[-1]) <= 1e-9, devs
    assert abs(devs[1]) <= abs(devs[0]), devs


@pytest.mark.tier1
def test_mixed_and_large_spin_on_tenpy(record):
    """S = 3/2 and mixed S = 1/2, 1 through TeNPy against the reference ED, quick (the gate rows repeat them at the
    exact chi with every claiming pair)."""
    for name in ("spin32_chain", "mixed_spin_chain"):
        spec = spinmodel.load(examples.path(name))
        E_ref = float(sm.ed.ground_state(examples.load(name), 0)[0])
        for sym in ("U1:Sz", "none"):
            gs, _, prov = run.ground_state(spec, "tenpy", chi_ramp(256, chi0=16, final_sweeps=6, solver_tol=1e-12,
                                                                   cutoff=1e-14), symmetry=sym)
            record("tenpy_any_S", model=name, symmetry=sym, E=gs.energy, E_ref=E_ref, dE=gs.energy - E_ref,
                   spin_model_hash=prov["spin_model_hash"])
            assert prov["spin_model_hash"] == spec.params["spin_model_hash"]
            assert abs(gs.energy - E_ref) <= GATE_BAR
