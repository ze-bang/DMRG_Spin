"""Anyon data on infinite cylinders (``dmrg_suite.anyons``): flux through a cylinder, the Ising-limit ring model of the
BFG kagome magnet, sector guard, entropy extrapolation and the TEE fit, inferred S (tier 0); the toric code's gamma, T
and S, on the square and on the kagome lattice, a flux ramp with a quantized pump, the twisted BFG torus against exact
diagonalization (tier 1).

Set DMRG_SUITE_RECORDS=<file.jsonl> to append the measured numbers of the tier-1 rows to a file."""
import json
import math
import os

import numpy as np
import pytest

from dmrg_suite import anyons as A, ed, lattice as L, model as M, run
from dmrg_suite.backends import Schedule

LN2 = math.log(2)
BFG_HASH_S3 = "6a256a3f7d80f78cb40977f3452d3892f6e3189117cc19a07d51a62628b5c542"
TORIC_S = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2   # labels ++, +-, -+, --


@pytest.fixture
def record():
    path = os.environ.get("DMRG_SUITE_RECORDS")

    def rec(row, **kw):
        if path:
            with open(path, "a") as f:
                f.write(json.dumps({"row": row, **kw}, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    return rec


def levels(spec, k=6, states=None, twoSz=0):
    H, _ = ed.hamiltonian(spec, None if states is not None else twoSz, states=states)
    H = H.toarray()
    assert np.abs(H - H.conj().T).max() < 1e-13
    return np.linalg.eigvalsh(H)[:k]


def uniform_gauge(lat, phi, J=1.0, Delta=1.0):
    """The twisted BFG torus with the flux spread over every bond instead of sitting on a seam."""
    spec = M.bfg_kagome(lat, J, Delta)
    a1, a2 = np.array(L._DEFS["kagome"][0]), np.array(L._DEFS["kagome"][1])
    terms = []
    for c, ops in spec.terms:
        if ops[0][0] == "Sz":
            terms.append((c, ops))
            continue
        (o1, i), (o2, j) = ops
        frm, to = (j, i) if o1 == "Sp" else (i, j)
        v = np.linalg.solve(np.array([a1, a2]).T, L.displacement(lat, frm, to))[1]
        terms.append((c * np.exp(1j * phi * v / lat.Ly), ops))
    return M.ModelSpec(N=lat.N, terms=terms, symmetry=["U1:Sz"])


# ---- tier 0: lattice, flux, ring model ----------------------------------------------------------------------------
@pytest.mark.tier0
def test_kagome_rotation_and_winding():
    lat = L.kagome(3, 3, "torus", nshells=1)
    perm = L.rotation(lat, 6)
    q = list(range(lat.N))
    for _ in range(6):
        q = [perm[i] for i in q]
    assert q == list(range(lat.N)) and [perm[i] for i in perm] != list(range(lat.N))
    bonds = {tuple(sorted(b)) for b in lat.bonds[1]}
    assert {tuple(sorted((perm[i], perm[j]))) for i, j in bonds} == bonds
    for p in ("hexagon", "triangle"):
        assert {tuple(sorted(perm[i] for i in h)) for h in lat.plaquettes[p]} == set(lat.plaquettes[p])
    assert all(L.winding(lat, i, j) == -L.winding(lat, j, i) for i, j in bonds)
    assert sum(L.winding(lat, i, j) != 0 for i, j in bonds) == 2 * lat.Lx      # bonds crossing the seam


@pytest.mark.tier0
def test_flux_is_a_flux():
    """The seam twist equals a flux spread over all bonds (same spectrum: no flux in any plaquette, phi around the
    torus), changes the spectrum, is even in phi, and phi = 2 pi is phi = 0 term by term. phi = 0 keeps the spec."""
    lat = L.kagome(2, 2, "torus", nshells=1)
    e0 = levels(M.bfg_kagome(lat, 1.0, 1.5))
    for phi in (0.9, 2.3, math.pi):
        e = levels(M.bfg_kagome(lat, 1.0, 1.5, phi=phi))
        assert np.allclose(e, levels(uniform_gauge(lat, phi, 1.0, 1.5)), atol=1e-11, rtol=0)
        assert np.allclose(e, levels(M.bfg_kagome(lat, 1.0, 1.5, phi=-phi)), atol=1e-11, rtol=0)
        assert np.abs(e - e0).max() > 1e-3
    # phi = 0 leaves the spec as it was before the flux existed (the tier-2 cluster of tier2_s3; hash recorded before the flux existed)
    assert M.bfg_kagome(L.kagome(3, 3, "cylinder", nshells=1), 1.0, 4.0).hash() == BFG_HASH_S3
    same = M.bfg_kagome(lat, 1.0, 1.5, phi=2 * math.pi)
    assert M.canonical_terms(same) == M.canonical_terms(M.bfg_kagome(lat, 1.0, 1.5))
    assert "phi" not in M.bfg_kagome(lat, 1.0, 1.5).params


@pytest.mark.tier0
def test_ring_model_flux_is_a_gauge_transformation():
    """The bow-tie move conserves the S^z dipole moment around the cylinder: H(phi) = G H(0) G^+ with the on-site G of
    ``flux_gauge``, matrix element by matrix element, so no energy depends on phi. The flux is not trivial in the
    Hamiltonian itself (its terms change), and the two-site hops of the BFG model do not have this property."""
    Ly = 4
    cyl = M.bfg_ring_cylinder(Ly, 2, A=-0.4 - 0.3j, A_dn=-0.4 + 0.3j)
    ring, rphi = M.tile(cyl, 1, "ring"), M.tile(M.with_flux(cyl, 1.1), 1, "ring")
    lat = L.kagome(2, Ly, "torus", nshells=1)
    st = hexagon_manifold(lat)
    H0, _ = ed.hamiltonian(ring, states=st)
    H1, _ = ed.hamiltonian(rphi, states=st)
    g = np.array(M.flux_gauge(cyl, 1.1))
    sz = 0.5 - ((st[:, None] >> np.arange(lat.N)) & 1)
    G = np.exp(-1j * sz @ g)
    d = H1.tocoo()
    want = (H0.multiply(np.outer(G, G.conj())) if H0.shape[0] < 4000 else None)
    assert want is not None and abs(want - H1).max() < 1e-13 and abs(H0 - H1).max() > 1e-2 and d.nnz > len(st)
    assert abs(H0 - H0.conj().T).max() < 1e-13


def hexagon_manifold(lat):
    """Codes (bit = 1: down) of the configurations with three up spins on every hexagon of a kagome torus."""
    masks = [sum(1 << s for s in h) for h in lat.plaquettes["hexagon"]]
    codes = np.zeros(1, dtype=np.int64)
    for k in range(lat.N):
        codes = np.concatenate([codes, codes | np.int64(1 << k)])
        done = (1 << (k + 1)) - 1
        ok = np.ones(len(codes), bool)
        for m in masks:
            n, seen = np.bitwise_count(codes & np.int64(m & done)).astype(int), bin(m & done).count("1")
            ok &= (n <= 3) & (seen - n <= 3)
        codes = codes[ok]
    return np.sort(codes)


@pytest.mark.tier0
@pytest.mark.parametrize("W", [1, -1])
def test_hexagon_rule_start(W):
    Ly, ncol = 4, 2
    sz = M.hexagon_rule_start(Ly, ncol, W)
    lat = L.kagome(ncol, Ly, "torus", nshells=1)
    assert all(abs(sum(sz[s] for s in h)) < 1e-12 for h in lat.plaquettes["hexagon"])
    cyl = M.bfg_ring_cylinder(Ly, ncol)
    assert sorted(cyl.lattice["cut"]) == sorted(L.kagome_cut_in_column(lat, 0)) and len(cyl.lattice["cut"]) == 2 * Ly
    assert np.prod([2 * sz[s] for s in cyl.lattice["cut"]]) == W


@pytest.mark.tier0
def test_cylinder_specs_are_the_torus_models():
    lat = L.kagome(4, 4, "torus", nshells=1)
    ring = M.tile(M.bfg_ring_cylinder(4, 2), 2, "ring")
    assert M.canonical_terms(ring) == M.canonical_terms(M.bfg_ring(lat))
    torus = M.tile(M.bfg_cylinder(4, 2, Delta=3.0, phi=0.7), 2, "ring")
    a = dict((k, c) for c, k in M.canonical_terms(torus)[0])
    b = dict((k, c) for c, k in M.canonical_terms(M.bfg_kagome(lat, 1.0, 3.0, phi=0.7))[0])
    assert set(a) == set(b) and max(abs(a[k] - b[k]) for k in a) < 1e-13


@pytest.mark.tier0
def test_kagome_toric_code_loops_commute():
    spec = M.tile(M.kagome_toric_code_cylinder(2, 1, hz=0.3, hx=0.2), 2, "ring")     # 12 spins
    H, _ = ed.hamiltonian(spec)
    for x in (0, 1):
        for sub in ((1,), (0, 2)):
            ops = tuple(("Sz", 6 * x + 3 * y + s) for y in range(2) for s in sub)
            W, _ = ed.hamiltonian(M.ModelSpec(N=12, terms=[(2.0 ** len(ops), ops)]))
            assert abs(H @ W - W @ H).max() < 1e-12
    e = levels(M.tile(M.kagome_toric_code_cylinder(2, 1), 2, "ring"), k=5, twoSz=None)   # dense: exact degeneracy
    assert np.allclose(e[:4], -12, atol=1e-10) and e[4] > -12 + 1      # 4 hexagons + 8 triangles; four ground states


# ---- tier 0: analysis ---------------------------------------------------------------------------------------------
@pytest.mark.tier0
def test_inferred_s():
    lab = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    S = A.inferred_s(lab, dict(zip(lab, (0, 0, 0, 0.5))))
    assert np.array_equal(S, TORIC_S)
    semion = A.inferred_s([(1,), (-1,)], {(1,): 0.0, (-1,): 0.25})
    assert np.allclose(semion, np.array([[1, 1], [1, -1]]) / np.sqrt(2), atol=1e-14)
    with pytest.raises(ValueError):
        A.inferred_s(lab[:3], dict.fromkeys(lab, 0))


def fake_sector(label, h, z, dev, ov=1.0, Ly=4, w=1e-12):
    from types import SimpleNamespace
    spec = SimpleNamespace(lattice={"Ly": Ly})
    mp = {"h_minus_c24_mod1": h, "abs_rho_U": z, "ULy_dev_weighted": dev, "trunc_err": 1e-26, "ov": [ov, 0.0]}
    return A.Sector(label, spec, [{"w": w}], mp=mp)


@pytest.mark.tier0
def test_spin_error_guard():
    """Campaign t5-anyons-validate (b8d0ddd): the kagome toric code in a field 0.05 read |Tr rho U| = 9e-4 and 5e-5 in
    two sectors, with phases exact to 1e-14 (h = 0 and 1/2), and the fixed floor |Tr rho U| >= 1e-3 refused them. The
    guard is now the error estimate of h: a small |z| with aligned phases passes; z = 0 (an exact fixed point) and the
    ring model's W = -1 state at Ly = 4 (phases spread, dev 0.75, |z| 0.015; not invariant around the cylinder) do not."""
    lab = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    secs = {a: fake_sector(a, h, z, 1e-15) for a, h, z in zip(lab, (0.0, 0.0, 1.9e-14, 0.5), (0.25, 0.025, 9.4e-4, 4.7e-5))}
    sp = A.spins(secs)
    assert sp["exact"] == dict(zip(lab, (0.0, 0.0, 0.0, 0.5))) and max(sp["error"].values()) < 1e-7, sp
    assert math.isinf(A.mp_error(fake_sector((1,), 0.3, 0.0, 1e-15)))
    with pytest.raises(ValueError, match="no phase to read"):
        A.spins({**secs, (-1, -1): fake_sector((-1, -1), 0.5, 1e-17, 1e-15)})
    ring = {(1,): fake_sector((1,), 0.0, 0.86, 0.0081, ov=0.938), (-1,): fake_sector((-1,), 0.0, 0.0145, 0.747, ov=0.0148)}
    assert A.mp_error(ring[(1,)]) < 0.002 and A.mp_error(ring[(-1,)]) > 1
    with pytest.raises(ValueError, match="no phase to read"):
        A.spins(ring)


@pytest.mark.tier0
def test_tee_fit():
    f = lambda x, c: 0.9 * x - LN2 + c * math.exp(-x)  # noqa: E731
    st = [{"chi": c, "vn": v, "dS_last": 1e-9} for c, v in ((16, 1.0), (32, 1.2), (64, 1.25))]
    e = A.extrapolate_entropy(st)
    assert e["S"] == 1.25 and abs(e["error"] - (0.2 + 1e-8)) < 1e-12 and A.extrapolate_entropy(st[:1])["error"] is None
    r = A.tee({"a": {x: (f(x, 0.5), 1e-6) for x in (2, 3, 4, 5, 6)}, "b": {x: (f(x, 0.0), 0.0) for x in (4, 6)}})
    assert abs(r["a"]["gamma"] - LN2) < r["a"]["error"] < 0.1
    assert abs(r["b"]["gamma"] - LN2) < 1e-12 and r["b"]["finite_size"] is None


def direct_sum(a, b, p=0.5):
    """The infinite MPS p |a><a| + (1 - p) |b><b| looks like locally: block-diagonal tensors (an equal-weight
    superposition of two states that no local operator connects)."""
    import tenpy.linalg.np_conserved as npc
    from tenpy.networks.mps import MPS
    Bs, Ss = [], []
    for i in range(a.L):
        x, y = (psi.get_B(i, "B").copy().itranspose(["p", "vL", "vR"]).to_ndarray() for psi in (a, b))
        B = np.zeros((2, x.shape[1] + y.shape[1], x.shape[2] + y.shape[2]), dtype=np.result_type(x, y))
        B[:, :x.shape[1], :x.shape[2]] = x
        B[:, x.shape[1]:, x.shape[2]:] = y
        Bs.append(npc.Array.from_ndarray_trivial(B, labels=["p", "vL", "vR"]))
        Ss.append(np.concatenate([np.sqrt(p) * a.get_SL(i), np.sqrt(1 - p) * b.get_SL(i)]))
    return MPS(a.sites, Bs, Ss + [Ss[0]], bc="infinite", form="B")    # not from_Bflat: it projects onto one sector


@pytest.mark.tier0
def test_superposition_of_sectors_is_flagged():
    """An equal mixture of two toric-code flux sectors has an entropy larger by ln 2 (a fake gamma = 0): flagged, and
    refused by the fit. Each sector alone is not flagged."""
    secs = A.sectors(M.toric_code_cylinder(2, 1, hz=0.1, hx=0.1, mu=0.0), [16, 32], only=[(1, 1), (-1, 1)], sweeps=20)
    a, b = secs[(1, 1)], secs[(-1, 1)]
    assert not a.purity["superposition"] and not b.purity["superposition"]
    mix = direct_sum(a.psi, b.psi)
    S = A.entropies(mix, 4)["vn"]
    assert abs(S - (a.stages[-1]["vn"] + b.stages[-1]["vn"]) / 2 - LN2) < 1e-8
    assert A.purity(mix, 1)["superposition"]
    bad = A.Sector((1, 1), a.spec, a.stages, mix, purity=A.purity(mix, 1), entropy=a.entropy)
    with pytest.raises(A.SuperpositionError):
        A.tee({2: {(1, 1): bad}, 3: {(1, 1): a}})
    with pytest.raises(A.SuperpositionError):
        A.modular({(1, 1): bad, (-1, 1): b})


# ---- tier 1 -------------------------------------------------------------------------------------------------------
@pytest.mark.tier1
def test_tee_toric_code_exact(record):
    """The toric code without fields: S = (Ly - 1) ln 2 for both entropies in all four flux sectors, so gamma = ln 2 to
    1e-8 from Ly = 2 ... 6. The loops are pinned (mu = 1): without the pins iDMRG drifts from s_z = -1 to +1 at odd Ly
    in a one-column cell (the loop check flags it, and the fit then refuses the sector). The chi ladder starts where
    the state is held, about 2^(Ly+1) (``anyons.sectors``): at Ly = 6 a chi = 64 stage once ended between two sectors
    (a loop at 0.499; numpy's OpenBLAS, 4 threads), and the fit refused it."""
    data = {Ly: A.sectors(M.toric_code_cylinder(Ly, 1, mu=1.0), [64, 128] if Ly < 6 else [128, 256], sweeps=20)
            for Ly in (2, 3, 4, 5, 6)}
    r = A.tee(data)
    record("tee_toric_exact", result={str(k): v for k, v in r.items()},
           purity={f"{Ly}{lab}": s.purity for Ly, d in data.items() for lab, s in d.items()})
    assert len(r) == 4 and all(s.purity["label_ok"] for d in data.values() for s in d.values())
    for lab, d in r.items():
        for kind in ("vn", "renyi2"):
            assert abs(d[kind]["gamma"] - LN2) < 1e-8, (lab, kind, d[kind])


# chi ladders that start where the state is held, about 2^(Ly+1) for the toric code (below it iDMRG left the flux
# sector, and a chi = 64 stage at Ly = 6 was far from converged). The loop-preserving ladder starts at Ly = 4: at Ly = 2 the field leaves the
# sector (-1, -1) untouched (E = -1, S = ln 2 exactly), so Ly = 2 is not yet on the area law, and the pair (2, 4) moved
# gamma by up to 0.058 (Renyi-2) from the pair (4, 6) and set the bar.
LOOP_CHI = {4: [32, 64, 128, 256], 5: [64, 128, 256], 6: [128, 256, 512]}
GENERIC_CHI = {3: [32, 64, 128, 256], 4: [32, 64, 128, 256], 5: [64, 128, 256]}


def sector_record(data):
    return {"stages": {f"{Ly}{lab}": s.stages for Ly, d in data.items() for lab, s in d.items()},
            "purity": {f"{Ly}{lab}": s.purity for Ly, d in data.items() for lab, s in d.items()}}


@pytest.mark.tier1
def test_tee_toric_code_loop_preserving_field(record):
    """Fields that keep the loops conserved, no sector pin in the H of the recorded stages (mu = 0): ``sectors`` solves
    the first chi on the pinned model (``anyons.pinned``) and releases the pin; gamma = ln 2 within its bar from Ly = 4,
    5 (a 2-column cell, as odd Ly needs) and 6. Without the pinned preparation the start (+1, -1) at Ly = 6 read
    <W_x> = 1e-5 after its first chi and ended in the vacuum sector (b8d0ddd). With Ly = 2, 4, 6 the bar of the sector
    (-1, -1), Renyi-2, was 0.058 (dcebfca), set by Ly = 2 (see LOOP_CHI)."""
    data = {Ly: A.sectors(M.toric_code_cylinder(Ly, 2 if Ly % 2 else 1, hz=0.2, hx=0.2, mu=0.0), chis, sweeps=20)
            for Ly, chis in LOOP_CHI.items()}
    record("tee_toric_loopfield_sectors", **sector_record(data))
    assert all(s.stages[0]["prepared"]["model_hash"] != s.spec.hash() and s.spec.params["mu"] == 0
               for d in data.values() for s in d.values())
    r = A.tee(data)
    record("tee_toric_loopfield", result={str(k): v for k, v in r.items()})
    for lab, d in r.items():
        for kind in ("vn", "renyi2"):
            assert abs(d[kind]["gamma"] - LN2) <= d[kind]["error"] < 0.05, (lab, kind, d[kind])


def generic_field(spec, g):
    """The toric code with a field g on every edge along both axes: no loop is conserved any more."""
    spec.terms = spec.terms + [(complex(-2 * g), (("Sx", i),)) for i in range(spec.N)]
    spec.name = spec.name.replace("toric_code_", "toric_code_generic_")
    return spec


@pytest.mark.tier1
def test_tee_toric_code_generic_field(record):
    """A field along x and z on every edge (g = 0.1): H conserves no loop, so nothing pins a sector. Each sector is
    prepared on the pinned loop-preserving model at the first chi (``solve(prepare=anyons.pinned(...))``) and every
    recorded stage runs under the full H; its loops keep their sign (dressed) at every stage the extrapolation uses, and
    gamma = ln 2 within its own bar, from Ly = 3 (a 2-column cell), 4 and 5 (2 columns), both entropies. Released at
    chi = 32, Ly = 5 lost the sector (b8d0ddd; <W_x> = 1e-5, then either sign at chi 64); released at 64 it holds."""
    g, data = 0.1, {}
    for Ly, chis in GENERIC_CHI.items():
        nc = 2 if Ly % 2 else 1
        data[Ly] = {}
        for lab, (sp, st) in A.starts(M.toric_code_cylinder(Ly, nc, hz=g, hx=g, mu=0.0)).items():
            full = generic_field(M.toric_code_cylinder(Ly, nc, hz=g, hx=g, mu=0.0, sectors=lab), g)
            data[Ly][lab] = A.solve(full, lab, chis, start=st, prepare=A.pinned(sp, lab), sweeps=20)
    record("tee_toric_generic_sectors", g=g, **sector_record(data))
    bad = {(Ly, lab): s.purity for Ly, d in data.items() for lab, s in d.items()
           if not (s.purity.get("label_ok") and s.purity.get("stages_ok"))}
    assert not bad, bad
    r = A.tee(data)
    record("tee_toric_generic", g=g, result={str(k): v for k, v in r.items()})
    for lab, d in r.items():
        for kind in ("vn", "renyi2"):
            assert abs(d[kind]["gamma"] - LN2) <= d[kind]["error"] < 0.05, (lab, kind, d[kind])


@pytest.mark.tier1
@pytest.mark.parametrize("build,chi,Ly", [(M.toric_code_cylinder, 64, 4), (M.kagome_toric_code_cylinder, 64, 4)])
def test_modular_matrices_toric_code(build, chi, Ly, record):
    """T = diag(1, 1, 1, -1) to 1e-6 and the exact S, inferred and measured on the Ly x Ly torus: by 90-degree rotation
    on the square lattice, by 60 degrees on the kagome one."""
    secs = A.sectors(build(Ly, 1, hz=0.05, hx=0.05, mu=0.0), [chi, 2 * chi], sweeps=20)
    r = A.modular(secs, direct={"nsamples": 2000})
    record("modular_toric", lattice=build.__name__, Ly=Ly, T=[[z.real, z.imag] for z in r["T"]], S=np.abs(r["S"]),
           S_re=r["S"].real, S_error=r["S_error"], closed=r["direct"]["closed"], d={str(k): v for k, v in r["d"].items()},
           M=np.abs(r["direct"]["M"]), mp={str(k): s.mp for k, s in secs.items()},
           h_error={str(k): v for k, v in r["h_error"].items()})
    assert r["labels"] == [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    assert np.abs(r["T"] - np.array([1, 1, 1, -1])).max() < 1e-6
    assert np.array_equal(r["S_inferred"], TORIC_S) and r["S_kind"] == "measured"
    assert r["S_error"].max() < 0.1 and (np.abs(r["S"] - TORIC_S) < 4 * r["S_error"] + 1e-6).all(), (r["S"], r["S_error"])


def hofstadter(Ly, phi=0.0):
    """Hard-core bosons (up spins) hopping on a square-lattice cylinder with 1/4 flux quantum per plaquette, at one boson
    per 8 sites: the nu = 1/2 bosonic Laughlin state. Cell: 4 columns."""
    def s(x, y):
        return x * Ly + y % Ly
    terms = []
    for x in range(4):
        for y in range(Ly):
            for to, ph in ((s(x + 1, y), 0.0), (s(x, y + 1), math.pi / 2 * x + (phi if y == Ly - 1 else 0.0))):
                c = -np.exp(1j * ph)
                terms += [(c, (("Sp", to), ("Sm", s(x, y)))), (np.conj(c), (("Sm", to), ("Sp", s(x, y))))]
    Ty = [x * Ly + (y + 1) % Ly for x in range(4) for y in range(Ly)]
    lat = {"kind": "square", "boundary": "infinite_cylinder", "Ly": Ly, "ncol": 4, "sites_per_column": Ly, "Ty": Ty}
    return M.ModelSpec(N=4 * Ly, terms=terms, symmetry=["U1:Sz"], lattice=lat, bc="infinite", name=f"hofstadter{Ly}")


@pytest.mark.tier1
def test_flux_ramp_laughlin_pump(record):
    """One flux quantum through a nu = 1/2 bosonic Laughlin cylinder moves half a boson (S^z = 1/2) and turns the vacuum
    sector into the semion sector; two quanta move a whole boson and return to the start state."""
    Ly = 4
    sz = [-0.5] * (4 * Ly)
    sz[0] = sz[2 * Ly + 2] = 0.5
    s0 = A.solve(hofstadter(Ly), (1,), [48], start=sz, sweeps=60)
    r = A.flux_ramp(lambda phi: hofstadter(Ly, phi), s0.psi, nphi=16, chi=48, phi_end=4 * math.pi, sweeps=20)
    rows = r["rows"]
    record("laughlin_pump", rows=rows, mp0=s0.mp, purity=s0.purity)
    half, full = rows[8], rows[16]
    assert abs(abs(half["sz_pumped"]) - 0.5) < 1e-3 and abs(half["E"] - rows[0]["E"]) < 1e-7 and half["overlap"] < 0.9
    assert abs(abs(full["sz_pumped"]) - 1.0) < 1e-3 and full["overlap"] > 1 - 1e-4


# Exact diagonalization by QED_Spin (https://github.com/ze-bang/QED_Spin): ground-state energies of 2S^z = 0 of the BFG
# model (J = 1, Delta = 1.5) on the 18-site kagome torus Lx = 2, Ly = 3 with the flux phi on the seam bonds (the flux
# spread over every bond gives the same levels to 3e-14)
T2_TWIST = {0.0: -10.607924712029936, 1.0: -10.605868716350065, 2.0: -10.601581832347922,
            math.pi: -10.598959072803428}


@pytest.mark.tier1
@pytest.mark.parametrize("phi", [1.0, 2.0, math.pi, 2 * math.pi])
def test_twisted_bfg_torus_against_t2(phi, record):
    """DMRG (TeNPy, complex) and the suite's ED of the twisted 18-site BFG torus against QED_Spin's ED to 1e-9; phi = 2 pi gives
    the phi = 0 energy."""
    from dmrg_suite.backends import chi_ramp
    lat = L.kagome(2, 3, "torus", nshells=1)
    spec = M.bfg_kagome(lat, 1.0, 1.5, phi=phi)
    ref = T2_TWIST[0.0 if phi > 6 else phi]
    e_ed = float(ed.ground_state(spec, twoSz=0)[0])
    sch = chi_ramp(512, chi0=64, final_sweeps=8, sweeps_per_stage=2, solver_tol=1e-12, cutoff=1e-14)
    gs, _, _ = run.ground_state(spec, "tenpy", sch, symmetry="U1:Sz", sector=0)
    record("twist_t2", phi=phi, E_dmrg=gs.energy, E_ed=e_ed, E_t2=ref, dE=gs.energy - ref)
    assert abs(e_ed - ref) < 1e-10 and abs(gs.energy - ref) < 1e-9, (gs.energy, e_ed, ref)


@pytest.mark.tier1
def test_ring_cylinder_sectors(record):
    """The ring model on the Ly = 4 cylinder: both winding parities from their start states and, for each, the flux
    quantum by the exact gauge rotation: four states, each a single sector whose winding parity matches its label; the
    flux state has the same energy and Schmidt values. The BFG model's flux ramp runs
    (a few steps at small chi; the numbers are recorded, not judged)."""
    secs = A.sectors(M.bfg_ring_cylinder(4, 2), [32, 64], flux=True, sweeps=20)
    record("ring_sectors", sectors={str(k): s.to_dict() for k, s in secs.items()})
    assert sorted(secs) == [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for lab, s in secs.items():
        assert not s.purity["superposition"] and s.purity["label_ok"], (lab, s.purity)
        if lab[1] == -1:
            base = secs[(lab[0], 1)]
            assert s.flux["method"] == "gauge" and "distinct" in s.flux   # the overlap per cell is recorded, not judged
            assert abs(s.stages[-1]["E"] - base.stages[-1]["E"]) < 1e-12
            assert np.allclose(sorted(s.psi.get_SL(0)), sorted(base.psi.get_SL(0)), atol=1e-12)
    b = A.sectors(M.bfg_cylinder(4, 2, Delta=8.0), [24], flux=True, nphi=4, sweeps=10, only=[(1,)])
    rows = b[(1, -1)].flux["rows"]
    record("bfg_ramp_smoke", rows=rows, sectors={str(k): s.to_dict() for k, s in b.items()})
    assert len(rows) == 5 and b[(1, -1)].flux["method"] == "ramp" and rows[-1]["phi"] == 2 * math.pi
