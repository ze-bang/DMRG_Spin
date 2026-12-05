"""The ITensorMPS backend on the CPU (``itensors``) and on an NVIDIA GPU (``itensors-gpu``).

Tier 0 for the backend: the translator (ModelSpec -> ITensors OpSum) against the suite's dense ED matrix element
by element (every operator, complex couplings, same-site products in the order "rightmost acts first", spin 1);
ground states against ED to 1e-9 on chains, spin 1, complex couplings, no symmetry and the
16-site triangular YC4 cylinder; observables; real-time TDVP against exact evolution; cross-backend agreement on the
24-site YC4 cylinder at chi 512 to 1e-7 (TeNPy, block2, ITensors CPU and GPU, dense and U(1)); provenance (Manifest
hash, GPU name) and the Julia driver's standalone suite HDF5.

Julia rows need ``DMRG_SUITE_JULIA`` (or julia on PATH) and the Julia project in dmrg_suite/backends/itensors
instantiated; GPU rows need ``DMRG_SUITE_GPU=1`` and an NVIDIA GPU. To make sure nothing was skipped, run with
``-rs`` and check that no row reports a skip.
"""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from dmrg_suite import ed, lattice as L, model as M, provenance, run
from dmrg_suite.backends import Unsupported, chi_ramp, get_backend
from dmrg_suite.model import ModelSpec

HAVE_JULIA = bool(os.environ.get("DMRG_SUITE_JULIA") or shutil.which("julia"))
HAVE_GPU = os.environ.get("DMRG_SUITE_GPU") == "1"
needs_julia = pytest.mark.skipif(not HAVE_JULIA, reason="no julia (set DMRG_SUITE_JULIA)")
needs_gpu = pytest.mark.skipif(not (HAVE_JULIA and HAVE_GPU), reason="no GPU (set DMRG_SUITE_GPU=1 on a GPU node)")
pytestmark = [pytest.mark.itensors, pytest.mark.julia, needs_julia]
DEVICES = ["itensors", pytest.param("itensors-gpu", marks=[pytest.mark.gpu, needs_gpu])]
TOL = 1e-9


# ---- specs ------------------------------------------------------------------------------------------------------
def every_op_spec(N=6, seed=3):
    """Hermitian spin-1/2 spec with Sx, Sy, Sz, Sp, Sm, Id, complex couplings, three-body terms and same-site
    products whose order matters: i c (Sx Sy - Sy Sx) on one site is -c Sz there, +c Sz if the order were reversed."""
    rng = np.random.default_rng(seed)
    t = []
    for i in range(N - 1):
        j = i + 1
        a, b, c = rng.normal(size=3)
        t += [(a, (("Sx", i), ("Sy", j))), (b, (("Sy", i), ("Sz", j))), (c, (("Sz", i), ("Sx", j)))]
        z = complex(*rng.normal(size=2))
        t += [(z, (("Sp", i), ("Sm", j))), (np.conj(z), (("Sm", i), ("Sp", j)))]
        t += [(0.3, (("Id", i), ("Sz", j)))]
    for i in range(N - 2):
        t += [(rng.normal(), (("Sx", i), ("Sz", i + 1), ("Sy", i + 2)))]
    for i in range(N):
        c = rng.normal()
        t += [(1j * c, (("Sx", i), ("Sy", i))), (-1j * c, (("Sy", i), ("Sx", i)))]     # = -c Sz_i
        t += [(rng.normal(), (("Sz", i), ("Sz", i)))]                                     # constant
        t += [(rng.normal(), (("Sp", i), ("Sm", i), ("Sz", (i + 1) % N)))]                # projector x Sz
    t += [(0.7, (("Sx", 0), ("Sx", 0), ("Sz", 3)))]                                       # Sx^2 = 1/4
    return ModelSpec(N=N, terms=[(complex(c), ops) for c, ops in t], name="every_op")


def spin1_spec(N=4):
    t = []
    for i in range(N - 1):
        t += [(1.0, (("Sx", i), ("Sx", i + 1))), (0.8, (("Sy", i), ("Sy", i + 1))), (1.3, (("Sz", i), ("Sz", i + 1)))]
    t += [(0.4, (("Sx", 0),)), (-0.3, (("Sy", 2),)), (0.2, (("Sz", 1), ("Sx", 3)))]
    return ModelSpec(N=N, terms=[(complex(c), o) for c, o in t], sites={"type": "spin", "S": 1.0}, name="spin1_mix")


def with_terms(spec, extra, name, symmetry=None):
    return ModelSpec(N=spec.N, terms=list(spec.terms) + [(complex(c), o) for c, o in extra], sites=spec.sites,
                     symmetry=list(spec.symmetry if symmetry is None else symmetry), lattice=spec.lattice,
                     params=spec.params, name=name)


def gs_cases():
    chain12 = M.j_xxz(L.chain(12), (1.0,), 1.0)
    xxz10 = with_terms(M.j_xxz(L.chain(10), (1.0,), 0.5), [(0.3 * (-1) ** i, (("Sz", i),)) for i in range(10)],
                       "xxz10_staggered", ["U1:Sz"])
    s1 = ModelSpec(N=8, terms=M.xxz_terms(L.chain(8).bonds[1], 1.0, 1.0), sites={"type": "spin", "S": 1.0},
                   symmetry=["U1:Sz"], name="spin1_heisenberg_8")
    dm = with_terms(M.j_xxz(L.chain(10), (1.0,), 1.0),
                    [(c, o) for i in range(9) for c, o in ((0.4, (("Sx", i), ("Sy", i + 1))),
                                                           (-0.4, (("Sy", i), ("Sx", i + 1))))],
                    "dm_chain_10", ["U1:Sz"])
    tfim = ModelSpec(N=12, terms=[(complex(-4.0), (("Sz", i), ("Sz", i + 1))) for i in range(11)]
                     + [(complex(-2 * 0.9), (("Sx", i),)) for i in range(12)], name="tfim_12_g0.9")
    rnd = every_op_spec(8, seed=5)
    tri = M.j_xxz(L.triangular(4, 4), (1.0, 0.125), 1.0)
    return {"heis_chain_12": (chain12, "U1:Sz", 0), "xxz10_s2": (xxz10, "U1:Sz", 2), "spin1_8": (s1, "U1:Sz", 0),
            "dm_chain_10": (dm, "U1:Sz", 0), "tfim_12": (tfim, "none", 0), "every_op_8": (rnd, "none", 0),
            "tri_yc4_16": (tri, "U1:Sz", 0), "tri_yc4_16_dense": (tri, "none", 0)}


CASES = gs_cases()


def ed_energy(spec, sym, sector):
    return float(ed.ground_state(spec, twoSz=sector if sym == "U1:Sz" else None)[0])


# ---- the translator ---------------------------------------------------------------------------------------------
@pytest.mark.tier0
@pytest.mark.parametrize("name", ["every_op", "spin1"])
def test_translator_dense_matches_ed(name):
    spec = {"every_op": every_op_spec, "spin1": spin1_spec}[name]()
    H_ed = ed.hamiltonian(spec, None)[0].toarray()
    H_jl = get_backend("itensors").dense_hamiltonian(spec)
    assert H_jl.shape == H_ed.shape
    assert np.max(np.abs(H_jl - H_jl.conj().T)) < 1e-13
    assert np.max(np.abs(H_jl - H_ed)) < 1e-12


def test_same_site_products_need_spin_half():
    spec = ModelSpec(N=3, terms=[(1.0 + 0j, (("Sz", 0), ("Sz", 0), ("Sz", 1)))], sites={"type": "spin", "S": 1.0})
    with pytest.raises(Unsupported):
        get_backend("itensors").dense_hamiltonian(spec)


# ---- ground states ------------------------------------------------------------------------------------------------
@pytest.mark.tier0
@pytest.mark.parametrize("backend", DEVICES)
@pytest.mark.parametrize("case", list(CASES))
def test_ground_state_against_ed(backend, case):
    spec, sym, sector = CASES[case]
    sch = chi_ramp(256, chi0=16, final_sweeps=6, solver_tol=1e-12)
    gs, _, _ = run.ground_state(spec, backend, sch, symmetry=sym, sector=sector)
    E = ed_energy(spec, sym, sector)
    assert abs(gs.energy - E) <= TOL * max(1.0, abs(E)), (gs.energy, E)
    assert abs(gs.sweeps[-1]["energy"] - E) <= 1e-8 * max(1.0, abs(E))
    assert [r["chi"] <= c for r, c in zip(gs.sweeps, sch.chi)] == [True] * len(sch.chi)
    complex_model = any(abs(np.imag(c)) > 1e-14 for c, _ in M.canonical_terms(spec)[0])
    assert gs.extra["eltype"] == ("ComplexF64" if complex_model else "Float64")
    assert gs.extra["qns"] == (sym == "U1:Sz")
    assert ("CuArray" in gs.extra["storage"]) == (backend == "itensors-gpu")


@pytest.mark.tier0
@pytest.mark.parametrize("backend", DEVICES)
def test_observables_against_ed(backend):
    spec, sym, sector = CASES["xxz10_s2"]
    gs, obs, _ = run.ground_state(spec, backend, chi_ramp(64, chi0=16, final_sweeps=6, solver_tol=1e-12),
                                  symmetry=sym, sector=sector, measure=["Sz", "SzSz", "variance"])
    w, v, states = ed.ground_state(spec, twoSz=sector, vectors=True)
    p = np.abs(v[:, 0]) ** 2
    z = np.stack([0.5 - ((states >> s) & 1) for s in range(spec.N)])
    assert np.max(np.abs(obs["Sz"] - z @ p)) < 1e-7
    assert np.max(np.abs(obs["SzSz"] - ed.szsz(spec, v[:, 0], states))) < 1e-7
    assert abs(obs["variance"]) < 1e-9


def test_unsupported_is_an_error():
    be = get_backend("itensors")
    with pytest.raises(Unsupported):
        be.check(M.j_xxz(L.chain(6), (1.0,), 1.0), "SU2")
    with pytest.raises(Unsupported):
        be.check(M.xxz_chain_infinite(), "U1:Sz")
    with pytest.raises(Unsupported):
        run.ground_state(M.j_xxz(L.chain(6), (1.0,), 1.0), "itensors", chi_ramp(16), measure=["string"])


# ---- time evolution -----------------------------------------------------------------------------------------------
def exact_sz_t(spec0, spec1, times, sector=0):
    """<S^z_i(t)> after a quench: ground state of spec0, evolved with spec1 (dense, one S^z sector)."""
    w0, v0, states = ed.ground_state(spec0, twoSz=sector, vectors=True)
    H1 = ed.hamiltonian(spec1, sector)[0].toarray()
    w, V = np.linalg.eigh(H1)
    c = V.conj().T @ v0[:, 0]
    z = np.stack([0.5 - ((states >> s) & 1) for s in range(spec0.N)])
    out = []
    for t in times:
        psi = V @ (np.exp(-1j * w * t) * c)
        out.append(z @ (np.abs(psi) ** 2))
    return np.array(out)


@pytest.mark.tier0
@pytest.mark.parametrize("backend", DEVICES)
def test_tdvp_quench_against_exact(backend):
    """Ground state of the XXZ chain at Delta = 2 with a staggered field, evolved with Delta = 0.5 and a random field
    (L = 10, chi 64 >= the full 32): TDVP at full bond dimension is exact up to the Krylov tolerance."""
    rng = np.random.default_rng(7)
    spec0 = with_terms(M.j_xxz(L.chain(10), (1.0,), 2.0), [(0.5 * (-1) ** i, (("Sz", i),)) for i in range(10)],
                       "xxz10_D2_stag", ["U1:Sz"])
    spec1 = with_terms(M.j_xxz(L.chain(10), (1.0,), 0.5), [(h, (("Sz", i),)) for i, h in enumerate(rng.normal(size=10))],
                       "xxz10_D0.5_rand", ["U1:Sz"])
    be = get_backend(backend)
    gs = be.ground_state(spec0, chi_ramp(64, chi0=16, final_sweeps=6, solver_tol=1e-12), symmetry="U1:Sz")
    times = [0.0, 0.5, 1.0, 2.0, 3.0]
    res = be.evolve(spec1, times, dt=0.05, chi=64, psi=gs, symmetry="U1:Sz")
    ref = exact_sz_t(spec0, spec1, times)
    assert np.max(np.abs(res["Sz"] - ref)) < 1e-8
    assert np.max(np.abs(res["norm"] - 1)) < 1e-9


@pytest.mark.parametrize("backend", DEVICES)
def test_tdvp_from_product_state(backend):
    """Neel start (bond dimension 1): two-site TDVP grows chi; recorded, with the error against exact evolution, as
    the size of the projection error while chi grows (bar 1e-3 at dt = 0.02)."""
    spec = M.j_xxz(L.chain(10), (1.0,), 0.5)
    times = [0.0, 0.5, 1.0, 2.0]
    res = get_backend(backend).evolve(spec, times, dt=0.02, chi=64, init=[0.5, -0.5] * 5, symmetry="U1:Sz")
    # exact: the Neel state is basis code 0b1010101010 (site k down for odd k)
    states = ed.basis(10, 2, 0)
    H = ed.hamiltonian(spec, 0)[0].toarray()
    w, V = np.linalg.eigh(H)
    psi0 = np.zeros(len(states))
    psi0[np.searchsorted(states, sum(1 << k for k in range(1, 10, 2)))] = 1
    c = V.T @ psi0
    z = np.stack([0.5 - ((states >> s) & 1) for s in range(10)])
    ref = np.array([z @ np.abs(V @ (np.exp(-1j * w * t) * c)) ** 2 for t in times])
    err = float(np.max(np.abs(res["Sz"] - ref)))
    print(f"TDVP from Neel, {backend}: max |dSz| = {err:.2e}, chi {res['chi'].tolist()}")
    assert np.allclose(res["Sz"][0], [0.5, -0.5] * 5)
    assert err < 1e-3


# ---- cross-backend agreement on the 24-site cylinder ---------------------------------------------------------------
@pytest.mark.slow
def test_cross_backend_24_site_cylinder_cpu():
    spec = M.j_xxz(L.triangular(6, 4), (1.0, 0.125), 1.0)
    rows, spread = run.cross_backend(spec, chi_ramp(512, chi0=32, final_sweeps=3), tol=1e-7,
                                     threads=int(os.environ.get("DMRG_SUITE_TEST_THREADS", len(os.sched_getaffinity(0)))),
                                     pairs=[("tenpy", "U1:Sz"), ("block2", "U1:Sz"), ("itensors", "U1:Sz")])
    print(json.dumps(rows))
    assert spread < 1e-7


@pytest.mark.slow
@pytest.mark.gpu
@needs_gpu
def test_cross_backend_24_site_cylinder_gpu():
    spec = M.j_xxz(L.triangular(6, 4), (1.0, 0.125), 1.0)
    rows, spread = run.cross_backend(spec, chi_ramp(512, chi0=32, final_sweeps=3), tol=1e-7, threads=4,
                                     pairs=[("block2", "U1:Sz"), ("itensors-gpu", "U1:Sz"), ("itensors-gpu", "none")])
    print(json.dumps(rows))
    assert spread < 1e-7


# ---- provenance and files -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("backend", DEVICES)
def test_provenance_records_julia(backend, tmp_path):
    import h5py
    spec = M.j_xxz(L.chain(8), (1.0,), 1.0)
    out = tmp_path / "r.h5"
    gs, obs, rec = run.ground_state(spec, backend, chi_ramp(16, chi0=8), measure=["Sz"], out=out, allow_dirty=True)
    with h5py.File(out) as f:
        prov = json.loads(f.attrs["provenance"])
        assert prov["backend"] == backend
        assert "manifest" in prov["backend_version"] and "ITensorMPS" in prov["backend_version"]
        if backend == "itensors-gpu":
            assert "CUDA.jl" in prov["backend_version"]
        assert set(provenance.REQUIRED_KEYS) <= set(prov)
        assert {"energy", "max_discarded_weight", "chi", "wall_s", "device_mem_bytes", "state_env_bytes",
                "pool_used_bytes"} <= set(f["sweeps"])
        held = f["sweeps"]["state_env_bytes"][()]
        pool = f["sweeps"]["pool_used_bytes"][()]
        dev = f["sweeps"]["device_mem_bytes"][()]
        assert np.allclose(f["observables"]["Sz"][()], obs["Sz"])
    # memory DMRG holds (MPS + MPO + environments): at least the final MPS's elements (8-byte reals)
    mps_bytes = 8 * sum(min(2 ** k, 2 ** (8 - k), 16) * min(2 ** (k + 1), 2 ** (7 - k), 16) * 2 for k in range(8))
    assert held.min() > 0 and gs.extra["peak_state_env_bytes"] == held.max() >= mps_bytes / 4, (held, mps_bytes)
    if backend == "itensors-gpu":
        assert (pool > 0).all() and (held <= dev).all(), (held, pool, dev)
    else:
        assert (pool == -1).all() and (dev == -1).all()
    side = json.loads(out.with_suffix(".json").read_text())
    assert side["extra"]["device"] == ("gpu" if backend == "itensors-gpu" else "cpu")
    assert side["extra"]["model_hash"] == spec.hash()


@pytest.mark.tier0
def test_julia_driver_writes_suite_hdf5(tmp_path):
    """The Julia package alone (no Python in the loop): a "run" job writes the suite's result schema."""
    import h5py
    from dmrg_suite.backends.itensors_backend import JL_DIR
    spec = M.j_xxz(L.chain(10), (1.0,), 1.0)
    spec.save(tmp_path / "spec.json")
    out = tmp_path / "run.h5"
    job = {"verb": "run", "spec": str(tmp_path / "spec.json"), "symmetry": "U1:Sz", "sector": 0,
           "allow_dirty": True, "out": str(out), "result": str(tmp_path / "res.json"),
           "schedule": chi_ramp(64, chi0=16, final_sweeps=6, solver_tol=1e-12).to_dict()}
    (tmp_path / "job.json").write_text(json.dumps(job))
    julia = os.environ.get("DMRG_SUITE_JULIA", "julia")
    p = subprocess.run([julia, f"--project={JL_DIR}", "--startup-file=no", str(JL_DIR / "driver.jl"),
                        str(tmp_path / "job.json")], capture_output=True, text=True, timeout=1800)
    assert p.returncode == 0, p.stderr[-3000:]
    with h5py.File(out) as f:
        assert f.attrs["schema"] == provenance.SCHEMA
        prov = json.loads(f.attrs["provenance"])
        assert set(provenance.REQUIRED_KEYS) <= set(prov)
        assert prov["suite_version"] == provenance.suite_version()
        assert prov["model_hash"] == spec.hash()
        assert f.attrs["model"] == spec.to_json()
        assert abs(f.attrs["energy"] - ed_energy(spec, "U1:Sz", 0)) < TOL
        assert len(f["sweeps"]["energy"]) == len(job["schedule"]["chi"])
    assert json.loads(out.with_suffix(".json").read_text())["schema"] == provenance.SCHEMA
