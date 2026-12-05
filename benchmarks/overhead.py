"""Overhead of the suite against the same run written directly for the engine.

One run per call, appended to --out as one JSON line. Arms:
  suite  run.ground_state(spec, ...) with a result file written (model checks, MPO build, sweeps, provenance, I/O)
  raw    the same Hamiltonian (same bond list, site order and start state) and the same sweep parameters, written
         directly against TeNPy (CouplingMPOModel + TwoSiteDMRGEngine) or block2 (DMRGDriver, one dmrg() call)
The timed span is from model construction to the final energy (imports excluded; they are the same for both). The
overhead is (suite - raw) / raw of that span, from runs on the same node. block2 starts from a random state: every arm
gives block2 the generator seed the library uses for --seed (``block2_seed``: the seed itself, but a fixed nonzero seed
for 0, which block2 reads as "seed from the clock"), so all arms start from the same state and follow the same sweeps;
versions of the suite before 0.1.0 passed the schedule's seed unchanged, so they get that generator seed as the
schedule's seed.

  python benchmarks/overhead.py tri_yc6 tenpy-u1 suite --chis 256,512,1024 --threads 16 --out over.jsonl
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _record import append, machine, peak_rss_gb  # noqa: E402
from models import MODES, bonds as make_bonds, spec as make_spec  # noqa: E402

SEED0 = 24301     # the generator seed the library gives block2 for seed 0 (dmrg_suite.backends.block2_backend.SEED0)


def raw_tenpy(N, bonds, chis, mixer_sweeps, mixer, cutoff, solver_tol, threads):
    from tenpy.algorithms import dmrg
    from tenpy.models.lattice import Chain
    from tenpy.models.model import CouplingMPOModel
    from tenpy.networks.mps import MPS
    from tenpy.networks.site import SpinHalfSite

    class Heisenberg(CouplingMPOModel):
        def init_sites(self, p):
            return SpinHalfSite("Sz")

        def init_lattice(self, p):
            return Chain(N, self.init_sites(p), bc="open", bc_MPS="finite")

        def init_terms(self, p):
            for i, j, J in bonds:
                self.add_coupling_term(J, i, j, "Sz", "Sz")
                self.add_coupling_term(0.5 * J, i, j, "Sp", "Sm")
                self.add_coupling_term(0.5 * J, i, j, "Sm", "Sp")

    t0 = time.time()
    model = Heisenberg({})
    psi = MPS.from_product_state(model.lat.mps_sites(), ["up", "down"] * (N // 2), bc="finite")
    n = len(chis)
    params = {"trunc_params": {"chi_max": max(chis), "svd_min": cutoff}, "chi_list": dict(enumerate(chis)),
              "mixer": bool(mixer_sweeps) or None,
              "mixer_params": {"amplitude": mixer, "decay": 1.0, "disable_after": max(mixer_sweeps, 1)},
              "max_sweeps": n - 1, "min_sweeps": n - 1, "max_E_err": 0.0, "max_S_err": 0.0,
              "lanczos_params": {"E_tol": solver_tol}}
    eng = dmrg.TwoSiteDMRGEngine(psi, model, params)
    t1 = time.time()
    E, _ = eng.run()
    t2 = time.time()
    tt = eng.sweep_stats["time"]
    return float(E), t2 - t0, t2 - t1, [float(tt[k] - (tt[k - 1] if k else 0.0)) for k in range(len(tt))], \
        int(max(model.H_MPO.chi))


def raw_block2(N, bonds, chis, mixer_sweeps, mixer, cutoff, solver_tol, threads, su2, seed=0):
    from pyblock2.driver.core import DMRGDriver, MPOAlgorithmTypes, SymmetryTypes
    scratch = tempfile.mkdtemp(prefix="raw_b2_", dir=os.environ.get("DMRG_SUITE_SCRATCH"))
    t0 = time.time()
    drv = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SU2 if su2 else SymmetryTypes.SGB, n_threads=threads,
                     stack_mem=int(float(os.environ.get("DMRG_SUITE_B2_MEM_GB", "4")) * 1024 ** 3))
    drv.initialize_system(n_sites=N, heis_twos=1, heis_twosz=0, spin=0)
    b = drv.expr_builder()
    for i, j, J in bonds:
        if su2:
            b.add_term("(T+T)0", [i, j], -np.sqrt(3) / 2 * J)
        else:
            b.add_term("ZZ", [i, j], J)
            b.add_term("PM", [i, j], 0.5 * J)
            b.add_term("MP", [i, j], 0.5 * J)
    expr = b.finalize(adjust_order=False) if su2 else b.finalize(adjust_order=True, fermionic_ops="")
    mpo = drv.get_mpo(expr, algo_type=MPOAlgorithmTypes.FastBipartite, iprint=0)
    drv.bw.b.Random.rand_seed(seed if seed else SEED0)     # as the library does (block2_seed)
    ket = drv.get_random_mps(tag="KET", bond_dim=min(chis[0], 16), nroots=1)
    half = [(c, mixer if k < mixer_sweeps else 0.0) for k, c in enumerate(chis) for _ in (0, 1)]
    t1 = time.time()
    E = drv.dmrg(mpo, ket, n_sweeps=len(half), bond_dims=[c for c, _ in half], noises=[x for _, x in half],
                 thrds=[solver_tol] * len(half), cutoff=cutoff ** 2, iprint=0, tol=0.0)
    t2 = time.time()
    return float(E), t2 - t0, t2 - t1, None, None


p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("mode", choices=sorted(MODES))
p.add_argument("arm", choices=["suite", "raw"])
p.add_argument("--chis", default="256,512,1024")
p.add_argument("--mixer-sweeps", type=int)
p.add_argument("--mixer", type=float, default=1e-5)
p.add_argument("--solver-tol", type=float, default=1e-10)
p.add_argument("--cutoff", type=float, default=1e-12)
p.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "1")))
p.add_argument("--seed", type=int, default=0)
p.add_argument("--label", default="")
p.add_argument("--out", required=True)
a = p.parse_args()

backend, sym = MODES[a.mode]
chis = [int(c) for c in a.chis.split(",")]
ms = a.mixer_sweeps if a.mixer_sweeps is not None else max(len(chis) - 1, 0)
if backend == "tenpy":                 # engine imports before the timed span, for both arms
    import tenpy.algorithms.dmrg, tenpy.models.model, tenpy.networks.mps  # noqa: E401,F401
else:
    import pyblock2.driver.core  # noqa: F401
rec = {"record": "overhead", "label": a.label, "model": a.model, "mode": a.mode, "arm": a.arm, "chis": chis,
       "mixer_sweeps": ms, "seed": a.seed, **machine(a.threads)}
if a.arm == "suite":
    import dmrg_suite
    from dmrg_suite import provenance, run
    from dmrg_suite.backends import Schedule
    seed = a.seed if hasattr(dmrg_suite, "__version__") else (a.seed or SEED0)     # see the module docstring
    out = Path(tempfile.mkdtemp(prefix="over_", dir=os.environ.get("DMRG_SUITE_SCRATCH"))) / "r.h5"
    t0 = time.time()
    spec = make_spec(a.model)
    sch = Schedule(chi=chis, mixer=a.mixer, mixer_sweeps=ms, cutoff=a.cutoff, solver_tol=a.solver_tol, seed=seed)
    gs, _, prov = run.ground_state(spec, backend, sch, symmetry=sym, threads=a.threads, out=out, allow_dirty=True)
    t2 = time.time()
    rec.update(energy=gs.energy, span_s=t2 - t0, engine_s=sum(s["wall_s"] for s in gs.sweeps),
               sweep_wall_s=[s["wall_s"] for s in gs.sweeps], mpo_bond_dim=gs.extra.get("mpo_bond_dim"),
               suite_commit=prov["suite_commit_short"], suite_version=prov.get("suite_version"),
               backend_version=gs.backend_version)
else:
    N = make_spec(a.model).N
    bl = make_bonds(a.model)
    if backend == "tenpy":
        E, span, eng, sweeps, mpo_chi = raw_tenpy(N, bl, chis, ms, a.mixer, a.cutoff, a.solver_tol, a.threads)
    else:
        E, span, eng, sweeps, mpo_chi = raw_block2(N, bl, chis, ms, a.mixer, a.cutoff, a.solver_tol, a.threads,
                                                   su2=sym == "SU2", seed=a.seed)
    rec.update(energy=E, span_s=span, engine_s=eng, sweep_wall_s=sweeps, mpo_bond_dim=mpo_chi)
rec["peak_rss_gb"] = peak_rss_gb()
append(a.out, rec)
