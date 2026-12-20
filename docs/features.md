# Features beyond finite ground states

Each table lists a piece, where it lives, and the test that fences it. Tests marked tier 0 run in minutes; tier 1
rows are exact-result checks that take longer ([validation.md](validation.md)).

## Infinite MPS (iDMRG) and cylinders

```python
from dmrg_suite import model, infinite, run
from dmrg_suite.backends import Schedule
spec = model.xxz_chain_infinite(cell=2)                         # an infinite spec: N = MPS unit cell
gs, _, _ = run.ground_state(spec, "tenpy", Schedule(chi=[128] * 60, mixer_sweeps=30, E_tol=1e-12))
gs.energy                                                       # energy per site
infinite.transfer_spectrum(gs.psi, dsz=(0, 1), cell_length=2)  # eta and xi by Delta S^z sector
```

| Piece | Where | Checked by |
|---|---|---|
| Infinite ModelSpec (`bc = "infinite"`, N = unit cell, terms reach into later cells); `to_infinite` cuts a cell out of a spec built on a long strip (and checks the next cell agrees); `tile` wraps it onto a ring for ED. Finite specs keep their JSON and hash | `dmrg_suite/model.py` | `tests/test_s2.py`: `test_finite_spec_hash_unchanged_since_s1`, `test_cell_cut_and_tiling_agree_with_direct_builds` |
| Kagome bow-ties (counter-clockwise triangles), winding cuts, plaquettes of a cell; minimum-image orientation | `dmrg_suite/lattice.py` | `test_kagome_bowties_cuts_and_cell_counts` |
| iDMRG on TeNPy: per-check records (energy per site, discarded weight, chi, entropy), convergence stops (`E_tol`, `S_tol`), `degeneracy_tol`, warm start (`psi0`), engine-native options (`raw_options`) | `dmrg_suite/backends/tenpy_backend.py` | Bethe-ansatz energy, AKLT (tier 1) |
| Transfer-matrix spectrum and correlation lengths by Delta S^z sector | `dmrg_suite/infinite.py` | AKLT: eta = -1/3 per site in Delta S^z = 0 and 1 |
| Momentum polarization (h_a - c/24 mod 1) with its diagnostics (overlap, U^Ly check, abs Tr rho U); string and plaquette expectation values | `dmrg_suite/infinite.py` | toric code, all four flux sectors, Ly = 4 and 6 |
| Central charge from entanglement scaling, S = (c/6) ln xi + const | `dmrg_suite/infinite.py` | Heisenberg and XX chains (c = 1) |
| Toric code on an infinite cylinder with loop-preserving fields and sector pins | `model.toric_code_cylinder` | `test_toric_code_loops_commute_with_h` |
| ED on a given (constrained) basis | `dmrg_suite/ed.py` | `test_given_basis_matches_sector` |

## Truncation analysis, excited states, scans

```python
from dmrg_suite import lattice, model, run, scan, truncation
spec = model.j_xxz(lattice.triangular(6, 4, "cylinder"), (1.0, 0.125), 1.0)
sch  = truncation.trunc_ramp([64, 96, 128, 192, 256], sweeps_per_stage=4)      # mixer in the first stage only
gs, _, _ = run.ground_state(spec, "block2", sch, symmetry="SU2", truncation={})
gs.extra["truncation"]["E0"], gs.extra["truncation"]["error"]                   # extrapolated energy and its bar
states, _ = run.excited(spec, "tenpy", sch, sector=0, n_states=3)              # three lowest S^z = 0 levels
res = scan.scan(specs, values, "block2", sch, cold=({"seed": 1}, {"seed": 2}), truncation={})
[p["hysteresis"] for p in res["points"]]
```

| Piece | Where | Checked by |
|---|---|---|
| Truncation analysis: E against the discarded weight of each chi stage's last mixer-free sweep; estimate = the line through the two largest chi, error bar = max(spread of the linear and quadratic fits over the last 4 stages, half the extrapolation distance), over the monotone tail of the ramp; `settled` False (with the stages in `unsettled`) when a used stage still moves between its last two sweeps by more than 1 % of its step | `dmrg_suite/truncation.py` | `tests/test_s3.py`: the bar covers the exact 24-site YC4 energy on TeNPy U(1), block2 U(1) and SU(2); recorded unsettled ramps are flagged |
| Excited states by orthogonality: TeNPy `orthogonal_to` (exact projection, on H shifted to negative energies; local projections that are only rounding noise dropped, `extra["ortho_dropped"]`), block2 `proj_mpss` (energy penalty w on the states found; the energy reported is <H>). block2 checks each state: its penalised energy must lie at least 0.2 w below E_0 + w, which proves w > E_k - E_0; with the default w = max(1, \|E_0\| / 2) a state that fails is rerun with w doubled (up to 6 times), with a `weight=` given it is flagged (`extra["weight_check"]`) and a RuntimeWarning says why | `run.excited`, both backends | `test_excited_states_against_ed` (U(1) sectors 0 and 1, SU(2) S = 0); `test_block2_default_weight_below_a_gap` (gaps at and above the default weight: levels = ED), `test_block2_given_weight_is_kept_and_checked`; `test_tenpy_excited_state_where_the_ground_state_leaves_the_local_space` (3 x 4 ring-exchange cluster, every mixer-free sweep on the exact level) |
| Warm starts: TeNPy finite `psi0`; block2 `keep_state=True` returns a `Block2State` (the MPS on disk) to pass as `psi0` | backends, `run.ground_state` | `test_warm_start_reaches_the_cold_energy` |
| Scan protocol: seeded cold starts, forward and backward warm chains from the best cold start at each end, the same schedule for all, truncation bars, a hysteresis flag when starts disagree beyond their bars, and the starts whose bars are unsettled | `dmrg_suite/scan.py` | `test_scan_smooth_is_not_flagged`, `test_scan_flags_metastable_starts` |
| BFG kagome model in pair form (XY on nearest neighbours, Ising on every pair sharing a hexagon, edge hexagons kept), `remove_sites`, S^zz(q) on cluster momenta | `model.py`, `lattice.kagome_hexagons`, `observables.py` | tier 0; tier 2 (`dmrg_suite/tier2_s3.py`) |
| SU(2) kagome cylinders on block2 | `model.j_xxz` on `lattice.kagome` | `test_kagome_heisenberg_su2_spec_gate`; tier 3 (`dmrg_suite/tier3.py`, kagome YC8) |

## Converged energies: chi stages, the variance, random starts

Where the discarded weight is a poor guide to the energy error (on hard 3D clusters it can be 1e-11 while the energy
is still 1e-3 off), sweep each bond dimension until its energy settles, measure the variance of the state each one
leaves, and compare several random starts:

```python
from dmrg_suite import run
from dmrg_suite.backends import Schedule
# chi stages that stop once settled, the variance of each stage's kept state; one run per seed
sch = Schedule(chi=[256] * 24 + [512] * 24, mixer=1e-4, stage_mixer_sweeps=2, stage_E_tol=1e-5, init="random", seed=1)
gs, obs, _ = run.ground_state(spec, "block2", sch, measure=("variance",))
[(s["chi"], s["n_sweeps"], s["stop"], s["E"], s["variance"]) for s in gs.extra["stages"]]
```

| Piece | Where | Checked by |
|---|---|---|
| Chi stages (finite MPS; block2, itensors, itensors-gpu): a run of equal entries of `Schedule.chi` is a stage whose entries are its largest number of sweeps. `stage_E_tol` ends a stage once the energy changed by at most that in two sweeps in a row without the mixer; `stage_mixer_sweeps` puts the mixer on at the start of every stage. With either, `extra["stages"]` has one row per stage (`chi`, `n_sweeps`, `max_sweeps`, `stop` = "E_tol", "max_sweeps" or "budget", the changes `dE`) and each sweep record its schedule `entry` and `mixer`. TeNPy refuses them; runs without them are unchanged | `backends/__init__.py` (`Schedule`, `stage_record`), the block2 and itensors backends | `tests/test_converged.py`: `test_block2_stage_stop_and_entries`, `test_itensors_stage_stop_and_variance`, `test_block2_records_unchanged_and_variance_does_not_change_the_run`, `test_tenpy_refuses_stage_options` |
| The variance of the kept state at the end of every chi stage, with that state's <H> (`measure=("variance",)`): block2 stacks the MPO on itself (`DMRGDriver.expectation(..., stacked_mpo=mpo)`, no truncation) on a copy of the MPS, so the run goes on unchanged; itensors uses `inner(H, psi, H, psi)` (per stage when the schedule has a stage option, else for the final state). A stage's last sweep energy (`E_sweep`) is the energy before that sweep's last truncation, of another state | block2 and itensors backends | `test_block2_variance_equals_h_psi_norm`: equal to \|H psi\|^2 - <H>^2 with H\|psi> fitted at the full bond dimension (16 sites, chi 8, 32, 256; zero at 256) |
| Random starts with U(1) on the itensors backends (`init="random"`, `seed`): a random MPS of the sector made from its Néel state by random charge-conserving two-site gates (ITensorMPS `random_mps(sites, state)`) | `itensors_backend.py`, `DMRGSuiteJL.initial_state` | `test_itensors_random_start_with_u1`, `test_itensors_stages_with_local_solver_options` |

## Anyon data on infinite cylinders

```python
from dmrg_suite import anyons, model
spec = model.bfg_ring_cylinder(Ly=4)                   # Ising limit of the BFG kagome model; W = +-1 from start states
secs = anyons.sectors(spec, chi=[256, 512, 1024], flux=True)   # {(W, F): Sector}, F = -1 after one flux quantum
anyons.tee({4: secs4, 6: secs6})                       # gamma +- error per sector, von Neumann and Renyi-2
anyons.modular(secs)                                    # T, h; S "inferred" (or "measured" with direct={})
```

| Piece | Where | Checked by |
|---|---|---|
| Ring-exchange (Ising-limit) BFG model `bfg_ring`, its cylinder `bfg_ring_cylinder`, the BFG cylinder `bfg_cylinder`; hexagon-rule start states of winding parity W (`hexagon_rule_start`) | `model.py` | equal to the torus models term by term (tier 0) |
| Flux phi through a cylinder or torus (`phi=` of `bfg_kagome`, `bfg_ring` and the cylinders; `with_flux`), on the bonds that cross a seam: H(2 pi) = H(0) term by term | `model.py`, `lattice.winding` | the seam twist has the spectrum of the twist spread over every bond (tier 0); DMRG and ED of the twisted 18-site torus against QED_Spin's ED to 1e-9 (tier 1) |
| In the ring model a flux is a gauge transformation (each bow-tie move conserves the S^z dipole around the cylinder): `flux_gauge`, and the 2 pi flux quantum is the on-site rotation `anyons.insert_flux_quantum` | `model.py`, `anyons.py` | H(phi) = G H(0) G^+ element by element on a 24-site torus (tier 0) |
| Flux ramp phi = 0 -> 2 pi, warm-started: energy, entropy, S^z pumped along the cylinder, overlap with the start | `anyons.flux_ramp` | nu = 1/2 bosonic Laughlin state: 1/2 pumped per quantum, back to the start after two (tier 1) |
| Sectors: start states (`starts`), flux insertion, purity (a superposition of sectors is flagged by its transfer matrix), loops checked against the label | `anyons.sectors`, `solve`, `purity`, `loops` | equal mixture of two toric-code sectors flagged and refused (tier 0) |
| Entropy of the column cut, extrapolated in chi with a bar (rule set on measured ramps); gamma from a fit over Ly, per sector, with a finite-size bar | `anyons.extrapolate_entropy`, `tee` | toric code: gamma = ln 2 to 1e-8 for Ly = 2-6 (exact), and within its bar with fields that conserve no loop (tier 1) |
| T from momentum polarization; S inferred from spins and fusion rules, or measured from overlaps of the sector states closed on the Ly x Ly torus with their rotated copies (perfect sampling) | `anyons.modular`, `spins`, `inferred_s`, `rotation_overlaps`, `measured_s` | toric code on the square (90 degrees) and kagome (60 degrees) lattices: T = diag(1, 1, 1, -1) to 1e-6, measured S within its bar of the exact S (tier 1) |
| Kagome-site toric code (exact anyon data on the kagome geometry) | `model.kagome_toric_code_cylinder` | loops commute with H; fourfold ground state (tier 0) |

Traps (also in [conventions.md](conventions.md)): iDMRG can leave the flux sector it started in; reach the sectors by
solving the first chi on the pinned model (`anyons.pinned`; `sectors` does this for the toric codes) with a chi
ladder that starts where the bonds inside a column are held (about 2^(Ly+1) for a toric code). T from momentum
polarization is checked on neutral anyons with real T; anyons that carry a U(1) charge in a background field pick up
a charge term (Zaletel, Mong, Pollmann 2013) that `anyons.spins` does not remove (the nu = 1/2 bosonic Laughlin
semion at Ly = 4 read h = 0.884, not 1/4). A fit of gamma over Ly needs widths on the area law (from Ly = 4 for the
toric code in loop-conserving fields 0.2).

## Momenta of transfer-matrix modes and excitations

```python
from dmrg_suite import excitations, infinite
sp = infinite.transfer_spectrum(gs.psi, dsz=(0, 1, 2), n=6, cell_length=spec.lattice["ncol"], momenta=True,
                                Ty=spec.lattice["Ty"], columns=spec.lattice["ncol"])
sp[1]["modes"]          # per mode: eta (per cell), xi, kx, ky (None when refused), and the checks behind them
ex = excitations.excitations(spec, gs.psi, dsz=1, kx=(0.0, 3.14159), n=1)   # energies above the ground state
```

| Piece | Where | Checked by |
|---|---|---|
| ky of each transfer-matrix mode: the eigenvalue of the translation around the cylinder, acting on the bond as X -> V X V^+ (V from the mixed transfer matrix of the state and its translate) | `infinite.translation_gauge`, `transfer_momenta` | decoupled AKLT chains on a Ly = 3 cylinder: every ky once, exact (tier 0); a cylinder with a flux (no reflection symmetry): the real-space correlations pick out the reported ky (tier 1) |
| kx beyond the folding of a multi-column cell: the one-column shift map, when the state is invariant under it (else refused with the reason) | `infinite.column_shift`, `transfer_momenta` | AKLT: kx = pi exactly from a two-site cell (tier 0); a dimerized chain is refused (tier 0); the flux cylinder's correlations (tier 1) |
| Plane-wave excitation ansatz: lowest levels per (Delta S^z, kx), residuals, folded or resolved by a one-column state | `excitations.excitations`, `one_column_state`, `uniform_from_right`, `schmidt_fixed_point`, `model.one_column` | Haldane gap 0.41048 at k = pi; transverse-field Ising dispersion to 1e-9; a two-leg ladder against ED of 2 x 8 and 2 x 10 rings at the same (Delta S^z, k) (tier 1) |

Convention (`infinite.MOMENTUM_CONVENTION`): a mode of momentum (kx, ky) contributes to <O(0, 0) P(x, y)> as
|eta|^x exp(i kx x + i ky y), x in columns, y in sites around the cylinder; sector Delta S^z = q holds the correlations
in which P raises S^z by q. The excitation ansatz does not resolve ky (the single-site tangent space of an MPS that
winds around the cylinder is not closed under the translation around it): its levels are the lowest over all ky.
Its cost grows fast with the cell and chi: on a 24-site kagome cell (two columns of a Ly = 4 cylinder) about 110 s
per Lanczos step at chi 64, so chi ~1000 on such a cell is out of reach; a state invariant under a one-column shift
runs on the one-column cell instead. Read each row's `residuals`, `lanczos_iterations` and the result's `gradient`.

## ITensorMPS backend (CPU and GPU)

Backends `itensors` (CPU) and `itensors-gpu` (NVIDIA GPU through CUDA.jl): finite two-site DMRG (ground state, or
the lowest state of an S^z sector; from a product state or, with `init="random"`, a random state of the sector),
observables Sz, SzSz and the energy variance (per chi stage with a stage option), and real-time TDVP
(`backend.evolve`). Spin 1/2 and 1, U(1) (block-sparse tensors, also on the GPU) or no symmetry (dense), complex
couplings, any-range many-body terms. They are opt-in: `run.claims`, `spec_gate` and `cross_backend` keep using
TeNPy and block2 unless given `pairs`.

```python
gs, obs, prov = run.ground_state(spec, "itensors-gpu", chi_ramp(1024), symmetry="none", measure=["Sz"], out="r.h5")
be = backends.get_backend("itensors-gpu")
res = be.evolve(spec_quench, times=[0, 0.5, 1.0], dt=0.05, chi=512, psi=gs)      # res["Sz"][t, site]
```

Setup: Julia 1.10 (tested with 1.10.10) on PATH or in `DMRG_SUITE_JULIA`; the Julia project is the backend folder
`dmrg_suite/backends/itensors`, whose `Manifest.toml` pins ITensors 0.9.32, ITensorMPS 0.4.2, CUDA.jl 5.11.1 and
HDF5.jl 0.17.2. Instantiate it once: `julia --project=dmrg_suite/backends/itensors -e "using Pkg; Pkg.instantiate()"`.
`JULIA_LOAD_PATH` defaults to `@:@stdlib` (no user environments), because preferences in a user environment (for
example a system MPI for MPI.jl) otherwise reach HDF5_jll and make it load a conflicting MPI library. The tests of
this backend are `tests/test_s4.py`; Julia rows need julia, GPU rows `DMRG_SUITE_GPU=1` on a GPU machine.
Without Julia, `get_backend("itensors").check(...)` still says what the backend claims; a run raises
`BackendNotInstalled` naming the missing binary.

| Piece | Where | Checked by |
|---|---|---|
| Julia package DMRGSuiteJL: reads ModelSpec JSON, OpSum translator, DMRG with per-sweep records, TDVP, the suite's HDF5 writer | `dmrg_suite/backends/itensors/` | `test_translator_dense_matches_ed`, `test_julia_driver_writes_suite_hdf5` |
| Python backend (one Julia process per device, kept for the Python process) | `dmrg_suite/backends/itensors_backend.py` | ground states against ED to 1e-9 on CPU and GPU, U(1) and dense, real and complex, spin 1; TDVP against exact evolution; cross-backend 24-site YC4 at chi 512 within 1e-7 |
| Tier 2 on the ITensors backend (the rows of `tier2` against QED_Spin's ED) | `dmrg_suite/tier2_s4.py` | energies within 6e-12, gaps within 6e-12, <SzSz> within 3.4e-10 |

Which device (measured on 48-site cylinders, H100 GPUs):
- A MIG 3g.40gb slice of an H100 (40 GB) matches a whole H100 per sweep for U(1) states up to chi 2048, and costs
  the same per sweep for dense chi 1024: the default GPU choice.
- A whole H100 when the MPS, MPO and environments pass about 25 GB (U(1) chi 4096, dense chi 2048 on 48 sites); the
  records' `state_env_bytes` gives that size per sweep.
- On the GPU, dense tensors are faster below chi 2048 and U(1) block-sparse ones from 2048 up; U(1) needs 4.6-4.8
  times less memory.
- CPU stays the default: block2 SU(2) is still the fastest to a converged energy for SU(2)-symmetric models, and the
  GPU process pays 2-4 minutes of Julia start-up and compilation, so small runs finish first on CPU.

Conventions and traps of this backend:
- Julia keeps the tensors: `gs.psi` is a handle to the latest state of its Julia process only (one state at chi 4096
  on 48 sites is 25 GB), so measure or evolve right after the run.
- `Schedule.cutoff` is on singular values; ITensors' `cutoff` bounds the discarded weight, so the backend passes
  `cutoff**2`. ITensors' local eigensolver defaults (Krylov dimension 3, one restart) are kept; `raw_options` passes
  any ITensorMPS `dmrg` keyword verbatim. On frustrated clusters those defaults shrink the energy error only about
  4x per sweep (8 sweeps at the exact bond dimension left a 16-site triangular XXZ cluster 3.5e-7 above ED);
  `raw_options={"eigsolve_krylovdim": 10, "eigsolve_maxiter": 2}` reaches 1e-14 in one sweep at no extra wall time.
  Check the per-sweep energies (`gs.sweeps`) of ITensors runs, or pass these options.
  With chi stages (`stage_E_tol`, `stage_mixer_sweeps`) only these local-solver options may go in `raw_options`;
  those that set the sweeps (`nsweeps`, `maxdim`, `mindim`, `cutoff`, `noise`) are refused.
- The GPU device map is `Adapt.adapt(CuArray, ·)`, which keeps Float64/ComplexF64 (CUDA.jl's `cu` converts to
  single precision); it is checked at start-up, and `gs.extra["storage"]` records the array type.
- Several operator factors on one site are multiplied in written order (rightmost acts first): spin 1/2 only.
- Julia start-up with CUDA takes minutes once per process, and each method compiles on first use: benchmarks should
  run a warm-up first.

## Model files: `spin_model/1`

The library reads `spin_model/1` files, a JSON model format (lattice or explicit form, any S) shared with other spin
codes; its reference reader is the separate `spin_model` package, which must be installed for this:
`pip install ".[models]"` installs it at the commit this release was tested with (old `dmrg_suite.model/1` files
load without it).

```python
from dmrg_suite import spinmodel, run
spec = spinmodel.load("model.json")                                          # lattice or explicit form, any S
spec = spinmodel.load("model.json", cluster={"L": [2, 4], "bc": ["infinite", "periodic"]})   # -> iDMRG
spinmodel.support(spec)          # every backend: claims it, or the reason it refuses
gs, obs, prov = run.ground_state(spec, "tenpy", chi_ramp(512))               # prov["spin_model_hash"]
doc = spinmodel.to_document(spec)                                            # any ModelSpec as a spin_model file
```

- **Mapping.** A finite cluster (open, cylinder, torus, any dimension) becomes a finite ModelSpec in the file's
  documented site order. A cluster infinite along direction 0 becomes an infinite ModelSpec (iDMRG), whose unit
  cell is the file's `L[0]` columns. The file's symmetry hints become the declared symmetries, and the library checks
  each again before a run. The spin_model model hash is recorded with every result.
- **What each backend takes** (anything else is refused with the reason):

  | Backend | MPS | Symmetry | Spins | Couplings and terms |
  |---|---|---|---|---|
  | TeNPy | finite and infinite | U(1) or none | any S from 1/2 to 20, one per site or mixed | complex couplings; any terms |
  | block2 | finite | U(1) or SU(2) | spin 1/2 | real couplings; one factor per site per term (SU(2): S.S terms only) |
  | ITensors | finite | U(1) or none | one S, 1/2 or 1 | complex couplings; same-site products (a single-ion term) for spin 1/2 only |

- **Spec gate.** `run.spec_gate` judges each run against the ED level it can reach (`run.gate_reference`): a run
  that conserves S^z against the lowest level of its sector; a run without symmetry, or any run of a spec that
  does not conserve S^z, against the lowest level of the whole space (a run without symmetry can leave the sector it
  starts in, as it does in a field along z). Each row records which (`ref`, `ref_twoSz`). Specs with mixed S go
  through spin_model's reference ED.
- The tests are `tests/test_sg.py` (skipped without `spin_model`): every builder round-trips through a spin_model
  document to an identical spec; the spec gate on every example model through every claiming backend; the S = 1
  Haldane chain by iDMRG against White and Huse ([haldane_chain.md](haldane_chain.md)).

## Time evolution, finite temperature and dynamics

```python
from dmrg_suite import evolve, thermal, dynamics, ddmrg
from dmrg_suite.evolve import Evolution
cfg  = Evolution(method="tebd", order=4, dt=0.05, chi=256)                 # or method="tdvp", nsite=1|2, gse=...
traj = evolve.evolve(spec, "neel", times, cfg, observables=("Sz", "energy"), resume=False)   # real time
cert = evolve.certify(spec, "neel", times, cfg, tol=1e-6)                  # + the partner run (chi x2, dt / 2)
th   = thermal.cool(spec, betas, Evolution(method="tebd", order=4, dt=0.0125, chi=256))   # E, log Z, S, C per beta
G    = dynamics.correlator(spec, gs, times, cfg, A=("Sx", "Sy", "Sz"), B="Sz", j=12)     # T = 0, one evolution
k, c = dynamics.sine_mode(N, 3)                                            # standing wave of an open chain
GT   = dynamics.thermal_correlator(spec, 2.0, times, cfg, coeffs=c)        # T > 0
S    = dynamics.spectrum_from_time(times, GT.G[:, 0], omegas, sigma_t=4.0) # Gaussian-windowed transform
I0   = ddmrg.ground_state_spectrum(spec, omegas, eta=0.1, coeffs=c)        # correction vector, T = 0
```

- **Time evolution** (`evolve`): TEBD of Trotter order 1, 2 or 4 on any Hamiltonian of one- and two-site terms
  (pairs coloured into layers of disjoint gates; pairs beyond nearest neighbours by swap gates), and TeNPy's two-site
  and one-site TDVP on the MPO (any range; one-site with the library's global subspace expansion `gse`). Real and
  imaginary time; checkpoint and resume; `certify` runs the partner (`Evolution.partner`) declared in the config and
  reports the time up to which the two runs agree. The ITensors backends run real-time TDVP through the same verb,
  and `ItensorsBackend.kick_quench` runs a kick after a quench (G = <psi(t)| O_i |phi(t)>, both states by TDVP; CPU or
  GPU). `evolve.support(spec, method, backend)` says what runs; the rest is refused with the reason: block2 (no time
  evolution), infinite MPS, TEBD of terms on three or more sites, TEBD and imaginary time on ITensors.
- **Finite temperature** (`thermal`): purification on the doubled chain (physical site i at 2i, ancilla at 2i + 1,
  ancilla basis F = exp(-i pi S^y), so |1>> is a product of S^z = 0 pairs and U(1) holds). Cooling by TEBD, or by
  two-site TDVP with a warm-up (steps of dtau/5 by MPO application) when terms reach beyond nearest neighbours in MPS
  order. `metts` (minimally entangled typical thermal states): validated with alternating z/x collapses
  (`basis="zx"`, symmetry "none").
- **Dynamics** (`dynamics`): correlators at T = 0 and, through the Liouvillian H_P - H~_Q on the purified state, at
  T > 0; several measured operators from one evolution; spectra by a Gaussian-windowed transform; `sum_rule`,
  `detailed_balance_residual`; the quantum Fisher information `qfi_from_spectrum` (with the warning that a Lorentzian
  broadening eta biases it at first order). Free-fermion references for XX and transverse-field Ising chains in
  `exact` (checked against ED).
- **Correction vector** (`ddmrg`): the frozen DDMRG_FT_Spin engine, vendored in `vendor/ddmrg_ft` with two fixes
  (`vendor/ddmrg_ft/VENDORED.txt`; install it with `pip install ./vendor/ddmrg_ft`), on any finite ModelSpec, U(1) or
  none, any S: `ground_state_spectrum` (T = 0) and `thermal_spectrum` (T > 0). Both warn when a frequency's
  correction vector did not converge.

| Piece | Where | Checked by |
|---|---|---|
| TEBD, TDVP, imaginary time, checkpoints, partner runs | `evolve` | ED evolution of the same spec (tier 0); XX and transverse-field Ising chains of 32 sites, <S^z_i(t) S^z_j> to t = 10 against free fermions (tier 1) |
| Purification, METTS | `thermal` | ED thermodynamics (tier 0); 14-site J1-J2 chain and 12-site triangular cylinder against exact and FTLM thermodynamics from QED_Spin (tier 2, `dmrg_suite/tier2_s5.py`) |
| Correlators and spectra at T = 0 and T > 0 | `dynamics` | free fermions (tier 0 and 1); the 12-site Heisenberg chain at beta = 2 against dense ED (tier 2) |
| Correction vector | `ddmrg` | free-fermion Lorentzians; ED spectra of a 14-site chain from QED_Spin (tier 2) |

Traps:
- T > 0 spectra: prefer the time-domain route (`thermal_correlator` + `spectrum_from_time`). The T > 0 correction
  vector is limited by its bond dimension chi_cv: on the 12-site Heisenberg chain at beta 2, eta 0.1 it was 9% of the
  peak off at chi_cv 128 (6 or 16 sweeps) and 3% at chi_cv 256, even at frequencies its solver marked converged; the
  time-domain route at chi 256 was 2.2e-4 off. "Converged" there means the solver's residual at fixed chi_cv, not a
  right spectrum: check a chi_cv partner. Validated where it converged: the 10-site XX chain at beta 2 (7e-5 of the
  peak) and the engine's own checks (8-site chain, 6-site triangle).
- Purification needs chi up to d^N on the doubled chain at low T: judge it by a chi partner. On the 12-site
  triangular J1-J2 cluster chi 256 was 2e-4 per site off at beta 1 (1e-3 at beta 2), chi 512 2.4e-5.
- The engine's stored triangle benchmark (`benchmarks/figures/data_triangular_vs_ed.json` in DDMRG_FT_Spin) was made
  at cutoff 1e-14, which the file does not record; its script's default 1e-10 gives numbers 5e-4 apart.
- The engine forked its frequency workers after threaded BLAS had run, and the children hung; the vendored copy
  spawns them with one BLAS thread (`tests/test_s5.py::test_ddmrg_ft_parallel_frequencies_do_not_hang`).
- METTS with z-only collapses mixes slowly: on an 8-site chain at beta 1, 150 samples sat 2-3 error bars below the
  exact canonical energy for two seeds. Use `basis="zx"`.
- `import ddmrg_ft` pins BLAS to one thread for the whole process (its own policy); the library imports it only
  inside the correction-vector functions.

## Finite cylinders: entanglement and anyon readouts

```python
from dmrg_suite import finite_cyl as F, lattice as L, model as M, run
from dmrg_suite.backends import Schedule
lat = L.kagome(12, 4, "cylinder", nshells=1); spec = M.bfg_kagome(lat, J=1, Delta=10)
sch = Schedule(chi=[256] * 4 + [1024] * 8, mixer_sweeps=6,
               init=M.hexagon_rule_start(4, 2, W=-1, Lx=12))  # a winding-sector start in the site order of lat
gs, _, _ = run.ground_state(F.pin_sector(spec, W=-1), "itensors-gpu", sch,
                            entanglement={"per_sweep": True}, save_psi="psi.h5")
gs.extra["entanglement"]          # S_vn, S_renyi2, chi at every bond; Schmidt values + 2 S^z at the column bonds
psi = F.load_mps("psi.h5")        # a TeNPy finite MPS: loops, bulk_energy, overlap, superpose, momentum_polarization
```

| Piece | Where | Checked by |
|---|---|---|
| Entropies (von Neumann, Renyi-2) at every bond, Schmidt values with the left block's 2 S^z at named bonds, per sweep on the ITensors backends | `run.ground_state(entanglement=)`, `finite_cyl.entanglement`, `compare_entanglement` | ED of a 16-site YC4 (tier 0); 24-site triangular YC4 at chi 2048, ITensors GPU = TeNPy to 4.5e-10 (Schmidt values), 1e-11 (entropies) |
| The ITensors state in Python | `save_psi=`, `finite_cyl.load_mps` | read-back equals the GPU record to 5e-15 |
| Sector starts and loops W(x) on finite kagome cylinders; the sector pin; bulk energy per site counted per term or per hexagon | `model.hexagon_rule_start(Lx=)`, `finite_cyl.kagome_cuts`, `loops`, `ItensorsBackend.expect_products`, `pin_sector`, `region_spec`, `bulk_energy` | the finite kagome toric code (`model.kagome_toric_code_finite`), Ly 2-4, four sectors: loops equal the label and bulk energies agree to 1e-15; the pin keeps W = +1 and -1 at every inner cut (tier 1) |
| T from momentum polarization of a bulk cell closed into an infinite MPS; S inferred; gamma over widths | `finite_cyl.bulk_imps`, `momentum_polarization`, `modular`, `anyons.tee` | the finite toric code in a field: T = diag(1, 1, 1, -1) to 1e-13; gamma = ln 2 from Ly 3, 4 |

Traps:
- In the BFG model the loop W(x) does not commute with H on a finite cylinder, and the open ends of an even-Ly kagome
  cylinder favour W = +1 by Delta at the Ising level (each W = -1 state carries a charged partial hexagon at each
  end, ~Delta / 2 each): without `pin_sector` (default mu = Delta for this model) a W = -1 start ends in W = +1.
  Take bulk quantities away from the pinned cuts (x = 1 and Lx - 2) and from the ends, and converge them in chi,
  sweeps and Lx before comparing sectors.
- Momentum polarization of a block of bulk columns, or of a half with a physical end, does not give the topological
  spin h (the `finite_cyl` module docstring says why): use `momentum_polarization`, which closes one bulk cell; for
  odd Ly use two-column cells.
