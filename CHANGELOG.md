# Changelog

## 2.0.0 (2026-12-20)

- **Removed; the next release is 2.0.0.** Names, keywords and a command that nothing used. Each now stops with what
  to use instead (`dmrg_suite/_removed.py`, tests `tests/test_removed.py`). No number changes.
  - `backends.Timer`: time the block with `time.perf_counter()`.
  - `backends.block2_backend.loaded_libgomp`: `loaded_openmp`, the same function under its current name.
  - `backends.itensors_backend.close_sessions`: nothing; each Julia session closes itself when Python exits.
  - `spinmodel.SUPPORT`: `spinmodel.support(spec)` (each backend's verdict on a model, with its reason) and the table
    of what each backend takes in `docs/features.md`.
  - `dynamics.QFI.entanglement_depth`: read the depth from `QFI.f_Q`: f_Q > m means at least (m + 1)-partite
    entanglement. The property gave floor(f_Q), one too low whenever f_Q is not an integer.
  - `tier2.OPTIONAL`: the optional row is `chain_24_J2`, named with `--only`.
  - `dmrg validate tier0|tier1|all`: `python -m pytest -m tier0 tests` from a source checkout (`-m tier1`, or
    `-m "tier0 or tier1"` for both); `dmrg run`, `spec-check` and `support` stay.
  - `infinite_gpu.ground_state(workdir=)`: set `DMRG_SUITE_SCRATCH` to the folder.
    `infinite_gpu.ground_state(keep_files=)`: `out=` keeps the result iMPS; the problem file is always removed.
  - `finite_cyl.load_mps(canonical=)`: nothing; the state is always put in canonical form, as by default before.

- `infinite_gpu`: a warm start (`psi0`) now begins from the environments' fixed point under the transfer matrix, as
  TeNPy begins every infinite run (TeNPy's `MPOEnvironment`, computed on the CPU; the problem
  file carries them to Julia), then runs its `start_env` sweeps (default 1) as before. Before, a warm start's
  environments were one unit cell deep, and the first updates moved a converged state far from itself, even at its
  own chi with the mixer off (Heisenberg chain at chi 16: overlap per cell 0.987 with itself after 4 sweeps, energy
  5e-5 per site above; spin-1 chain at chi 32: 3.7e-5 above; a kagome cylinder state lost about half its overlap per
  cell). Now both stay (overlap above 1 - 1e-6) and every sweep after the first equals TeNPy's continuation to 1e-8
  per site. `gs.extra["start_envs"]` says which start a run had ("fixed point", "boundary" for a product start,
  "checkpoint" for `resume`). Product starts and resumed runs are unchanged. Changes the numbers of every warm start on
  this route, `anyons.solve` and `anyons.flux_ramp` stages after the first on `engine="itensors-gpu"` / `"itensors"`
  included. Tests `tests/test_infinite_gpu.py`.

- Finite runs that settle each bond dimension (hard 3D clusters, where the discarded weight misleads), finite MPS on
  block2 and the itensors backends: `Schedule.stage_E_tol` (a chi stage ends once its energy changed by at most this
  in two sweeps in a row without the mixer; the run goes on with the next stage) and `Schedule.stage_mixer_sweeps`
  (the mixer on at the start of every stage), with one record per stage in `gs.extra["stages"]`; block2
  `measure=("variance",)` (the variance and <H> of the kept state at the end of every chi stage; up to 1.2.1 block2
  measured nothing); random starts with U(1) on itensors and itensors-gpu (`init="random"`; up to 1.2.1 refused).
  TeNPy refuses the stage options. Runs that use none of the new options give the same numbers and records as before.
  Tests `tests/test_converged.py`.

- Infinite cylinders on a GPU: `dmrg_suite.infinite_gpu.ground_state(spec, schedule, device="gpu")` runs two-site
  iDMRG through ITensors (Julia verb `idmrg`), on a GPU or on the CPU (`device="cpu"`). It is TeNPy's iDMRG ported:
  the same sweep schedule, environments, energy-per-site estimate, density-matrix mixer, truncation rule (chi,
  `cutoff`, `degeneracy_tol`, trunc_cut) and canonical-form test. The Hamiltonian is TeNPy's infinite MPO of the spec,
  handed over with its U(1) charges and each MPO bond sorted by charge; the state comes back as a TeNPy iMPS, so
  `anyons.Sector`, `entropies`, `purity`, the momentum polarization and `rotation_overlaps` take it as they take a
  TeNPy one. Starts from a product state or from a real or complex TeNPy iMPS (warm start); one log line per sweep
  (`DMRG_SUITE_LOG=info`); a checkpoint rewritten every sweep and `resume=True`; `options={"offload_envs": True}` keeps
  the environments in host memory between uses (needed for the largest complex states). `anyons.solve` and
  `anyons.flux_ramp` take `engine="itensors-gpu"` (or `"itensors"`) and `engine_options`; the default engine stays
  `"tenpy"`. Limits: unit cells of 3 or more sites; one U(1) charge or none. Against TeNPy at the same chi: toric code
  on a circumference-4 cylinder in a field, four sectors, energies per site to 1e-12 and topological spins exact; XXZ
  cylinder to 7e-13 per site; the kagome BFG cylinder of circumference 6 at chi 512 to 2.2e-7 per site. On one 80 GB
  H100 the 36-site BFG cell of circumference 6 at chi 4096 holds 43 GiB of state and environments (real, 749 s per
  sweep) and runs complex with `offload_envs` (1193 s per sweep). No existing default or number changes. Tests
  `tests/test_infinite_gpu.py`.

## 1.2.1 (2026-12-15)

A bug-fix release. Up to 1.2.0, a finite TeNPy run (`run.ground_state` or `run.excited` on a finite spec with the
TeNPy engine) whose last sweep discarded more than 1e-4 of the weight at some bond raised `TenpyInconsistencyError`
when it finished, and the state and sweep record of the whole run were lost. Such a run now returns its truncated
state with a warning. No number of a run that completed before changes: the fix only turns that final error into a
warning, and the progress lines below only read the engine's records. TeNPy runs also report their progress while they
run, and the public test workflow now also runs once a week, so that a new release of a dependency that breaks the
package is noticed.

- TeNPy finite DMRG (`run.ground_state` and `run.excited` on a finite spec) no longer raises
  `TenpyInconsistencyError` at the end of a run whose last sweep discarded more than 1e-4 at some bond: the run
  returns its truncated state with TeNPy's `TenpyInconsistencyWarning`, as iDMRG and time evolution already did
  (the backend now passes `max_trunc_err=None` there too). Up to 1.2.0 such a run was lost. Each sweep's
  `max_discarded_weight` in `gs.sweeps` says how truncated the state is. Regression test
  `tests/test_tier0.py::test_tenpy_finite_run_truncated_above_1e4_returns`. Results of every call that completed
  before are unchanged.
- TeNPy runs now say how far they are while they run: finite DMRG, excited states and iDMRG (`run.ground_state`,
  `run.excited`) write one INFO line per finished sweep on the `dmrg_suite` logger (sweep, bond dimension, energy and
  its change, largest discarded weight, entanglement entropy at the middle bond or the cell boundary, seconds), plus a
  start and an end line, and `anyons.flux_ramp` one line per flux step. Set `DMRG_SUITE_LOG=info` to print them to
  stderr, or configure logging at INFO. Unset, nothing is printed, as before. Up to 1.2.0 a run wrote nothing until it
  returned. No number of a run changes. Regression tests `tests/test_tier0.py::test_tenpy_finite_progress_line_per_sweep`,
  `test_tenpy_idmrg_progress_line_per_sweep` and `test_dmrg_suite_log_switch`.
- The test workflow (`.github/workflows/ci.yml`) also runs every Monday on the public repository's main branch, with
  the newest releases of its dependencies (spin_model stays pinned), so that a dependency that breaks the package is
  noticed without a push. It is the same job set as on a push (tier 0 without the slow rows and the examples, with
  both engines and with each engine alone), about a quarter of an hour. It can also be started by hand, as before.

## 1.2.0 (2026-12-10)

This release adds the `support/1` answer (which tasks the library can run on a model file, with which engine, and
why not where it cannot), runs or refuses models of one or two sites, fixes three ways excited states could come out
wrong, and reads model files with spin_model 1.1.0. It is the first release that Spin_Suite 1.0 can plan with:
Spin_Suite asks each code for its `support/1` answer before it runs anything, and earlier releases have none.

**Excited-state numbers from earlier versions that could be wrong.** All three affect `run.excited` (levels k >= 1 above
the ground state, and the gaps and spectra computed from them) in every version up to and including 1.1.0. Check
such numbers, or rerun them with 1.2.0:

- block2 (`run.excited(spec, "block2", ...)`): a level k >= 1 could be the wrong level, without a warning, whenever
  the default penalty weight w = max(1, |E_0| / 2) was not larger than E_k - E_0, the distance of that level from
  the ground-state energy E_0. This happens on small clusters, in fields and for higher levels. An earlier level with
  E_k - E_0 above 0.8 w is not certified. Version 1.2.0 checks each level and raises the weight when needed.
- TeNPy (`run.excited(spec, "tenpy", ...)`): a level k >= 1 could stop 1e-5 to 3e-4 above the exact level, at a
  value that changed from run to run, even at a bond dimension large enough to be exact; its last sweeps were still
  moving. It happened where an earlier state had no weight on the two sites being updated. In 1.2.0,
  `extra["ortho_dropped"] > 0` marks a run that met this case.
- Both engines, when `n_states` exceeded the number of states the sector holds (small clusters, or sectors near
  full polarization): the extra levels were not levels. TeNPy returned the sector's last state again, with overlap 1
  with it in `extra["overlaps"]`, at a meaningless energy; block2 returned an earlier state again with a
  RuntimeWarning. An overlap near 1 with an earlier state spots them. In 1.2.0 the list stops at the sector's states.

Apart from these three fixes, no number of a call that worked in 1.1.0 changes.

- `spinmodel.support_answer(model)` and `dmrg support model.json`: the `support/1` answer, for each task
  (ground_state, spectrum, thermodynamics, dynamics, quench, classical_order) whether the suite can run it on a model
  file, the engine that would, and every engine's verdict with its reason (module `dmrg_suite.tasks`).
- Checks shared by a run and the answer: `run.check_excited` (excited states; the ITensors backends refuse them
  before running), `excitations.check`, `thermal.engine_support` (purification and METTS), `thermal.default_metts`.
  Results of every existing call are unchanged.
- Models of one or two sites. TeNPy's `ground_state` and `excited` on a finite chain of 1 or 2 sites (one two-site
  block, which TeNPy's two-site DMRG does not sweep) now solve it exactly (dense diagonalization of the MPO,
  `extra["exact"]`) instead of raising AssertionError. Checks now refuse, with the reason, what used to crash on
  such models: TeNPy iDMRG on a 1-site unit cell; block2 and the ITensors backends on 1 site; two-site TDVP on 1
  site (`evolve.support` takes the run's `nsite`); the correction vector on 1 site (it returned NaN). The
  `support/1` answer follows, so it and the runs agree. Results on 3 or more sites are unchanged.
- Fix: block2's excited states (`run.excited(spec, "block2", ...)`) returned a wrong level k >= 1, without a warning,
  when the default penalty weight max(1, |E_0| / 2) did not exceed E_k - E_0 (small clusters, fields, higher levels).
  Each state k >= 1 is now checked: its penalised energy must lie at least 0.2 w below E_0 + w, which proves
  w > E_k - E_0. With the default weight a state that fails is rerun with the weight doubled (up to 6 times; later
  states keep the raised weight); with a `weight=` given, or after the last doubling, it is flagged
  (`extra["weight_check"]`) and a RuntimeWarning says why. `weight <= 0` is refused. Runs whose states pass at the
  first weight (every validated case) are unchanged.
- Fix: TeNPy excited states (`run.excited(spec, "tenpy", ...)`, states k >= 1) could stop 1e-5 to 3e-4 above the
  exact level and keep moving, even at an exact bond dimension: where an earlier state had no weight in the local
  two-site space, TeNPy's orthogonality projection turned rounding noise into a random constraint. Such projections
  (norm below 1e-6) are now dropped; `extra["ortho_dropped"]` counts the updates where that happened. Excited-state
  energies of runs that met the trap change (to the exact level); others are unchanged to rounding.
- Fix: `run.excited` asked for more states than the sector holds now returns all the states of the sector (a
  shorter list), and each state's `extra["sector_states"]` gives their number, as spin_model's ED returns at most a
  sector's levels. `model.sector_states` counts the states of an S^z sector, or the SU(2) multiplets of a total spin.
  Before, TeNPy on 3 or more sites returned the last state again at a meaningless energy, block2 returned an earlier
  state again with a RuntimeWarning, and the exact path on 1 or 2 sites raised ValueError. Calls that ask for no more
  states than the sector holds are unchanged.
- The `models` extra pins spin_model 1.1.0 (commit 8533fee, tag v1.1.0; 1.1.0 of this library pinned spin_model
  1.0.0). spin_model 1.1.0 adds quenched disorder: format `spin_model/1.1`, a `disorder` block (random couplings or
  fields) and `spin_model.disorder.draw`, which writes one realization as a plain `spin_model/1` model. dmrg_suite
  does not average over disorder: it refuses a disordered file (its reader, the support/1 answer) and runs drawn
  realizations. Every `spin_model/1` file reads as before, with the same hash.
- spin_model 1.1.0 also fixes `ed.sector_dim`, which raised `ValueError` on a sector with K >= 2 spin flips and a
  site with 2S >= K + 2, and so stopped the reference ED, and the spec gate, of any mixed-spin model with a site of
  spin 2 or more. No count, energy or other number changes where it did not raise.

## 1.1.0 (2026-12-05, first public release)

Versions before 1.1.0 were development versions and were not published. This release contains:

- Time evolution: TEBD of Trotter order 1, 2 or 4 (swap gates for pairs beyond nearest neighbours) and one- or
  two-site TDVP (one-site with a global subspace expansion) on TeNPy, in real and imaginary time, with checkpoints
  and partner runs that certify a trajectory; real-time TDVP and a kick after a quench on the ITensors backends.
- Finite temperature: purification on the doubled chain (energy, log Z, entropy, specific heat) and METTS.
- Dynamics: correlators at T = 0 and T > 0 from real time, windowed Fourier transforms, sum rules, detailed balance,
  the quantum Fisher information; the correction vector at T = 0 and T > 0 on the vendored DDMRG_FT_Spin engine
  (`vendor/ddmrg_ft`, with a Lanczos-breakdown fix and spawned frequency workers); free-fermion references.
- Finite cylinders: entanglement entropies and Schmidt spectra with charges at every bond (`entanglement=` of
  `run.ground_state`, per sweep on the ITensors backends), the ITensors state exported to TeNPy (`save_psi=`,
  `finite_cyl.load_mps`), kagome sector starts, loops and a sector pin, bulk energies, and the T matrix from a bulk
  cell closed into an infinite MPS.
- The `spin_model` reader is installed with the `models` extra, pinned to a tested commit.

- Lattices: chain (open, ring), square, triangular, honeycomb and kagome on open strips, cylinders and tori; neighbour
  shells of the infinite lattice; refusal of clusters too small for the requested shells; plaquettes, translations,
  momenta.
- One model format (ModelSpec, JSON, SHA-256 hash): any-range, many-body spin terms for spin 1/2 and 1; U(1) and
  SU(2) checks on the terms; builders for XXZ J1-J2-... models, bond lists, the AKLT and Majumdar-Ghosh chains.
- Finite two-site DMRG on TeNPy (U(1) or no symmetry; spin 1/2 and 1) and block2 (U(1) or SU(2); spin 1/2), with
  bond-dimension ramps, mixer, per-sweep records and a wall-time budget; observables S^z, S^z S^z and string order
  (TeNPy).
- Checks: the spec gate (a small instance through every backend against built-in exact diagonalization) and
  cross-backend agreement.
- Results as plain Python objects and as HDF5 + JSON files with a provenance record (code commit and version,
  engine and package versions, BLAS, threads, host, batch job id, model hash); `provenance.read_result`.
- Command line `dmrg run | spec-check | validate`; `dmrg run --help` lists every config key with its default, and
  unknown keys are refused with a suggestion.
- Threads chosen automatically (OMP_NUM_THREADS, else the process's CPUs; at most 4 for TeNPy, which gains little
  beyond that and slows down on many threads) for each engine; guards for block2 on
  FlexiBLAS with a multithreaded BLIS-family backend and for the nested-OpenMP state block2 leaves behind (every
  OpenMP runtime: GNU, Intel, LLVM); block2's working memory (`DMRG_SUITE_B2_MEM_GB`) checked before the run.
- block2 runs build their environments once per run instead of once per sweep, and are reproducible: the schedule's
  default seed 0, which block2 reads as "seed from the clock", reaches it as a fixed nonzero seed
  (`block2_backend.SEED0`; other seeds pass unchanged). Unconverged block2 runs with the default seed therefore
  repeat exactly instead of varying from run to run.
- Infinite MPS on TeNPy (iDMRG): infinite model specs (a unit cell cut from a long strip, terms into later cells),
  convergence stops, transfer-matrix spectra and correlation lengths by Delta S^z sector with the momenta (kx, ky)
  of each mode, momentum polarization, the central charge from entanglement scaling, the plane-wave excitation
  ansatz.
- Truncation analysis (extrapolation in the discarded weight with an error bar and a settle flag), excited states by
  orthogonality (TeNPy and block2), warm starts, and a scan protocol that flags hysteresis between starts.
- Anyon data on infinite cylinders: flux sectors, flux insertion and ramps, the topological entanglement entropy with
  an error bar, the modular T matrix and the S matrix (inferred or measured).
- Models: any spin S from 1/2 to 20, mixed spins, complex couplings (TeNPy); builders for the transverse-field Ising
  chain, the toric code (square and kagome), the BFG kagome model and its ring-exchange limit, fluxes; the static
  structure factor; `spin_model/1` model files with the optional `spin_model` package.
- ITensorMPS backend in Julia, on the CPU (`itensors`) or an NVIDIA GPU (`itensors-gpu`): finite DMRG, U(1) or
  dense, observables and real-time TDVP.
- Fixes carried by this release: TeNPy's mixer now switches off after `mixer_sweeps` (TeNPy re-activated it at every
  sweep); TeNPy's U(1) spin-1/2 start states are no longer spin-flipped; chains take their neighbour shells along the
  chain (an open chain's J2 bonds were missing); the plane-wave excitation ansatz recomputes the Schmidt values of a
  one-column state when they miss TeNPy's canonical-form test (they come from the first column of a two-column state
  and can differ from the tensors' own by ~1e-10, TeNPy's bar); states that pass are used unchanged.
- Clear errors when an engine is not installed; tests skip what needs a missing engine or package (the `engines`
  marker, and any test that reaches a missing engine).
- Examples (six one-minute runs against exact values), benchmarks (time to solution, overhead against the raw
  engines, thread scaling), documentation of the interface, conventions, performance and validation.
