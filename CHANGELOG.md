# Changelog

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
