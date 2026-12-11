# DMRG_Spin

Ground states, excitations, anyon data, time evolution, finite temperature and dynamical correlations of quantum
spin lattice models with the density-matrix renormalization group (DMRG) and its relatives, through one interface over three established engines: [TeNPy](https://github.com/tenpy/tenpy),
[block2](https://github.com/block-hczhai/block2-preview) and
[ITensorMPS](https://github.com/ITensor/ITensorMPS.jl) (Julia, CPU or NVIDIA GPU). You describe the lattice and the
Hamiltonian once; the library checks the model (declared symmetries are verified on its terms, small instances are
compared with exact diagonalization), runs it on the engine you choose, and writes the result with a full
provenance record.

The import name is `dmrg_suite`.

## What it computes

- **Finite MPS.** Ground states and the lowest state of a given S^z (U(1)) or total-spin S (SU(2)) sector by
  two-site DMRG with a bond-dimension ramp and a mixer; the next levels of a sector by orthogonality (excited
  states); warm starts from a previous state.
- **Truncation analysis.** The energy extrapolated to zero discarded weight, with an error bar and a flag when a
  bond-dimension stage was still moving; a scan protocol (seeded cold starts plus forward and backward warm chains)
  that flags hysteresis between starts.
- **Infinite MPS (iDMRG).** Energy per site with convergence stops; the transfer-matrix spectrum and correlation
  lengths by Delta S^z sector, with the momenta (kx, ky) of each mode; the central charge from entanglement
  scaling; momentum polarization (topological spins); the plane-wave excitation ansatz (dispersions, gaps).
- **Anyon data on infinite cylinders.** Flux sectors and flux insertion, the topological entanglement entropy with an
  error bar from a fit over cylinder widths, the modular T matrix from momentum polarization and the S matrix
  (inferred, or measured from overlaps of the sector states).
- **Finite cylinders.** Entanglement entropies (von Neumann, Renyi-2) at every bond and Schmidt spectra with their
  S^z charges, per sweep on the ITensors backends; loops and sector starts on kagome cylinders, a sector pin, the bulk
  energy per site; the modular T matrix from a bulk cell closed into an infinite MPS; the ITensors state exported to
  TeNPy.
- **Time evolution.** TEBD (Trotter orders 1, 2 and 4, swap gates for longer-range pairs) and one- or two-site TDVP
  (with a global subspace expansion) in real and imaginary time on TeNPy; real-time TDVP and a kick after a quench on
  the ITensors backends; checkpoints, and a partner run (twice the bond dimension, half the step) that certifies
  how long a trajectory can be trusted.
- **Finite temperature.** Purification on the doubled chain (energy, log Z, entropy, specific heat per beta) and
  minimally entangled typical thermal states (METTS).
- **Dynamics.** Correlation functions at T = 0 and T > 0 from real time, spectra by a windowed Fourier transform, sum
  rules, detailed balance, the quantum Fisher information; the correction vector (dynamical DMRG) at T = 0 and
  T > 0 on the vendored DDMRG_FT_Spin engine; free-fermion references for XX and transverse-field Ising chains.
- **Lattices.** Chain (open or ring), square, triangular, honeycomb and kagome, on open strips, cylinders and tori,
  with any number of neighbour shells (J1, J2, ...), plaquettes, translations and momenta; infinite cylinders cut
  from them.
- **Models.** Any sum of products of spin operators (S^z, S^+, S^-, S^x, S^y) on any sites, real or complex
  couplings, any spin S from 1/2 to 20, one S for all sites or one per site. Builders: J1-J2-... XXZ models, bond
  lists, the AKLT and Majumdar-Ghosh chains, the transverse-field Ising chain, the toric code (square and kagome),
  the Balents-Fisher-Girvin (BFG) kagome model and its ring-exchange limit, fluxes through a cylinder.
- **Observables.** <S^z_i>, <S^z_i S^z_j>, string order, the static structure factor S^zz(q); on infinite MPS,
  string and plaquette operators.
- **Exact diagonalization** of small instances (built in), for the checks.

| Engine | MPS | Symmetry | Spins | Terms |
|---|---|---|---|---|
| TeNPy | finite and infinite | U(1) (S^z) or none | any S from 1/2 to 20, mixed allowed | any range, any number of factors, complex couplings |
| block2 | finite | U(1) (S^z) or SU(2) | 1/2 | real couplings, one factor per site; SU(2): Heisenberg exchange J_ij S_i . S_j |
| ITensorMPS (`itensors`, `itensors-gpu`) | finite | U(1) (S^z) or none | 1/2, 1 | any range, complex couplings; also real-time TDVP |

Time evolution, finite temperature and real-time dynamics run on TeNPy (real-time TDVP also on ITensors); block2
runs ground states and excited states only. Asking a backend for something it does not offer raises `Unsupported`
with the reason; nothing falls back silently.

## Install

Python 3.11 or newer, on Linux. In a clone of this repository:

```bash
python -m venv .venv && source .venv/bin/activate
pip install ".[tenpy]"              # TeNPy backend (finite and infinite MPS)
pip install ".[block2]"             # block2 backend (SU(2) and the fastest finite U(1) runs)
pip install ".[tenpy,block2,test]"  # both, plus pytest
```

Either Python engine alone is enough; the library names the missing package when a backend is requested that is not
installed. The ITensors backends need Julia 1.10 and the Julia project in `dmrg_suite/backends/itensors`
(instantiate it once with `julia --project=dmrg_suite/backends/itensors -e "using Pkg; Pkg.instantiate()"`); see
[docs/features.md](docs/features.md#itensormps-backend-cpu-and-gpu). Two optional packages: reading `spin_model/1`
model files needs the separate `spin_model` package (`pip install ".[models]"`, pinned to a tested commit), and the
correction vector (`dmrg_suite.ddmrg`) needs the vendored DDMRG_FT_Spin engine (`pip install ./vendor/ddmrg_ft`);
every other feature works without them. For development use `pip install -e ...`;
results then record the git commit of the checkout.

## Quick start

```python
from dmrg_suite import lattice, model, run

lat = lattice.triangular(6, 4, "cylinder", nshells=2)      # 24-site YC4 cylinder, sites in column (MPS) order
spec = model.j_xxz(lat, J=(1.0, 0.125), Delta=1.0)         # J1-J2 Heisenberg; declares U(1) and SU(2)
gs, obs, prov = run.ground_state(spec, "block2", run.chi_ramp(512), symmetry="SU2", sector=0, out="yc4.h5")
print(gs.energy)                     # close to the exact -12.557868278150764 (examples/05 checks this)
for s in gs.sweeps:                  # energy, largest discarded weight, bond dimension, wall time per sweep
    print(s)
```

`run.ground_state` returns plain objects: a `GroundState` (energy, per-sweep records, backend and versions, the MPS
for TeNPy), a dict of observables and the provenance dict. With `out=...` it also writes an HDF5 file and a JSON
sidecar; `dmrg_suite.provenance.read_result(path)` reads either back.

An infinite chain, its correlation lengths and its gap:

```python
from dmrg_suite import excitations, infinite, model, run
from dmrg_suite.backends import Schedule

spec = model.xxz_chain_infinite(cell=2)                     # an infinite spec: N = the MPS unit cell
gs, _, _ = run.ground_state(spec, "tenpy", Schedule(chi=[128] * 60, mixer_sweeps=30, E_tol=1e-12))
print(gs.energy)                                            # energy per site; Bethe ansatz 1/4 - ln 2
infinite.transfer_spectrum(gs.psi, dsz=(0, 1), cell_length=2)   # eta and xi by Delta S^z sector
```

The same finite run from the command line:

```toml
# yc4.toml
[model]
lattice = {kind = "triangular", Lx = 6, Ly = 4, boundary = "cylinder"}
J = [1.0, 0.125]
[run]
backend = "block2"
symmetry = "SU2"
out = "yc4.h5"
[schedule]
chi_max = 512
```

```bash
dmrg run yc4.toml          # prints a JSON summary; `dmrg run --help` lists every key and its default
dmrg spec-check model.json # verify a model's declared symmetries; on <= 16 sites, every backend against ED
dmrg support model.json    # which tasks (ground state, spectrum, finite T, dynamics, quench) can run, and how
dmrg validate tier0        # the test tiers, from a source checkout
```

Unknown config keys are refused with the closest known key suggested.

## Documentation

- [docs/api.md](docs/api.md): lattices, the model format (ModelSpec), runs, schedules and results.
- [docs/features.md](docs/features.md): infinite MPS, truncation analysis and excited states, anyon data, momenta
  and excitations, the ITensors backend, `spin_model/1` files, time evolution, finite temperature and dynamics,
  finite cylinders; what each checks and which test fences it.
- [docs/conventions.md](docs/conventions.md): operator conventions, units, and traps in the engines that the library
  handles for you (and that matter if you drive them directly).
- [docs/performance.md](docs/performance.md): choosing a schedule, threads, memory, and many independent runs.
- [docs/validation.md](docs/validation.md): the test tiers, what each checks, and how to re-run them.
- [examples/](examples/): six runs of under a minute each, every one printed next to an exact value.
- [benchmarks/](benchmarks/): time to solution, overhead against the raw engines, and thread scaling.

## Validation

Every capability is tested against exact results: exact diagonalization (built in up to ~20 sites; QED_Spin for
18- to 24-site clusters), the Bethe ansatz, the exact AKLT, Majumdar-Ghosh and toric-code ground states, the Haldane
chain energy of White and Huse, published DMRG energies of kagome and triangular cylinders, free fermions for time
evolution and spectra, and ED thermodynamics and spectra at T > 0. All backends and
symmetry modes agree with exact diagonalization to 1e-9 or better in energy on chains and on 16- and 24-site
triangular cylinders. See [docs/validation.md](docs/validation.md).

## Limits

- block2: finite MPS, spin 1/2 and real couplings; its SU(2) mode takes Heisenberg exchange terms only. No
  observables from block2 yet (use TeNPy for correlations).
- Infinite MPS run on TeNPy only; time evolution is on finite MPS.
- Purification needs a bond dimension up to d^N on the doubled chain at low temperature: judge it by a partner run
  at larger chi. The T > 0 correction vector is limited by its own bond dimension; the time-domain route is the
  checked one ([docs/features.md](docs/features.md#time-evolution-finite-temperature-and-dynamics)).
- The ITensors backends keep the state in their Julia process: measure or evolve right after the run.
- A model must declare the symmetries it uses; the library verifies them, but does not detect undeclared ones.
- One or two sites: TeNPy solves a finite chain of 1 or 2 sites exactly (one two-site block); block2, the ITensors
  backends, two-site TDVP and the correction vector refuse a single site; iDMRG needs a unit cell of 2 or more sites.

## Citing

If you use DMRG_Spin, cite it (see [CITATION.cff](CITATION.cff)) and the engine you ran: for TeNPy,
J. Hauschild and F. Pollmann, SciPost Phys. Lect. Notes 5 (2018); for block2, H. Zhai et al., J. Chem. Phys. 159,
234801 (2023); for ITensorMPS, M. Fishman, S. R. White and E. M. Stoudenmire, SciPost Phys. Codebases 4 (2022).
Each engine's documentation lists any further papers it asks to be cited.

## License

MIT; see [LICENSE](LICENSE).
