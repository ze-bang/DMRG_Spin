# Python interface

Three modules carry a run: `lattice` (geometry), `model` (the Hamiltonian as a ModelSpec) and `run` (checked DMRG
runs). Every function below has a docstring with the details; `help(dmrg_suite.run.ground_state)` shows it.

## Lattices: `dmrg_suite.lattice`

```python
lattice.chain(L, boundary="open" | "ring", nshells=2)
lattice.square(Lx, Ly, boundary="open" | "cylinder" | "torus", nshells=2, order="column")
lattice.triangular(Lx, Ly, boundary="cylinder", ...)     # YC: a bond direction runs around the cylinder
lattice.honeycomb(Lx, Ly, boundary="cylinder", ...)      # 2 sites per cell
lattice.kagome(Lx, Ly, boundary="cylinder", ...)         # 3 sites per cell
lattice.build(kind, Lx, Ly, boundary, order, nshells, allow_alias=False)
```

`Lx` cells along the MPS direction, `Ly` cells around (the cylinder is periodic along `Ly`). Sites are numbered
along the MPS path: `order="column"` (x outer, then y, then sublattice) or `"row"`. A `Lattice` has `N`, `coords`
(site -> (x, y, sublattice)), `positions`, `bonds` (shell k -> list of (i, j), i < j; shell 1 = nearest neighbours,
shell 2 = second neighbours, ... of the infinite lattice), `plaquettes`, `translations` and `momenta()`. A periodic
cluster too small for the requested shells (a pair of sites joined by two images) is refused with `AliasError`
unless `allow_alias=True`.

## Models: `dmrg_suite.model`

A `ModelSpec` is a list of terms `c * op_1[site_1] op_2[site_2] ...` (any range, any number of factors; the
rightmost factor acts first) with operators `Sz`, `Sp`, `Sm`, `Sx`, `Sy`, `Id` (spin matrices, hbar = 1), a site type
(spin 1/2 or 1), and the symmetries it declares (`"U1:Sz"`, `"SU2"`). It serializes to JSON (`spec.to_json()`,
`ModelSpec.load(path)`), and its SHA-256 (`spec.hash()`) identifies the model in every result.

```python
model.j_xxz(lat, J=(J1, J2, ...), Delta=1.0)   # sum_k J_k sum_<ij>_k (Sx Sx + Sy Sy + Delta Sz Sz); SU2 if Delta = 1
model.bond_list(N, [(i, j, J), ...])           # Heisenberg exchange on explicit bonds
model.aklt_chain(L), model.majumdar_ghosh_chain(L)
model.ModelSpec(N=4, terms=[(0.5, (("Sx", 0), ("Sx", 2))), ...], symmetry=[...])   # anything else
model.check_symmetry(spec, "U1:Sz")            # raises SymmetryError if not declared or not true of the terms
```

## Runs: `dmrg_suite.run`

```python
gs, obs, prov = run.ground_state(spec, backend="tenpy", schedule=run.chi_ramp(256), symmetry="U1:Sz", sector=0,
                                 measure=(), out=None, threads=None)
run.excited(spec, backend, schedule, sector=0, n_states=3)   # the lowest levels of one sector, by orthogonality
                                   # (at most the sector's states; extra["sector_states"] when it holds fewer)
run.spec_gate(spec, tol=1e-9)      # small instance: every installed backend and symmetry mode against ED
run.cross_backend(spec, schedule)  # every claiming backend on one schedule; energies must agree
run.claims(spec)                   # the (backend, symmetry) pairs that can run this spec
run.check_excited(spec, backend, symmetry)   # the checks run.excited makes before it runs (raises with the reason)
```

`backend` is `"tenpy"`, `"block2"`, `"itensors"` or `"itensors-gpu"`. `ground_state` also takes `psi0` (a warm
start from a previous `gs.psi`), `keep_state` (block2: keep the final MPS for a warm start) and `truncation` (a dict
of `truncation.analyse` options: the energy extrapolated to zero discarded weight goes to
`gs.extra["truncation"]`). An infinite spec (`"bc": "infinite"`) runs iDMRG on TeNPy; its `gs.energy` is per site.
TeNPy runs write one progress line per finished sweep on the `dmrg_suite` logger; set `DMRG_SUITE_LOG=info` to print
them to stderr ([performance.md](performance.md), "Watching a long run").

`sector` is 2 S^z for U(1) and 2 S for SU(2). `measure` takes `"Sz"`, `"SzSz"`, `"string"` (TeNPy) and
`"variance"` (block2: of the kept state at the end of every chi stage, in `gs.extra["stages"]`; itensors). A requested
symmetry must be declared by the spec and true of its terms, and the backend must offer it; otherwise the call
raises before any work.

### Schedules

`run.chi_ramp(chi_max, chi0=32, final_sweeps=4, sweeps_per_stage=1, mixer=1e-5, cutoff=1e-12, solver_tol=1e-10)`
gives bond dimensions chi0, 2 chi0, ... below chi_max (mixer on), then `final_sweeps` at chi_max (mixer on for the
first only). `backends.Schedule(chi=[...], mixer_sweeps=..., ...)` sets every sweep by hand. See
[performance.md](performance.md) for how to choose one. Finite MPS on block2 and the itensors backends: a run of equal
entries of `chi` is a chi stage, `stage_E_tol` ends a stage once its energy changed by at most that in two sweeps in
a row without the mixer, and `stage_mixer_sweeps` puts the mixer on for the first sweeps of every stage
([features.md](features.md), "Converged energies").

### Results

- `GroundState`: `energy`, `sweeps` (one dict per sweep: `sweep`, `energy`, `max_discarded_weight`, `chi`,
  `wall_s`), `backend`, `backend_version`, `symmetry`, `sector`, `wall_s`, `psi` (the TeNPy MPS; for block2 a
  `Block2State` with `keep_state=True`, else None; for ITensors a handle to the state in its Julia process) and
  `extra` (schedule, MPO bond dimension, threads and BLAS settings used).
- observables: a dict of numpy arrays.
- provenance: a dict with the code commit and version, engine and package versions, BLAS, threads, host, batch job
  id, call, config, model hash, seed and times.
- `out="name.h5"` writes the HDF5 file (schema `dmrg_suite.result/1`) and `name.json`; read them back with
  `dmrg_suite.provenance.read_result(path)`.

### Errors

`Unsupported` (a backend does not offer the combination), `BackendNotInstalled` (its engine is not installed; the
message names the package), `SymmetryError`, `AliasError`, `GateFailure` (a check against a reference failed),
`DirtyTreeError` (a result would be written from a git checkout with uncommitted changes; pass `allow_dirty=True`
to write it anyway, which is recorded).

## Other modules

| Module | What it holds |
|---|---|
| `dmrg_suite.infinite` | transfer-matrix spectrum and correlation lengths by Delta S^z sector, momenta of the modes, momentum polarization, string and plaquette expectations, central charge from entanglement scaling |
| `dmrg_suite.excitations` | the plane-wave excitation ansatz on infinite MPS |
| `dmrg_suite.anyons` | flux sectors, flux insertion and ramps, the entropy extrapolation and the TEE fit, T and S |
| `dmrg_suite.truncation` | `trunc_ramp` schedules and the extrapolation in the discarded weight with its error bar |
| `dmrg_suite.scan` | the scan protocol over a parameter, with its hysteresis flag |
| `dmrg_suite.observables` | the static structure factor S^zz(q) from measured correlations |
| `dmrg_suite.ed` | exact diagonalization of small specs (sectors, a given basis, momentum-resolved levels) |
| `dmrg_suite.spinmodel` | reading and writing `spin_model/1` files (needs the `spin_model` package); `support(spec)`, every backend's claim or refusal for ground states; `support_answer(file)`, the task-level answer below |
| `dmrg_suite.tasks` | the `support/1` answer: for each task (ground_state, spectrum, thermodynamics, dynamics, quench, classical_order) whether the suite can run it on a model file, the engine that would, and every engine's verdict with its reason |
| `dmrg_suite.tier2`, `tier2_s3`, `tier2_s4`, `tier3` | the validation drivers of tiers 2 and 3 ([validation.md](validation.md)) |

[features.md](features.md) shows each in use, with the test that fences it.

## Which tasks can run on a model: `spinmodel.support_answer`

```python
ans = spinmodel.support_answer("model.json")        # or a ModelSpec, a document or JSON text; cluster= as in load
ans["tasks"]["spectrum"]   # {"can": True, "engine": "tenpy/U1:Sz/excited", "cost": None, "reasons": [], "engines": {...}}
```

```bash
dmrg support model.json                                   # the same answer as JSON; nothing is run
dmrg support chain.json --cluster '{"L": [2], "bc": "infinite"}'
```

The answer (schema name `support/1`, a format shared by several spin codes so that one planner can ask each of them
the same question) lists six tasks. For each: `can`, `engine` (the first engine that can, in the order below),
`cost` (null: no estimate yet), `reasons` (one sentence per obstacle when it cannot), `engines` (every engine's
verdict and reason) and, for the excitation ansatz, `approximation`. Each verdict comes from the check its own run
makes first, so the answer and a run agree.

| Task | Engines, in order of preference | The check |
|---|---|---|
| `ground_state` | `<backend>/<symmetry>`: tenpy (U1:Sz, none), block2 (SU2, U1:Sz), itensors (U1:Sz, none); iDMRG on tenpy for infinite MPS | `spinmodel.support` |
| `spectrum` | finite MPS: `<backend>/<symmetry>/excited` (tenpy, block2; levels by orthogonality); infinite MPS: `tenpy/excitation-ansatz` | `run.check_excited`; `excitations.check` |
| `thermodynamics` | `tenpy/purification`, `tenpy/metts` | `thermal.engine_support` |
| `dynamics` | `tenpy/tdvp`, `tenpy/tebd`, `itensors/tdvp` (real time), `ddmrg` (correction vector) | `evolve.support` and, for itensors, the backend's check; `ddmrg.to_chain` |
| `quench` | `tenpy/tdvp`, `tenpy/tebd`, `itensors/tdvp` | as for dynamics |
| `classical_order` | none | |

A model file the reader refuses as a whole (for example a non-Hermitian H) gets every task refused with that reason.
