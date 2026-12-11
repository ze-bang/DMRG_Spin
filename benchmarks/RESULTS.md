# Benchmark results

Measured with development version 0.1.0 (its TeNPy and block2 ground-state code is that of 1.1.0 and 1.2.0) on one cluster node with two AMD EPYC 9655 processors (192 cores), Python 3.14, TeNPy
1.1.1 and block2 0.5.4. numpy and scipy there use FlexiBLAS with the AOCL backend (a multithreaded BLIS-family BLAS);
block2 runs on OpenBLAS at one thread inside its own threads (the library's BLAS guard, [../docs/conventions.md](../docs/conventions.md)).
Each run had the cores its table lists, in a batch job of its own unless said otherwise. Energies at fixed settings
are identical to those of the development version before the speed changes (to 2e-13 in the tier-2 rows).

Reproduce with the scripts in this folder (each appends one JSON line per run; `report.py` makes the tables):

```bash
python benchmarks/tts.py chain100 block2-su2 --ramp 256 --label default --out tts.jsonl
python benchmarks/tts.py tri_yc6 block2-u1 --chis 256,512,1024,1024,2048,2048 --mixer-sweeps 4 --threads 16 --out tts.jsonl
python benchmarks/overhead.py tri_yc6 tenpy-u1 suite --chis 256,512,512 --threads 1 --out over.jsonl   # and: raw
python benchmarks/report.py tts.jsonl over.jsonl
```

Problems (`benchmarks/models.py`): `chain100`, the open Heisenberg chain of 100 sites; `tri_yc6`, the triangular
J1-J2 Heisenberg model (J2 = 0.125) on a YC6 cylinder of 8 x 6 = 48 sites; `kagome_yc8`, the kagome Heisenberg model
on a YC8 cylinder of 4 x 4 unit cells = 48 sites. Modes: `tenpy-u1` (TeNPy, U(1)), `block2-u1` (block2, U(1)),
`block2-su2` (block2, SU(2); bond dimensions count multiplets).

## 1. Time to solution: Heisenberg chain, 100 sites (8 threads)

E_ref = -44.1277398933, the lowest energy of all runs (block2 SU(2) at 512 multiplets, ten sweeps, solver tolerance
1e-13). "Default" is `chi_ramp(256)`: bond dimension 32, 64, 128 with the mixer, then four sweeps at 256. The last
column is the first sweep within 1e-8 of E_ref and the sweep time spent up to it.

| mode | schedule | sweeps | total sweep time (s) | final E - E_ref | to 1e-8: sweep, s |
|---|---|---|---|---|---|
| block2-su2 | default | 7 | 5.7 | 3.7e-10 | 2, 1.1 |
| block2-su2 | final_sweeps=2 | 5 | 14.6 | 4.0e-10 | 2, 4.0 |
| block2-su2 | chi0=128 | 5 | 13.5 | 5.1e-11 | 2, 5.4 |
| block2-su2 | sweeps_per_stage=2 | 10 | 7.1 | 5.3e-10 | 3, 1.3 |
| block2-su2 | mixer=1e-4 | 7 | 6.0 | 3.0e-10 | 2, 1.1 |
| block2-su2 | solver_tol=1e-12 | 7 | 8.2 | 2.2e-12 | 2, 1.5 |
| block2-u1 | default | 7 | 14.8 | 4.1e-10 | 3, 2.8 |
| block2-u1 | final_sweeps=2 | 5 | 8.5 | 4.2e-10 | 3, 2.9 |
| block2-u1 | chi0=128 | 5 | 18.6 | 2.2e-10 | 2, 9.3 |
| block2-u1 | sweeps_per_stage=2 | 10 | 15.0 | 3.8e-10 | 5, 3.2 |
| block2-u1 | mixer=1e-4 | 7 | 13.4 | 4.4e-10 | 3, 2.6 |
| block2-u1 | solver_tol=1e-12 | 7 | 15.4 | 8.5e-12 | 3, 4.0 |
| tenpy-u1 | default | 7 | 26.6 | 9.2e-12 | 3, 9.1 |
| tenpy-u1 | final_sweeps=2 | 5 | 20.2 | 8.7e-12 | 3, 9.4 |
| tenpy-u1 | chi0=128 | 5 | 37.1 | 9.2e-12 | 2, 16.9 |
| tenpy-u1 | sweeps_per_stage=2 | 10 | 40.6 | 9.0e-12 | 5, 13.1 |
| tenpy-u1 | mixer=1e-4 | 7 | 32.3 | 1.6e-11 | 3, 9.7 |
| tenpy-u1 | solver_tol=1e-12 | 7 | 33.4 | 9.2e-12 | 3, 10.5 |

Every mode is within 1e-8 by the second or third sweep of the default ramp. On a chain the four sweeps at `chi_max`
are more than needed (`final_sweeps=2` ends at the same energy in five sweeps instead of seven); the default keeps
four because frustrated cylinders need them (section 2). Starting higher (`chi0=128`) costs more, not less. block2's
energies stop at about 4e-10 with the default solver tolerance 1e-10; `solver_tol=1e-12` reaches 1e-11.

## 2. Cylinders: triangular YC6 and kagome YC8 (48 sites)

One sweep per bond dimension up to 1024, then two each at 1024 and 2048, the mixer on for the first four sweeps;
block2 on 16 threads with a 45-minute budget, TeNPy on 4 threads (its best, section 4) without one. E_ref is the
lowest energy reached (block2 SU(2); not an extrapolated value). Energies are totals for 48 sites; t is that sweep's
wall time.

**tri_yc6**, E_ref = -24.10971784

| sweep | chi | block2-su2: E, t (s) | block2-u1: E, t (s) | tenpy-u1: E, t (s) |
|---|---|---|---|---|
| 1 | 256 | -24.09702918, 4 | -24.07567749, 7 | -24.06515326, 11 |
| 2 | 512 | -24.10953115, 44 | -24.10756109, 38 | -24.10748122, 61 |
| 3 | 1024 | -24.10970478, 266 | -24.10921127, 172 | -24.10914533, 222 |
| 4 | 1024 | -24.10970622, 105 | -24.10926984, 184 | -24.10923248, 271 |
| 5 | 2048 | -24.10971776, 403 | -24.10963861, 765 | -24.10963496, 972 |
| 6 | 2048 | -24.10971784, 395 | -24.10964374, 596 | -24.10964029, 2027 |

**kagome_yc8**, E_ref = -20.72856778 (block2 stopped at its budget after sweep 4)

| sweep | chi | block2-su2: E, t (s) | block2-u1: E, t (s) | tenpy-u1: E, t (s) |
|---|---|---|---|---|
| 1 | 256 | -20.43442811, 6 | -20.20985713, 9 | -20.39940726, 6 |
| 2 | 512 | -20.65999583, 94 | -20.63229330, 57 | -20.63557895, 37 |
| 3 | 1024 | -20.72816752, 511 | -20.66210614, 296 | -20.68581452, 139 |
| 4 | 1024 | -20.72856778, 318 | -20.67394608, 516 | -20.70995058, 170 |
| 5 | 2048 | | | -20.72685107, 508 |
| 6 | 2048 | | | -20.72718037, 628 |

Peak memory: block2 SU(2) 7.6 GB (YC6 at 2048 multiplets), block2 U(1) 5.8 GB, TeNPy 10.9 GB (both at chi 2048).

What this shows: on singlet ground states SU(2) is the fast route (YC6: 1e-4 per site from E_ref after two sweeps,
49 s); U(1) at chi 2048 ends 7.4e-5 (block2) and 7.8e-5 (TeNPy) above SU(2) at 2048 multiplets in total energy. On
the kagome cylinder U(1) runs need more sweeps at each bond dimension than this schedule gives them (block2 U(1) is
still 1e-3 per site high after sweep 4). At chi 2048 a TeNPy sweep on 4 cores took 1.3-3.4 times as long as a
block2 U(1) sweep on 16.

## 3. Overhead against the raw engines

The same Hamiltonian (same bond list, site order, start state) and the same sweeps, written directly against TeNPy
(`CouplingMPOModel` + `TwoSiteDMRGEngine`) or block2 (`DMRGDriver`, one `dmrg()` call), against the library's
`run.ground_state` with a result file written; "previous" is the development version before the speed changes.
One thread, interleaved rounds in one job; every arm starts block2 from the same random state (`--seed`). Times are
model construction to final energy, median with the (min-max) range of the rounds.

| mode | threads | chis | raw (s) | suite (s) | overhead | previous (s) | E suite - E raw | rounds |
|---|---|---|---|---|---|---|---|---|
| tenpy-u1 | 1 | 256,512,512 | 240.7 (237-243) | 244.9 (243-250) | +1.8% | 241.5 (241-244) | 7.2e-6 | 3 |
| block2-su2 | 1 | 256,512,512 | 387.6 (387-403) | 391.2 (386-411) | +0.9% | 391.8 (392-393) | 0 | 4 |
| block2-u1 | 1 | 256,512,512 | 171.3 (171-181) | 183.4 (183-205) | +7.1% * | 186.2 (186-186) | 8.3e-7 | 3 |

- block2 SU(2): the library and the raw script do the same computation (the same energy to the last digit) and the
  library adds 0.9 % (0.5 % in the engine's own time), within the 3 % target. The slowest suite round is the first
  in the job, which also loads block2's SU(2) extension.
- TeNPy: the library adds 1.8 % (4 s of 241 s), within the 3 % target.
- \* block2 U(1) and TeNPy: the library builds the same Hamiltonian from the same terms in another order (sorted by
  site), which changes the rounding and hence the sweep path, so the energies at chi 512 (not converged) differ, and
  so does the work. This, not the library, is the U(1) difference: the same block2 U(1) run with the terms in four
  different orders built MPOs of the same size (bond dimension 39) and took 17.6-19.7 s on 16 threads, 18.5 s in the
  library's order and 18.7 s in the raw script's. The library's own work is the same in every mode (next point).
- Where the library's own time goes (cProfile, 24-site YC4 cylinder, every mode): model build, symmetry checks,
  provenance and the result file take under 0.1 s per run. The first block2 run in a process also loads block2's
  extension (about 6 s).
- Before development version 0.1.0 block2 started every run from a different random state (it reads seed 0 as "seed from the
  clock"; seed 0 now reaches it as a fixed nonzero seed), and repeated block2 runs varied by up to 30 % (up to 65 %
  on 16 threads); the 16-thread overhead runs of that version are therefore not shown.

## 4. Threads

`tri_yc6`, sweeps at chi 256, 512, 1024 (the mixer on the first two); the time of the last sweep, one job per
thread count, every engine at the thread count given (explicit `threads`). Speed-up is T(1)/T(n), parallel
efficiency T(1)/(n T(n)), CPU efficiency the job's CPU time / (wall time x threads).

| threads | block2-su2 (s) | speed-up | block2-u1 (s) | speed-up | tenpy-u1 (s) | speed-up |
|---|---|---|---|---|---|---|
| 1 | 1321.5 | 1.0 | 650.6 | 1.0 | 412.3 | 1.0 |
| 2 | 657.1 | 2.0 | 425.4 | 1.5 | 314.6 | 1.3 |
| 4 | 403.3 | 3.3 | 227.6 | 2.9 | 254.8 | 1.6 |
| 8 | 361.0 | 3.7 | 177.7 | 3.7 | 481.1 | 0.9 |
| 16 | 193.9 | 6.8 | 159.5 | 4.1 | 2288 * | 0.2 |
| 32 | 294.5 | 4.5 | 90.9 | 7.2 | no result ** | |
| 64 | 187.8 | 7.0 | 93.6 | 6.9 | 378.4 | 1.1 |
| 192 | 258.2 | 5.1 | 84.8 | 7.7 | 339.3 | 1.2 |

CPU efficiency (whole run), block2 SU(2): 0.98 on 1 thread, 0.86 on 4, 0.73 on 16, 0.51 on 192; block2 U(1): 0.96,
0.92, 0.79, 0.73; TeNPy: 0.99, 0.61 on 4, 0.63 on 8, 0.09 on 192. Repeated block2 runs (from different random start
states, section 3) varied by up to 65 %, so single entries (such as SU(2) at 32 threads) are noisy.
\* From the 16-thread overhead runs of the same problem; in the 16-thread scaling job the TeNPy run did not finish.
\*\* The job reached its time limit before the TeNPy run finished.

- block2 gains up to 16-32 threads and no more beyond. One run per 16-32 cores is the efficient use of a large node.
- TeNPy works on many small charge blocks and gains little from BLAS threads: 1.6 x on 4 threads, slower on 8, and on
  AOCL-BLAS more than five times slower on 16. With FlexiBLAS switched to
  OpenBLAS (`FLEXIBLAS=OPENBLAS`) the same run had no breakdown but no gain either: whole run 405 s on 4 threads, 408 s
  on 8, 500 s on 16 (AOCL on one thread: 484 s). The library therefore gives TeNPy at most 4 threads unless asked
  for more; to use a node with TeNPy, run several points at once ([../docs/performance.md](../docs/performance.md)).
- The same holds for a stock install from PyPI (Python 3.12 container, numpy and scipy each with their own OpenBLAS):
  the whole `tri_yc6` run took 684 s on one thread, 480 s on 4 and 487 s on 8. On a small problem (open Heisenberg
  chain of 20 sites, chi up to 283) many threads are ruinous: 3.3 s on one thread, 3.5 s on 4, 4.6 s on 8, 61 s on
  16. Holding scipy's OpenBLAS at one thread there gives 5.3 s on 16, but on the cylinder it makes 8 threads slower
  (778 s), so the cap of 4 is the remedy on both BLAS setups. With it, the full test suite at `OMP_NUM_THREADS=8` on
  a stock install takes 3 minutes; without it, 48.
