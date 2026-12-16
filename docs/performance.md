# Performance: schedules, threads, memory, scans

Measured numbers (time to solution, overhead against the raw engines, thread scaling) are in
[../benchmarks/RESULTS.md](../benchmarks/RESULTS.md); the scripts that produce them are in [../benchmarks](../benchmarks).

## Choosing a schedule

`run.chi_ramp(chi_max)` is the default: bond dimension 32, 64, ... below `chi_max` with the mixer on (one sweep each),
then four sweeps at `chi_max`, the mixer on for the first of them only. Read the per-sweep record (`gs.sweeps`) to
judge a run:

- **Converged at this bond dimension** when the energy change over the last sweeps at `chi_max` is well below the
  accuracy you need and the largest discarded weight has stopped changing. If the energy still drops, add
  `final_sweeps`.
- **Converged in bond dimension** when the energy changes little between `chi_max` and `2 chi_max`; the discarded
  weight at `chi_max` is the usual proxy for the remaining error (on cylinders the energy error is roughly linear in it).
- **Stuck** (the energy stops early far from the expected value, typically in frustrated 2D models): keep the mixer on
  longer (`sweeps_per_stage=2`), or a larger `mixer` (1e-4) for the ramp.
- The ramp is cheap: the sweeps at `chi_max` cost most of the run, because a sweep costs about chi^3. Starting
  higher (`chi0`) saves little and can trap the state; adding sweeps at `chi_max` costs the most.
- For energies to 1e-10, set `solver_tol=1e-12`; the default 1e-10 limits the energy to about that level.
- In SU(2) mode (block2) chi counts multiplets: on a singlet ground state of a Heisenberg model, 512 multiplets reach
  the accuracy of several thousand U(1) states at a fraction of the cost.

## Watching a long run

A TeNPy run (finite DMRG, excited states, iDMRG, and the flux ramp of `anyons.flux_ramp`) writes progress lines on the
`dmrg_suite` logger while it runs: one when it starts, one per finished sweep and one when it ends (one per flux step
in a ramp). To see them, set the environment variable `DMRG_SUITE_LOG=info` (the lines go to stderr with a timestamp,
each flushed at once), or configure logging at INFO in your driver (`logging.basicConfig(level=logging.INFO)`). In a
batch job they show in the job's log as the run goes, so a pilot run gives the time per sweep at each bond dimension,
and a run stopped by its time limit shows how far it got. A sweep line reads, for example,

    2026-12-13 10:15:02,114 dmrg_suite.backends.tenpy_backend INFO tenpy iDMRG sweep 7/40: chi 1024, E/site -0.436112840117, dE -2.104e-06, max discarded weight 3.512e-06, S(bond 0) 2.418335, 812.4 s

that is: the sweep and the most sweeps the schedule allows; the largest bond dimension; the energy (per site for
iDMRG) and its change since the line before; the largest discarded weight of the sweep; the entanglement entropy at the
middle bond (finite) or at the cut between unit cells (iDMRG); the wall seconds since the line before. iDMRG records
`gs.sweeps` at its convergence checks (every `check_every` sweeps); those lines end in ", check" and carry the recorded
values, the others TeNPy's estimate from that sweep. The lines change no number of a run. Unset, nothing is printed,
as in earlier versions. block2 and the ITensors backends do not write these lines.

## Threads

`threads=None` (the default) uses `OMP_NUM_THREADS` if it is set, else every CPU the process may run on (its affinity
mask, which batch schedulers set to the allocation); for TeNPy at most 4 of them. block2 runs that many OpenMP
threads with BLAS held at one thread inside them; TeNPy runs BLAS at that many threads (through threadpoolctl, or
FlexiBLAS directly). The count used is recorded in `gs.extra["threads"]` and in the provenance. Pass `threads=n` (or
`[run] threads = n`) to override; an explicit count is used as given.

How the engines scale (48-site triangular cylinder, sweep at chi 1024; the tables are in
[../benchmarks/RESULTS.md](../benchmarks/RESULTS.md)):

- **block2** threads its own loops over operator blocks and keeps gaining to 16-32 threads: U(1) 651 s per sweep on
  one thread, 160 s on 16, 91 s on 32; SU(2) 1322 s on one, 194 s on 16. Beyond 32 the gain stops. Give one block2
  run 16-32 cores.
- **TeNPy** threads only through BLAS, on many small charge blocks, and gains little: 412 s on one thread, 255 s on 4,
  and slower again beyond (481 s on 8; with a multithreaded BLIS-family BLAS such as AOCL, 2288 s on 16).
  Hence the automatic cap of 4. To use more cores with TeNPy, run several points at once (below).

## Memory

- TeNPy keeps the MPS and environments in memory: roughly N chi^2 d D numbers for the environments (D the MPO bond
  dimension); a 48-site cylinder at chi 4096 needs tens of GB.
- block2 allocates a fixed working stack, 4 GB by default; set `DMRG_SUITE_B2_MEM_GB` (for example to 80 % of the
  memory you have) for large bond dimensions. block2's scratch files go to `DMRG_SUITE_SCRATCH` (default: the system
  temporary directory); point it at fast local disk.

## Many independent runs (scans)

A scan over parameters is many independent runs; it is faster to run several at once than to give one run every core.

- One process per point, each with `threads = cores / k` for k simultaneous runs: set `OMP_NUM_THREADS` per process
  (or `threads=` / `[run] threads`), never more threads in total than cores. For TeNPy, k = cores / 4 runs of 4
  threads each use a node far better than one run on all of it.
- With a batch scheduler, one job (or one array task) per point, each asking for the cores it uses; with plain shell,
  for example `parallel -j 4 'OMP_NUM_THREADS=8 dmrg run {}' ::: configs/*.toml` on a 32-core machine.
- Write one result file per point (`[run] out`), or collect the JSON summaries that `dmrg run` prints into one file;
  every result carries its model hash and parameters, so files can be matched to points afterwards.
- Warm starts between neighbouring points are not offered yet: each run starts from a product state.
