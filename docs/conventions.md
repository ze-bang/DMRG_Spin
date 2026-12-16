# Conventions and traps

## Conventions

- Spin operators are spin matrices, not Pauli matrices: S^z = +-1/2 for spin 1/2, hbar = 1. S^+ and S^- are the
  raising and lowering operators, so S_i . S_j = S^z_i S^z_j + (S^+_i S^-_j + S^-_i S^+_j) / 2.
- In a term `c * op_1[s_1] op_2[s_2] ...` the rightmost factor acts first.
- `sector` is 2 S^z (U(1)) or 2 S (SU(2)): `sector=2` is S^z = 1, or the S = 1 multiplet.
- In SU(2) mode the bond dimension counts multiplets, so chi = 512 in SU(2) holds many more states than chi = 512 in
  U(1).
- `Schedule.cutoff` discards singular values below it, on every backend.
- A schedule of n sweeps runs n full sweeps (left to right and back) on every backend.

## Traps in the engines, handled by the library

These matter if you drive the engines directly; through this library they are handled and each is fenced by a test.

- block2 needs `SymmetryTypes.SGB` for spin models (`SZ` fails in the MPO build), and in SU(2) mode
  `finalize(adjust_order=False)`; the SU(2) form of J S_i . S_j is the term `(T+T)0` with coefficient
  -sqrt(3)/2 J. In SU(2) mode the target 2S goes in `initialize_system(spin=...)`: a nonzero `heis_twosz` there
  gives "Cannot generate initial guess".
- block2's `cutoff` is a threshold on squared singular values (density-matrix weights), TeNPy's `svd_min` on singular
  values. The library passes `cutoff**2` to block2. Passing the same number to both leaves block2 discarding far
  more: on a 24-site cylinder the energy stays 3e-9 high at any bond dimension with cutoff 1e-12.
- TeNPy runs `max_sweeps + 1` sweeps; the library passes n - 1 for n.
- An energy accuracy of 1e-10 needs a local eigensolver tolerance below it (`solver_tol=1e-12`).
- Calling block2's `DMRGDriver.dmrg` once per sweep rebuilds every environment block each time; the library builds
  them once per run (runs with projected states, `run.excited` on block2, still call it once per sweep).
- block2 reads `Random.rand_seed(0)` as "seed from the clock": a run with seed 0 starts from a different random state
  every time. The library passes every other seed unchanged and replaces 0 by a fixed nonzero seed
  (`block2_backend.block2_seed`), so every seed, the default 0 included, repeats exactly.
- TeNPy re-activates its mixer at every `chi_list` entry unless `chi_list_reactivates_mixer=False`; with one entry
  per sweep the mixer would never switch off (energies at a given chi stay above the converged value, e.g. 9e-9 on an
  18-site cylinder at exact chi, and discarded weights are inflated). The library passes False;
  `extra["mixer_on_at_end"]` records the mixer's state at the end of a run.
- TeNPy 1.1 ends a DMRG run with a check that raises `TenpyInconsistencyError` when a bond of the last sweep discarded
  more than 1e-4 of the weight (its option `max_trunc_err`), and the whole run is lost. The library passes
  `max_trunc_err=None` to every TeNPy DMRG and time-evolution engine (finite, excited states, iDMRG, TDVP, MPO
  evolution), so such a run returns its truncated state with TeNPy's `TenpyInconsistencyWarning`;
  `max_discarded_weight` in each record of `gs.sweeps` says how truncated it is.
- TeNPy's `orthogonal_to` (excited states) projects, at each two-site update, the normalised local projection of
  every earlier state out of the local space; its Gram-Schmidt keeps a projection down to norm 1e-14. Where an
  earlier state has no weight in the local space (with the mixer off and the bond bases shrunk to the state's own),
  that projection is rounding noise, normalised into a random direction the update must avoid: on the 3 x 4 periodic
  ring-exchange cluster the second S^z = 0 level rose from the exact level to 1e-5 - 3e-4 above it and never settled.
  The library's excited-state engine drops projections below norm `ORTHO_DROP_TOL` = 1e-6 (`tenpy_backend`;
  `extra["ortho_dropped"]` counts the updates where one was dropped).
- TeNPy's `MPS.from_product_state(sites, [int, ...])` reads the integers in a site's *unsorted* basis (its default
  `permute=True`), while `site.get_op(...)` is in the charge-sorted one; on `SpinHalfSite(conserve="Sz")` the two
  orders are reversed (sorted: down, up), so a start built from `get_op("Sz")` is spin-flipped: sector 2 S^z = s runs
  as -s (the same energies unless a term is odd under a global spin flip, such as a field along z). The library
  passes `permute=False`.
- Chains (`lattice.chain`) are one row: shell k joins sites k apart (L - k bonds open, L on a ring).

## Infinite MPS, momenta and anyons

- Infinite MPS: TeNPy checks convergence every `check_every` sweeps (default 10) and runs whole checks, so a schedule
  of n sweeps runs n rounded up to a multiple of it. `gs.energy` is per site.
- TeNPy's iDMRG with a mixer can return a state that keeps Schmidt values far below its own `svd_min` (1e-16 down to
  exact zeros), even after many sweeps without the mixer. Its norm test passes and its energy is right, but the B
  tensors are arbitrary on those states, so the transfer matrix, MPO energies, string expectations, U-based momentum
  polarization and TeNPy's `canonical_form` are wrong on it (toric code: loops -0.992 for -1, MPO energy off by
  2e-3). The library drops them at the end of every iDMRG run (`infinite.drop_null_schmidt`; how many in
  `gs.extra["null_schmidt"]`). With raw TeNPy, compare `min(psi.get_SL(i))` with your `svd_min` before measuring.
- Momentum polarization: compute it from TeNPy's `compute_K` W = s^2 e^{ik}, not from U = s^-1 (s U s) s^-1. U
  divides by the Schmidt values, so a state of near-zero weight (previous item) ruins it, and U^Ly spreads that over
  the whole matrix (the fermion's h = 1/2 of a toric-code state read as 0, while the W-based value was exact). On a
  clean state the two agree to 1e-14. Truncating through a degenerate Schmidt multiplet breaks translation around the
  cylinder; give chi room or set `degeneracy_tol`.
- Transfer-matrix modes live also on Schmidt states of tiny weight, which DMRG does not converge and on which a
  symmetry of the state is not exact; momentum labels are therefore judged in the Schmidt-weighted metric. Labels need
  a state invariant under the symmetry to 1e-4 per cell (`tol`); truncated cylinder states are not, by an amount that
  shrinks with chi (the labels are then refused and every mode keeps its kx candidates).
- TeNPy's `UniformMPS.from_MPS` builds left-canonical tensors as S B S^-1; on a state whose B and S come from
  different decompositions it is wrong where S is tiny (2e-3 from canonical, excitation energies off by up to 1e-2).
  `excitations.uniform_from_right` fixes the gauge by polar decompositions instead. TeNPy 1.1.1's
  `MomentumMPS.get_X` fails (it reads an attribute the class never sets).
- iDMRG can leave the flux sector it started in, even where H conserves the loops: the toric code at odd Ly in a
  one-column cell (a 2-column cell keeps it), a large mixer, a start from a product state in loop-conserving fields,
  or a state released from its pin at too small a chi. `anyons.solve` measures the loops at every chi stage, and the
  fit refuses a state, or a stage it uses, whose loops do not match the label. A toric-code start state with <W> = 0
  for a loop family gives iDMRG a superposition of sectors (a non-injective iMPS); `toric_code_cylinder` writes the
  horizontal edges in the rotated basis so that a product state fixes every loop.
- Momentum polarization of a fixed-point state can have |Tr rho U| = 0 (no phase to read: the toric code without
  fields, fermion sector); `anyons.spins` refuses it by its error estimate of h (`anyons.mp_error`). Add a small
  field. A small |Tr rho U| alone is no reason to refuse: it falls like e^{-alpha Ly}.
- A Krylov eigensolver finds every level but not every copy of a degenerate one, so a list of the k lowest levels can
  miss copies (SciPy's `eigsh` on a complex matrix runs the Arnoldi solver, whose eigenvectors inside a degenerate
  level are not even orthogonal). `ed.ground_state(k > 1)` above 2000 states returns such a list. For multiplicities,
  deflate what was found and solve again until nothing new appears below the cut.

## BLAS and OpenMP

block2 runs its own OpenMP threads and calls BLAS inside them, and it turns nested OpenMP on (max-active-levels 2)
for the whole process. Two setups go wrong:

- **FlexiBLAS with a multithreaded BLIS-family backend** (AOCL-BLAS or BLIS behind FlexiBLAS, common on AMD
  clusters where numpy, scipy and block2 are built against FlexiBLAS): each block2 thread opens its own BLAS team and
  the run stalls (a 24-site cylinder that takes 1.3 s on one thread did not finish in 45 s on eight). Holding
  FlexiBLAS at one thread is not enough once numpy has made a BLAS call in the process. The library switches
  FlexiBLAS to a backend that runs serially inside a caller's threads (OpenBLAS, or MKL) at one thread while block2
  runs, and restores the backend and thread count afterwards.
- **After any block2 run**, nested OpenMP stays on; a BLIS-family LAPACK then opens a team inside each of its own
  threads in numpy's eigh or SVD (a 924 x 924 eigh: 22 s instead of 0.07 s). The library restores every OpenMP
  runtime's max-active-levels, thread count and dynamic flag after each block2 run.

Both guards do nothing where they do not apply (for example with PyPI's block2 wheel, which bundles MKL and its own
OpenMP runtime). If you drive block2 directly on such a system: set `FLEXIBLAS=OPENBLAS` for the process, and do
no numpy LAPACK work after block2 in the same process (or reset `omp_set_max_active_levels(1)` through ctypes).
