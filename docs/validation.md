# Validation

The library is checked in tiers, from fast unit tests to comparisons with large exact calculations. Every number in
the README's capability table comes from one of them.

| Tier | What it checks | Where | Time |
|---|---|---|---|
| 0 | Lattice counts (coordination per shell, plaquettes, translations), the alias check, ModelSpec round trip and hash, U(1) and SU(2) symmetry checks (symbolic and [H, S^2] = 0 numerically); every installed backend and symmetry mode against exact diagonalization (ED) to 1e-9 on J1-J2 chains (8-14 sites), the S^z = 1 and S = 1 sectors and a 16-site triangular cylinder; the engine-convention regressions (block2 symmetry mode, SU(2) coefficients, cutoff, TeNPy start states and mixer); BLAS/OpenMP thread guards; schedules, provenance, result files, the command line, missing-backend errors; infinite specs (cell cut, tiling), kagome bow-ties and winding cuts, the toric code's loops; truncation analysis on recorded ramps, excited states, warm starts and scans against ED; fluxes and their gauge form, sector purity, exact momenta of AKLT transfer-matrix modes; TEBD (orders 1, 2, 4, with swap gates), TDVP and imaginary time against ED evolution, checkpoints and partner runs, the doubled chain and purification against ED thermodynamics, real-time correlators against free fermions, Fourier transform, sum rule, detailed balance and the QFI, the correction-vector adapter against ED; finite-cylinder entropies and Schmidt spectra against ED, kagome sector starts and loops | `-m tier0` over `tests/` (rows marked `slow` add a 24-site cross-backend check) | minutes |
| 1 | Exact results: open Heisenberg chains of 16 and 20 sites against ED to 1e-10 on every backend and symmetry mode; the spin-1 AKLT chain (E0 = -2/3 (L-1) to 1e-10, string order -4/9 to 1e-6); the Majumdar-Ghosh chain (E0 = -3/8 (L-2) to 1e-10); iDMRG: the Bethe-ansatz energy (to 5e-7 at chi 256), the AKLT transfer spectrum, c = 1 from entanglement scaling, momentum polarization of the toric code in all four flux sectors; the toric code's TEE gamma = ln 2, T and S; the Haldane gap and the transverse-field Ising dispersion by the excitation ansatz; XX and transverse-field Ising chains of 32 sites, <S^z_i(t) S^z_j> to t = 10 by TEBD and TDVP, thermodynamics and S^zz(k, omega) against free fermions; the finite kagome toric code's sectors, loops and T matrix, and the sector pin | `-m tier1` over `tests/` | tiers 0 and 1 together, without the eight toric-code momentum-polarization rows and the two longest TEE rows: about an hour on 4 threads |
| 2 | Against a larger ED (QED_Spin): the triangular J1-J2 XXZ model (J2 = 0.125) on the 24-site YC4 cylinder at Delta = 0.5 and 1, and the open Heisenberg chain of 24 sites: E0 in S^z = 0 and 1 to 1e-9, the gap to 1e-9, all <S^z_i S^z_j> to 1e-6; excited levels, S^zz(q) and truncation bars on the same cylinder and on BFG kagome cylinders of 18 and 24 sites; thermodynamics by purification (14-site J1-J2 chain, 12-site triangular cylinder) against exact and FTLM values, spectra at T = 0 (correction vector, 14-site chain) and T > 0 (12-site Heisenberg chain at beta = 2, against dense ED) | `python -m dmrg_suite.tier2`, `tier2_s3`, `tier2_s4` (ITensors), `tier2_s5` (finite temperature and spectra) | tens of minutes to hours on 8-16 threads, plus the ED |
| 3 | Published DMRG energies: kagome Heisenberg YC8 (-0.43836(2) and -0.43838(5)) and the triangular J1-J2 YC6 at J2 = 0.1 (-0.52096(1)), reproduced the way the papers made them | `python -m dmrg_suite.tier3`; values in [literature_values.md](literature_values.md) | hours on 16 threads per case |

The ITensors backend's tests (`tests/test_s4.py`, and the ITensors rows of `tests/test_s5.py` and
`tests/test_finite_cyl.py`) need Julia (and a GPU for the GPU rows); the model-file tests (`tests/test_sg.py`) need
the `spin_model` package (`pip install ".[models]"`); the correction-vector rows of `tests/test_s5.py` need the
vendored engine (`pip install ./vendor/ddmrg_ft`). Each is skipped otherwise.

Examples ([../examples](../examples)) add the Heisenberg ring against the Bethe ansatz and repeat the exact checks
as one-minute runs.

## Re-running the checks

From a source checkout with both engines and the optional packages installed
(`pip install -e ".[tenpy,block2,models,test]"` and `pip install ./vendor/ddmrg_ft`):

```bash
python -m pytest -m "tier0 and not slow" tests     # what CI runs
python -m pytest tests                             # tiers 0 (with the slow rows) and 1
python examples/run_all.py                         # every example, one thread each
```

or `dmrg validate tier0|tier1|all`. With one engine installed, the rows that need the other are skipped.

Tier 2 needs QED_Spin (https://github.com/ze-bang/QED_Spin) for the ED side:

```bash
python -m dmrg_suite.tier2 dmrg --out t2/dmrg --threads 8          # this package's environment
PYTHONPATH=$PWD python -m dmrg_suite.tier2 ed --out t2/ed           # an environment with QED_Spin
python -m dmrg_suite.tier2 compare --dmrg t2/dmrg --ed t2/ed --out t2/compare.json
```

`compare` prints `{"pass": true}` when every row is within its bar; the per-row errors are in the output file.

## Last full run

Version 1.2.1, a fresh install on PyPI wheels with Python 3.12, both engines, the `models` extra (spin_model 1.1.0)
and the vendored correction-vector engine: the CI's tier-0 command passes (294 passed, 30 skipped), every test of
tiers 0 and 1 passes (338 passed; the 66 skipped need Julia or a GPU; the long rows named above were left out), every
example passes, and so do the vendored engine's own tests. The regression test of the 1.2.1 fix
(`test_tenpy_finite_run_truncated_above_1e4_returns`) and the three tests of the progress lines pass on 1.2.1; run
against a fresh install of 1.2.0, the regression test fails with TeNPy's `TenpyInconsistencyError` at the end of the
run, the error 1.2.1 removes. 1.2.1 changes no number of a run that completes, so the other installs below were not
repeated.

Version 1.2.0, fresh installs: with both engines, the `models` extra (spin_model 1.1.0 from its GitHub archive) and
the vendored correction-vector engine, every test of tiers 0 and 1 passes on PyPI wheels with Python 3.12 (334
passed; the 66 skipped need Julia or a GPU; the long rows named above were left out), every example passes, and so do
the vendored engine's own tests. On Python 3.14 the same holds, except that one timing guard
(`test_block2_threads_do_not_stall`: block2 on eight threads must take less than 3 x one thread + 5 s) missed its bar
once, 33 s against 3.3 s, after passing in the same install's tier-0 run; run alone four more times, eight threads took
about 1.0 s against 2.4-3.8 s on one. With one engine (TeNPy on Python 3.11, block2 on 3.12) the rows that need the
other engine or an optional package skip and the rest pass (153 and 104 passed), and asking for the missing engine
names the install command. Spin_Suite 1.0's tier-0 cases for this library, run on a fresh install with the `models`
extra: every case run that has an exact reference agrees with it (81 cases; none disagree or fail).

The ITensors backend's tests need Julia and were not rerun for 1.2.0 or 1.2.1, whose only changes there are refusals
made before Julia starts (1.2.0: one-site models, excited states). At 1.1.0, with Julia on the CPU and on an NVIDIA
GPU, they and the finite-cylinder tests passed, none skipped (59 rows), and the time-evolution, finite-temperature and
dynamics tests without their slow rows passed with Julia on the CPU (61 passed, the 2 GPU rows skipped there).

Tier 2 was not rerun for 1.1.0, 1.2.0 or 1.2.1, which change no ground-state numerics beyond block2's fixed default
seed (1.1.0). At its last full run, on the development code that 1.1.0 merges, all 24 rows passed, with largest errors
5.4e-12 in energy, 5.5e-12 in the gap and 3.4e-10 in <S^z_i S^z_j> (bars 1e-9, 2e-9, 1e-6).
