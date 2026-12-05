# Examples

Each example is a small run (under a minute on one core) that prints its result next to an exact value and exits
non-zero if they disagree beyond the stated bar. Run one with `python examples/<name>.py [--backend tenpy|block2]`,
or all of them with `python examples/run_all.py` (one thread each). An example whose backend is not installed is
skipped.

| Example | System | Exact value |
|---|---|---|
| `01_heisenberg_ring_bethe.py` | Heisenberg ring, 16 spins 1/2 | Bethe ansatz (solved in the script) |
| `02_aklt_chain.py` | spin-1 AKLT chain, 20 sites (TeNPy) | E0 = -2/3 (L - 1); string order -4/9 |
| `03_majumdar_ghosh.py` | Majumdar-Ghosh chain, 24 sites | E0 = -3/8 (L - 2) |
| `04_cylinder_vs_ed.py` | triangular J1-J2 (J2 = 0.125), 16-site YC4 cylinder, every backend and symmetry mode | built-in exact diagonalization |
| `05_triangular_yc4.py` | triangular J1-J2 (J2 = 0.125), 24-site YC4 cylinder | exact diagonalization (QED_Spin) |
| `06_su2_gap.py` | singlet-triplet gap of the open Heisenberg chain, 24 sites, from two symmetry sectors | exact diagonalization (QED_Spin) |
