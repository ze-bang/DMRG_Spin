"""A 16-site cylinder against exact diagonalization, on every installed backend.

Triangular-lattice J1-J2 Heisenberg model, H = sum_<ij> S_i . S_j + J2 sum_<<ij>> S_i . S_j with J2 = 0.125, on the
YC4 cylinder of 4 x 4 sites (periodic around the 4-site circumference, open along the length). The exact ground
energy, -8.329757951490729, comes from the built-in exact diagonalization (recomputed here). The spec gate runs every
installed backend in every symmetry mode it offers (TeNPy: U(1), none; block2: U(1), SU(2)) and requires each to
match ED to 1e-9.

    python examples/04_cylinder_vs_ed.py
"""
from _check import parse, report
from dmrg_suite import ed, lattice, model, run

a = parse(__doc__)
spec = model.j_xxz(lattice.triangular(4, 4, "cylinder", nshells=2), J=(1.0, 0.125), Delta=1.0)
E_ed = float(ed.ground_state(spec)[0])
assert abs(E_ed - (-8.329757951490729)) < 1e-10
rows = run.spec_gate(spec, tol=1e-9, chi=256)
report("Triangular J1-J2 (J2 = 0.125), 16-site YC4 cylinder, chi 256, against exact diagonalization",
       [(f"E0 {r['backend']} {r['symmetry']}", r["E"], E_ed, 1e-9) for r in rows], a.t0)
