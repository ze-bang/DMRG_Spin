"""Triangular J1-J2 Heisenberg model on the 24-site YC4 cylinder.

H = sum_<ij> S_i . S_j + J2 sum_<<ij>> S_i . S_j, J2 = 0.125, on 6 x 4 sites (periodic around the 4-site
circumference). The exact ground energy, E0 = -12.557868278150764, is from exact diagonalization with QED_Spin
(https://github.com/ze-bang/QED_Spin); the S^z = 0 sector has dimension 2.7 million, beyond the built-in ED. With
block2 the run uses SU(2) symmetry (512 multiplets reach 1e-12); TeNPy uses U(1) at chi 512, which is limited to
about 1e-7 here (chi 2048 is needed for 1e-10).

    python examples/05_triangular_yc4.py [--backend block2|tenpy]
"""
from _check import parse, report
from dmrg_suite import lattice, model, run

E_ED = -12.557868278150764
a = parse(__doc__, prefer=("block2", "tenpy"))
spec = model.j_xxz(lattice.triangular(6, 4, "cylinder", nshells=2), J=(1.0, 0.125), Delta=1.0)
if a.backend == "block2":
    sym, chi, bar = "SU2", 512, 1e-8
else:
    sym, chi, bar = "U1:Sz", 512, 1e-6
gs, _, _ = run.ground_state(spec, a.backend, run.chi_ramp(chi, chi0=64, final_sweeps=4, solver_tol=1e-12),
                            symmetry=sym)
report(f"Triangular J1-J2 (J2 = 0.125), 24-site YC4 cylinder ({a.backend}, {sym}, chi {chi})",
       [("E0", gs.energy, E_ED, bar)], a.t0)
