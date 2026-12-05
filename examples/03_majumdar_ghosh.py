"""Majumdar-Ghosh chain: exact dimer ground state.

H = sum_t (1/2) (S_t . S_{t+1} + S_{t+1} . S_{t+2} + S_t . S_{t+2}), a sum of L - 2 triangle terms on an open chain
of L = 24 spins 1/2 (so J2 = J1 / 2 in the bulk; C. K. Majumdar and D. K. Ghosh, J. Math. Phys. 10, 1388 (1969)).
Each triangle term is at least -3/8 and nearest-neighbour singlet coverings reach that bound on every triangle,
so E0 = -3/8 (L - 2) exactly.

    python examples/03_majumdar_ghosh.py [--backend tenpy|block2]
"""
from _check import parse, report
from dmrg_suite import model, run

a = parse(__doc__)
L = 24
sym = "SU2" if a.backend == "block2" else "U1:Sz"
gs, _, _ = run.ground_state(model.majumdar_ghosh_chain(L), a.backend,
                            run.chi_ramp(64, chi0=8, final_sweeps=4, solver_tol=1e-13), symmetry=sym)
report(f"Majumdar-Ghosh chain, L = {L} ({a.backend}, {sym}, chi 64)",
       [("E0", gs.energy, -3 / 8 * (L - 2), 1e-10)], a.t0)
