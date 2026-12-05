"""Singlet-triplet gap of the open Heisenberg chain from two symmetry sectors.

H = sum_i S_i . S_{i+1} on an open chain of L = 24 spins 1/2. The gap is E0(S = 1) - E0(S = 0). With block2 each
energy is the lowest state of an SU(2) sector (2S = 0 and 2S = 2); with TeNPy of a U(1) sector (2 S^z = 0 and 2),
whose lowest states are the singlet and the triplet. Exact values from exact diagonalization with QED_Spin
(https://github.com/ze-bang/QED_Spin): E0(S=0) = -10.453785760409497, E0(S=1) = -10.300834057615964.

    python examples/06_su2_gap.py [--backend block2|tenpy]
"""
from _check import parse, report
from dmrg_suite import lattice, model, run

E_S0, E_S1 = -10.453785760409497, -10.300834057615964
a = parse(__doc__, prefer=("block2", "tenpy"))
L = 24
spec = model.j_xxz(lattice.chain(L), J=(1.0,), Delta=1.0)
sym = "SU2" if a.backend == "block2" else "U1:Sz"
sch = run.chi_ramp(256, chi0=32, final_sweeps=4, solver_tol=1e-12)
E = {s: run.ground_state(spec, a.backend, sch, symmetry=sym, sector=s)[0].energy for s in (0, 2)}
report(f"Open Heisenberg chain, L = {L} ({a.backend}, {sym} sectors 0 and 2, chi 256)",
       [("E0, S = 0", E[0], E_S0, 1e-9), ("E0, S = 1", E[2], E_S1, 1e-9),
        ("gap", E[2] - E[0], E_S1 - E_S0, 2e-9)], a.t0)
