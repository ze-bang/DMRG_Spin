"""Heisenberg ring against the Bethe ansatz.

H = sum_i S_i . S_{i+1} on a ring of L = 16 spins 1/2. The ground-state energy follows from the Bethe equations
(H. Bethe, Z. Phys. 71, 205 (1931)) for M = L/2 real rapidities l_j:

    L * 2 arctan(2 l_j) = 2 pi I_j + sum_k 2 arctan(l_j - l_k),   I_j = -(M-1)/2, ..., (M-1)/2,
    E0 = L/4 - sum_j 2 / (1 + 4 l_j^2).

At chi = 256 = 2^(L/2) the MPS can represent any state of 16 spins, so DMRG must reach the Bethe energy to the
solver tolerance.

    python examples/01_heisenberg_ring_bethe.py [--backend tenpy|block2]
"""
import numpy as np
from scipy.optimize import fsolve

from _check import parse, report
from dmrg_suite import lattice, model, run


def bethe_energy(L):
    M = L // 2
    I = np.arange(M) - (M - 1) / 2

    def residual(lam):
        return 2 * L * np.arctan(2 * lam) - 2 * np.pi * I - 2 * np.arctan(lam[:, None] - lam[None, :]).sum(axis=1)

    lam = fsolve(residual, 0.5 * np.tan(np.pi * I / L), xtol=1e-14)
    assert np.max(np.abs(residual(lam))) < 1e-10
    return L / 4 - np.sum(2 / (1 + 4 * lam ** 2))


a = parse(__doc__)
L = 16
spec = model.j_xxz(lattice.chain(L, "ring", nshells=1), J=(1.0,), Delta=1.0)
sym = "SU2" if a.backend == "block2" else "U1:Sz"
gs, _, _ = run.ground_state(spec, a.backend, run.chi_ramp(256, chi0=32, final_sweeps=4, solver_tol=1e-12),
                            symmetry=sym)
report(f"Heisenberg ring, L = {L} ({a.backend}, {sym}, chi 256)",
       [("E0", gs.energy, bethe_energy(L), 1e-8)], a.t0)
