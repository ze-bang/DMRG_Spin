"""Spin-1 AKLT chain: exact energy and string order.

H = sum_i [S_i . S_{i+1} + (1/3) (S_i . S_{i+1})^2] on an open chain of L = 20 spins 1. The ground state is the
valence-bond solid of Affleck, Kennedy, Lieb and Tasaki (Phys. Rev. Lett. 59, 799 (1987)): every bond term equals
-2/3, so E0 = -2/3 (L - 1), and the string order <S^z_i exp(i pi sum_{i<k<j} S^z_k) S^z_j> is -4/9 for |i - j| >= 2
(M. den Nijs and K. Rommelse, Phys. Rev. B 40, 4709 (1989)). Spin 1 runs on TeNPy.

    python examples/02_aklt_chain.py
"""
from _check import parse, report
from dmrg_suite import model, run

a = parse(__doc__, prefer=("tenpy",))
L = 20
gs, obs, _ = run.ground_state(model.aklt_chain(L), "tenpy", run.chi_ramp(32, chi0=4, final_sweeps=4),
                              measure=["string"])
report(f"AKLT chain, L = {L} (tenpy, U1:Sz, chi 32)",
       [("E0", gs.energy, -2 / 3 * (L - 1), 1e-10),
        ("string order, sites 5 and 14", obs["string"][5, 14], -4 / 9, 1e-6)], a.t0)
