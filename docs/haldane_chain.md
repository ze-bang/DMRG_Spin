# Spin-1 Heisenberg (Haldane) chain: ground-state energy per site

Used by the tier-1 test `test_haldane_chain_energy_by_idmrg` (tests/test_sg.py).

- Model: H = J sum_i S_i . S_{i+1}, spin operators of spin 1, J = 1, infinite chain.
- Value: e_0 = -1.401484038971(4) per site (J = 1). The digit in parentheses is the uncertainty in the last digit.
- Same paper: Haldane gap Delta = 0.41050(2) (not used by the tests).
- Source: S. R. White and D. A. Huse, "Numerical renormalization-group study of low-lying eigenstates of the
  antiferromagnetic S = 1 Heisenberg chain", Phys. Rev. B 48, 3844-3852 (1993), DOI 10.1103/PhysRevB.48.3844.
- How the value was obtained: copied 2026-12-03 from the paper's abstract on its Princeton University record:
  https://collaborate.princeton.edu/en/publications/numerical-renormalization-group-study-of-low-lying-eigenstates-of/
  That page's text rendering dropped the minus sign and the subscript of "e0"; the digits matched the page's own
  citation block. The energy is negative (an antiferromagnet), as the 1993 abstract states.
