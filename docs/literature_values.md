# Published DMRG values (tier 3 references)

Reference energies from the DMRG literature, for checks on systems beyond exact diagonalization (validation tier 3).
Each value is quoted verbatim from the arXiv full text of the paper (`https://arxiv.org/html/<id>`); the quotes have
not yet been checked against the journal versions. Where a journal reference is marked "not retrieved", take it from
the arXiv abstract page before citing it. These rows are not yet run by the test suite.

| # | Paper | arXiv | Journal / DOI |
|---|---|---|---|
| 1 | S. Yan, D. A. Huse, S. R. White, "Spin Liquid Ground State of the S=1/2 Kagome Heisenberg Model" | 1011.6114v1 | Science (2011); not retrieved |
| 2 | S. Depenbrock, I. P. McCulloch, U. Schollwöck, "Nature of the Spin Liquid Ground State of the S=1/2 Heisenberg Model on the Kagome Lattice" | 1205.4858v2 | PRL (2012); not retrieved |
| 3 | Z. Zhu, S. R. White, "Spin liquid phase of the S=1/2 J1-J2 Heisenberg model on the triangular lattice" | 1502.04831v2 | Phys. Rev. B 92, 041105(R) (2015); doi:10.1103/PhysRevB.92.041105 |
| 4 | W.-J. Hu, S.-S. Gong, W. Zhu, D. N. Sheng, "Competing spin-liquid states in the spin-1/2 Heisenberg model on the triangular lattice" | not verified (paper 3 cites it as arXiv:1504.00654) | not retrieved |
| 5 | E. M. Stoudenmire, S. R. White, "Studying Two Dimensional Systems With the Density Matrix Renormalization Group" | 1105.1374v2 | Annu. Rev. Condens. Matter Phys. (2012); not retrieved |

## Values (verbatim quotes)

Kagome Heisenberg, energy per site (units of J):
- Paper 1, Table I (Sec. IV), YC8 row: "16 | YC8 | yes | −0.43836(2) | 0.0497(6) | 0.156(2)"
  (columns (c/2)^2, cylinder, DF, E/N, singlet gap, triplet gap).
- Paper 1, Sec. IV, 2D estimate: "E0(2D)=−0.4379(3)." and the bound "E0(2D)<−0.4332".
- Paper 2, Table 1, YC8 row: "YC8 | 88 | −0.43838(5) | 0.135(3) | −0.43836(2) | 0.156(2)"
  (columns c, E/N, gap, E_earlier, gap_earlier; E_earlier is paper 1's value).
- Paper 2, abstract: "an estimated per site energy of −0.4386(5)".

Triangular J1-J2 Heisenberg:
- Paper 3, abstract: spin liquid at "0.06 ≲ J2/J1 ≲ 0.17". Summary: "J2<0.05∼0.07" (120-degree side), "J2≳0.17"
  (collinear side).
- Paper 3, YC6 energies per site (text after Fig. 2): odd sector "E0=−0.52096(1)", even sector "E1=−0.5152(2)",
  "higher than the odd sector by about 0.0058(2) per site". The J2/J1 at which these were computed is not in the
  quote; read it from the paper before using them as a bar.
- Paper 4: no values yet (the paper was not fetched).

Square-lattice Heisenberg:
- Paper 5, Sec. III.2 / Fig. 6 caption: "giving an energy estimate ϵ0=−0.6694(3) for the 2D system", "consistent with
  the best published Monte Carlo result ϵ0=−0.669437(5)." Fig. 5: "ϵ0=−0.67172(7)" for an infinite cylinder of
  width Ly=6.

Missing DOIs and paper 4 are still to be filled in.

## Parameters of the rows the tier-3 checks use (read 2026-12-01 from the arXiv HTML full texts, `https://arxiv.org/html/<id>`)

- Paper 1, Table I caption: "Ground state energies and gaps for infinitely long cylinders of various
  circumferences, c. The third column indicates whether the diamond pattern fits perfectly on the cylinder."
  Notation (Sec. II): "YC8 indicates a cylinder (C) in which one of the three bond orientations is along the y-axis
  (Y), and the circumference is 8 lattice spacings" (8 nearest-neighbour bond lengths = 4 unit cells of the kagome
  lattice, 12 sites per column). Method (Sec. IV): "we can obtain an estimate of the energy per site for the
  infinitely long cylinder by subtracting energies of cylinders of different length to eliminate end effects. The
  best results are obtained by doing a sequence of m values for each cluster and extrapolating in the truncation
  error." Other rows of Table I: YC4 -0.4467, YC6 -0.43914, XC8 -0.43824(2).
- Paper 2, Table 1 caption: "Ground state energy per site (E/N) and gaps for L = infinity cylinders (circumference
  c). Errors are from extrapolation". Its second column is the circumference c (8 for YC8). Method (text before
  Table 1): "Energies for cylinders of fixed c and L are extrapolated in the truncation error of single-site DMRG;
  bulk energies per site are extracted by a subtraction technique and extrapolated to L -> infinity." SU(2) DMRG,
  "up to 16 000 states" (U(1)-equivalent). Other rows: YC6 -0.43915(5), XC8 -0.43826(4).
- Paper 3: the YC6 energies are at J2 = 0.1 (J1 = 1): "We now focus on J2 = 0.1"; Fig. 2 caption: "(a) The
  higher-energy even and (b) the lower-energy odd sector ground states for a YC6 cylinder with J2 = 0.1 ... The odd
  and even sector systems differ primarily by the removal of a single site at each edge". "Here, for YC6,
  extrapolating in the truncation error and in the cylinder length, we find an energy per site for the lower-energy
  odd sector of E0 = -0.52096(1)." Finite open cylinders, up to M = 6400 states. Journal: Phys. Rev. B 92,
  041105(R) (2015), doi:10.1103/PhysRevB.92.041105 (arXiv abstract page).
- The suite's tier 3 (`dmrg_suite/tier3.py`) follows these methods: block2 SU(2) on two lengths, each extrapolated
  in the discarded weight, the bulk energy per site from the difference; the odd sector of the triangular YC6
  cylinder by taking one site off each end.
