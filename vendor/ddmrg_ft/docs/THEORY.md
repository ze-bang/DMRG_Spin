# Theory: purification + DDMRG for finite-temperature spectral functions

This note derives everything the package implements, fixes the conventions used
in the code, and points at the literature each piece comes from.

---

## 1. What we want

The finite-temperature spectral function of a probe operator $A$ is the Lehmann sum

$$
I_A(\omega) \;=\; \frac1Z \sum_{m,n} e^{-\beta E_n}\,
\big|\langle m|A|n\rangle\big|^2\, \delta\!\big(\omega-(E_m-E_n)\big),
\qquad Z=\sum_n e^{-\beta E_n}.
$$

For a momentum-resolved spin probe $A = S^\alpha_k$ this is the dynamical spin
structure factor $S^{\alpha\alpha}(k,\omega,T)$ measured by inelastic neutron
scattering and ESR.

Two exact properties are used throughout as consistency checks:

* **Sum rules.** $\int I_A\,d\omega = \langle A^\dagger A\rangle_T$ and
  $\int \omega\,I_A\,d\omega = \langle A^\dagger[H,A]\rangle_T$.
* **Detailed balance.** $I_A(-\omega) = e^{-\beta\omega} I_A(\omega)$ — exact for
  the *unbroadened* spectrum; a finite broadening $\eta$ violates it at
  $O(\eta)$, so the package reports it as a diagnostic rather than exploiting it
  to halve the frequency grid.

---

## 2. Purification and the Liouvillian

### 2.1 The thermal state as a pure state

Double the Hilbert space, $\mathcal H_P\otimes\mathcal H_Q$, with the ancilla
$\mathcal H_Q$ isomorphic to the physical space. Start from the maximally
entangled state and cool it with the *physical* Hamiltonian only:

$$
|\Psi_\infty\rangle=\bigotimes_i \frac1{\sqrt d}\sum_{s}|s\rangle_i|\bar s\rangle_i,
\qquad
|\Psi_T\rangle = e^{-\beta H_P/2}\,|\Psi_\infty\rangle ,
$$

so that $\mathrm{Tr}_Q\,|\Psi_T\rangle\langle\Psi_T| = e^{-\beta H}$ and
$\langle\Psi_T|\Psi_T\rangle = Z/d^L$ — which is how the code reconstructs
$\log Z$ from the accumulated imaginary-time norm
(`ThermalState.logZ = 2*log_norm + L*log(d)`).

Equivalently, in Liouville (operator) space, $|\Psi_T\rangle$ *is* the
vectorisation of $\rho^{1/2}=e^{-\beta H/2}/\sqrt Z$, with the inner product
$\langle\!\langle X|Y\rangle\!\rangle = \mathrm{Tr}(X^\dagger Y)$.

### 2.2 The transpose identity

With $|\Psi_\infty\rangle=\sum_s|s\rangle|\bar s\rangle$,

$$
(X_P\otimes I)\,|\Psi_\infty\rangle \;=\; (I\otimes X^T_Q)\,|\Psi_\infty\rangle .
$$

This single identity fixes the auxiliary Hamiltonian: `PurificationSite.op_Q`
returns the **transposed** local operator, so $H_Q$ is built from the same term
list with every local operator transposed. Implemented and tested in
`tests/test_purification.py::test_transpose_identity`.

### 2.3 The Liouvillian

Vectorising $\dot\rho = -i[H,\rho]$ gives

$$
\boxed{\;\mathcal L \;=\; H_P\otimes I_Q \;-\; I_P\otimes H_Q^{T}\;}
$$

whose eigenvalues are the **energy differences** $E_m-E_n$. Two immediate
consequences the code checks:

* $\mathcal L|\Psi_\infty\rangle = 0$, because $|\Psi_\infty\rangle$ is the
  identity operator in Liouville space and $[H,\mathbb 1]=0$.
* $\mathcal L$ has spectral width $2W$ where $W$ is the many-body bandwidth of
  $H$. This is why Chebyshev expansions need twice the order at $T>0$ than at
  $T=0$ — and why a *frequency-targeted* method like DDMRG does not care.

### 2.4 The spectral function as a resolvent

With $A = A_P\otimes I_Q$,

$$
\boxed{\;
I_A(\omega) = -\frac1\pi\,\mathrm{Im}\,
\Big\langle \Psi_T\Big| A^\dagger \frac{1}{\omega+i\eta-\mathcal L} A \Big|\Psi_T\Big\rangle \;}
$$

**Proof.** $A|\Psi_T\rangle = |A\rho^{1/2}\rangle\!\rangle$ has matrix elements
$A_{mn}e^{-\beta E_n/2}/\sqrt Z$, and $\mathcal L$ acts on $|m\rangle\langle n|$
as $E_m-E_n$. Therefore the expectation equals
$\sum_{mn}|A_{mn}|^2 e^{-\beta E_n}Z^{-1}\,(\omega+i\eta-(E_m-E_n))^{-1}$, whose
imaginary part times $-1/\pi$ is the Lorentzian-broadened Lehmann sum. $\square$

The derivation nowhere assumes $A$ Hermitian, so $S^+_k$ works too (it simply
lands in a shifted charge sector). Validated against dense ED to $2\times
10^{-16}$ in `tests/test_purification.py`.

> This Liouville-space formulation of $T>0$ frequency-domain dynamics is due to
> **Tiegel, Manmana, Pruschke & Honecker**, *Phys. Rev. B* **90**, 060406(R)
> (2014) [arXiv:1312.6044], who used it with a Chebyshev (KPM) and a continued-fraction
> expansion, and explicitly left correction-vector / DDMRG in this framework as
> future work. **Jiang, Li, Ren & Shuai**, *J. Phys. Chem. Lett.* **11**, 3761
> (2020) subsequently cast finite-temperature DDMRG in MPS form for vibronic
> spectra. This package implements the correction-vector route.

---

## 3. The correction vector and Jeckelmann's functional

Define the correction vector and split it into real and imaginary parts:

$$
|c\rangle = \frac{1}{\omega+i\eta-\mathcal L}\,|A\rangle = |X\rangle + i|Y\rangle,
\qquad |A\rangle \equiv A|\Psi_T\rangle .
$$

Separating the real equations,

$$
\big[(\omega-\mathcal L)^2+\eta^2\big]\,|Y\rangle = -\eta\,|A\rangle,
\qquad
|X\rangle = -\frac{\omega-\mathcal L}{\eta}\,|Y\rangle ,
$$

and the spectral function is $I_A = -\langle A|Y\rangle/\pi \ge 0$, while
$\mathrm{Re}\,G = \langle A|X\rangle$.

**Jeckelmann's variational principle** (*Phys. Rev. B* **66**, 045114 (2002)):
the functional

$$
W(\psi) = \big\langle\psi\big|(\omega-\mathcal L)^2+\eta^2\big|\psi\big\rangle
        + 2\eta\,\mathrm{Re}\,\langle A|\psi\rangle
$$

is minimised by $|\psi\rangle=|Y\rangle$, with

$$
\boxed{\;W_{\min} = -\pi\eta\,I_A(\omega+i\eta)\;}
$$

Because $W$ is *stationary* at the solution, an MPS with error $\varepsilon$
gives $I_A$ to $O(\varepsilon^2)$, whereas reading it off as
$-\langle A|Y\rangle/\pi$ is only $O(\varepsilon)$. The package returns **both**
(`SpectralResult.I` and `.I_direct`); their difference is a free, per-frequency
error bar (`SpectralResult.error_estimate`).

Note that at $T>0$ **no ground state is needed** — the $T=0$ method requires
$E_0$ and $|\psi_0\rangle$ first, while here the reference is $|\Psi_T\rangle$
and the shift is exactly zero.

---

## 4. The local solver

Two-site DMRG reduces the problem to minimising $W$ over the current two-site
block, i.e. solving

$$
P M P\,y \;=\; -\eta\,P|A\rangle ,
\qquad M=(\omega-\mathcal L)^2+\eta^2 ,
$$

where $P$ projects onto the two-site variational space. The default solver
(`solver='ddmrg'`) runs conjugate gradient on exactly this operator, using the
$\mathcal L^2$ MPO to build the effective $PMP$. Two things keep it cheap:

* **Warm starts.** Each block starts from the current correction vector, and
  each frequency starts from its neighbour's solution (`continuation=True`).
* **A tolerance schedule.** The local solve only has to beat the current sweep
  error, so the CG tolerance starts loose ($10^{-4}$) and tightens as the
  sweeps settle. In practice this leaves about ten CG iterations per block,
  despite the $\kappa(M)=(W/\eta)^2$ condition number of the squared operator.

A tempting shortcut does **not** work and is worth recording. One would like to
run Lanczos on $\mathcal L$ rather than on $M$, since
$\mathcal L V_n = V_n T_n + \beta_n v_{n+1}e_n^T$ gives the exact projection
$V_n^\dagger\big[(\omega-\mathcal L)^2+\eta^2\big]V_n = (\omega-T_n)^2+\eta^2+\beta_n^2 e_ne_n^T$,
and the Krylov space $K_n(\mathcal L,b)$ admits all polynomials rather than only
even ones. But in DMRG the operator available locally is $P\mathcal LP$, and

$$
(P\mathcal L P)^2 \;\neq\; P\,\mathcal L^2\,P ,
$$

the difference being the leakage $P\mathcal L(1-P)\mathcal LP$, which is *not*
small for a two-site block. Minimising the resulting functional therefore
converges to a different fixed point — measurably wrong (we saw $I=0.032$
against an exact $0.0798$). The variational route genuinely needs $P\mathcal
L^2 P$.

The alternative that *is* legitimate is the **correction-vector** scheme of
Kühner–White and Nocera–Alvarez (`solver='krylov'`): solve
$P(\omega+i\eta-\mathcal L)P\,c = P|A\rangle$ in a Krylov space of $P\mathcal
LP$ (better conditioned, $W/\eta$, and no $\mathcal L^2$ needed) and keep the
**complex** $|c\rangle$ as the MPS. Keeping only $\mathrm{Im}\,c$ is *also* a
different fixed point, because

$$
\mathrm{Im}\big[(P(\omega+i\eta-\mathcal L)P)^{-1}Pb\big] \;\neq\;
P\,\mathrm{Im}\big[(\omega+i\eta-\mathcal L)^{-1}b\big] ,
$$

so the package carries the complex vector.

| `solver` | local problem | property | notes |
|---|---|---|---|
| `'ddmrg'` (default) | CG on $PMP$, minimising $W$ | rigorous **lower bound**, monotone in $\chi$ | needs the $\mathcal L^2$ MPO (compressed) |
| `'krylov'` | $P(\omega+i\eta-\mathcal L)P\,c=P|A\rangle$, complex MPS | not variational | cheaper matvec, no $\mathcal L^2$ |

### The variational estimate is a lower bound, not an error bar

Two things are easy to get wrong here, and both were measured rather than
assumed.

**(i) $I_{\rm var}$ and $I_{\rm direct}$ are the same number.** At *any*
stationary point of $W$ the scaling direction $\delta\psi\propto\psi$ gives
$\langle Y|M|Y\rangle=-\eta\langle A|Y\rangle$, hence
$W=\eta\langle A|Y\rangle$ and $-W/(\pi\eta)=-\langle A|Y\rangle/\pi$
*identically*. So their difference is a **sweep-convergence** diagnostic
(`SpectralResult.stationarity_residual`), never a truncation error bar.
Jeckelmann's $O(\varepsilon^2)$ statement is about the accuracy of the
*minimising* state, not about a computable gap. Truncation error must be
assessed by varying $\chi$ — `ThermalDDMRG.chi_convergence` does exactly that.

**(ii) Variational does not mean "closest at fixed $\chi$".** Because $W$ is
minimised over a restricted manifold, $W_\chi \ge W_\infty$ and therefore
$I_{\rm var} \le I_{\rm exact}$ always: the DDMRG value approaches the truth
*from below*. The correction-vector estimate carries no such constraint and, on
the chains benchmarked here, sits closer at small $\chi$:

| $L=8$ Heisenberg, $\beta=0.5$, $\eta=0.25$, $\omega=1$ | $\chi=60$ | $\chi=120$ | $\chi=256$ |
|---|---|---|---|
| `'ddmrg'` error vs ED | $4.1\times10^{-4}$ | $6.2\times10^{-5}$ | $2.7\times10^{-7}$ |
| `'krylov'` error vs ED | $7.4\times10^{-6}$ | $2.9\times10^{-6}$ | $5.8\times10^{-7}$ |

The DDMRG sweep is not merely getting stuck: warm-starting it from the
$\chi=256$ solution truncated to $\chi=60$ gives $W=-0.02257$, whereas the
sweep itself reaches $W=-0.02310$ — a *better* variational solution. The
$\chi=60$ value $0.02941$ really is the best lower bound available on that
manifold.

Practical consequence: use `'ddmrg'` when a certified bound and monotone
$\chi$-convergence matter, `'krylov'` when you want the best spectrum for a
given bond dimension, and run both when you want the answer bracketed.

Multi-target truncation (mixing $|A\rangle$ and $|X\rangle$ into the reduced
density matrix, Jeckelmann's prescription — `mixer_alpha`, `target_X`) is
implemented but **off by default**: on these chains two-site sweeps already
explore well enough that it moved the answer from $4.07\times10^{-4}$ to
$4.06\times10^{-4}$ while costing time. Enable it if a sweep looks stuck.

### A performance trap worth naming

Block-sparse tensor networks issue *many small* BLAS calls. On a 32-core
machine the default OpenBLAS thread pool made a $109\times109$
`np.linalg.solve` take **2.3 s** instead of **0.08 ms** — a factor of nearly
$3\times10^4$ — and that single effect dominated the whole runtime. The package
therefore pins BLAS to one thread on import (`ddmrg_ft.set_blas_threads`) and
takes its parallelism over frequencies instead.

---

## 5. Symmetries

Everything is built on block-sparse tensors for
$U(1)^n\times\prod_i\mathbb Z_{N_i}$. What that buys in *this* workflow:

### 5.1 The purification $U(1)$

The ancilla is given the **conjugate** charge $-q$, so each maximally entangled
pair carries zero charge and $|\Psi_\infty\rangle$ sits entirely in the
charge-zero sector. Since $H_P$ conserves $q_P$ and $H_Q$ conserves $q_Q$, the
difference $q_P-q_Q$ is conserved by imaginary-time evolution *and* by
$\mathcal L$. This is `mode='diff'` — the grand canonical ensemble, one $U(1)$,
and a bond-dimension-one initial state.

### 5.2 $U(1)\times U(1)$: the canonical ensemble

Keeping $q_P$ and $q_Q$ as *independent* charges doubles the block structure.
The price is that $|\Psi_\infty\rangle$ restricted to fixed magnetisation is no
longer a product state (bond dimension $\sim L/2$, built by
`MPS.from_charge_resolved_product_state`), and the ensemble becomes canonical at
fixed $M$. This is `mode='both'` with `sector=[2M, 2M]`.

### 5.3 Charge-carrying probes

$S^+_k$ shifts $q_P-q_Q$ by $+2$, so $|A\rangle$ and the whole correction vector
live in a *different* sector than $|\Psi_T\rangle$ — a genuine reduction, not
just bookkeeping. The MPO builder therefore supports a non-zero total charge
(`MPOGraph._set_total_charge`).

### 5.4 $\mathbb Z_2$ when $U(1)$ breaks

A staggered transverse field (the DM / alternating-$g$ term of Cu-PM and copper
benzoate) breaks $U(1)$ but preserves the spin-flip parity
$n_\uparrow\bmod 2$. `SpinHalfSite(conserve='parity')` keeps that $\mathbb Z_2$,
and $S^x,S^y$ become charge-1 operators.

### 5.5 Fermions

`FermionSite` carries $U(1)$ particle number (or $\mathbb Z_2$ parity) and an
on-site `JW` operator; `MPOGraph(..., jw_string='JW')` inserts the Jordan–Wigner
string between the operators of a term.

### 5.6 Symmetries that are *not* separate block structure

* **Real arithmetic.** For a real Hamiltonian and real probe everything stays
  real, which is a factor of two in both memory and time. The code only
  promotes to complex where it must (the `'krylov'` correction vector).
* **Detailed balance.** $I(-\omega)=e^{-\beta\omega}I(\omega)$ could halve the
  frequency grid but is only exact as $\eta\to0$; exposed as
  `SpectralResult.detailed_balance_residual()` for validation.
* **Tilde conjugation.** Swapping $P\leftrightarrow Q$ sends $\mathcal
  L\to-\mathcal L$ while leaving $|\Psi_T\rangle$ invariant; this is the
  microscopic origin of detailed balance and gives a second, independent route
  to the same spectrum via $A_Q|\Psi_T\rangle$.
* **Frequency parallelism.** Each $\omega$ is an *independent* variational
  problem. This is the largest practical speed-up available and is exposed as
  `n_jobs`. Because the block-sparse GEMMs are small, thread-level BLAS
  parallelism is usually counterproductive — prefer process parallelism over
  $\omega$ and set `OMP_NUM_THREADS=1`.

### 5.7 Not implemented

**Non-abelian $SU(2)$.** The purification is a global $SU(2)$ singlet (the
maximally entangled pair is the singlet when the ancilla carries the conjugate
representation, and $[\,\vec S_P+\vec S_Q, H_P\,]=0$), so a full non-abelian MPS
would give a further large reduction and certified total-spin labels. That needs
reduced tensors with fusion trees and 6j recoupling for the MPO contractions; it
is *not* in this package, and the code does not pretend otherwise.

---

## 6. Numerical stack

| layer | file | notes |
|---|---|---|
| charges, legs, fusion | `linalg/charges.py` | `LegPipe` fusion, memoised |
| block-sparse tensors | `linalg/symtensor.py` | contraction = one GEMM per charge sector; memoised index plans |
| MPS | `mps/mps.py` | mixed canonical form with an explicit centre |
| MPO | `mps/mpo.py` | finite-state-machine builder (optimal $D=5$ for NN XXZ), exact SVD compression |
| Krylov kernels | `algorithms/krylov.py` | ground state, $e^{-\tau H}$, correction vectors |
| imaginary time | `algorithms/tebd.py` | TEBD (2nd/4th order Trotter) and 2-site TDVP |
| DDMRG | `algorithms/ddmrg.py` | the correction-vector engine |
| driver | `algorithms/spectral.py` | thermalise → source → frequency sweep |
| ED reference | `benchmark/ed_reference.py` | exact Lehmann + a bridge to the `qed` package |

Two performance points worth knowing:

* **Fusion caching.** The charge structure of the bonds is fixed between
  truncations, so the same fusions and the same index permutations recur
  thousands of times. `make_pipe` and the combine/split *plans* are memoised,
  and each fusion executes as one `concatenate` plus one vectorised
  scatter/gather rather than one Python operation per block. This is roughly an
  order of magnitude on small systems, where Python overhead would otherwise
  dominate.
* **$\mathcal L^2$ compression.** The naive product has $D=D_\mathcal{L}^2$ but
  a much smaller true MPO rank (100 → 24 for a nearest-neighbour chain); one QR
  sweep plus one SVD sweep recovers it exactly.

---

## 7. References

1. A. C. Tiegel, S. R. Manmana, T. Pruschke, A. Honecker,
   *Matrix product state formulation of frequency-space dynamics at finite temperatures*,
   Phys. Rev. B **90**, 060406(R) (2014); arXiv:1312.6044.
   Erratum: Phys. Rev. B **94**, 179908 (2016).
2. E. Jeckelmann, *Dynamical density-matrix renormalization-group method*,
   Phys. Rev. B **66**, 045114 (2002); cond-mat/0203500.
3. T. D. Kühner, S. R. White, *Dynamical correlation functions using the DMRG*,
   Phys. Rev. B **60**, 335 (1999).
4. A. Nocera, G. Alvarez, *Spectral functions with the DMRG: Krylov-space approach
   for correction vectors*, Phys. Rev. E **94**, 053308 (2016); arXiv:1607.03538.
5. T. Jiang, W. Li, J. Ren, Z. Shuai, *Finite temperature dynamical density matrix
   renormalization group for spectroscopy in frequency domain*,
   J. Phys. Chem. Lett. **11**, 3761 (2020).
6. F. Verstraete, J. J. García-Ripoll, J. I. Cirac, *Matrix product density operators*,
   Phys. Rev. Lett. **93**, 207204 (2004); A. E. Feiguin, S. R. White,
   Phys. Rev. B **72**, 220401(R) (2005). (Purification.)
7. T. Barthel, U. Schollwöck, S. R. White, Phys. Rev. B **79**, 245101 (2009);
   C. Karrasch, J. H. Bardarson, J. E. Moore, Phys. Rev. Lett. **108**, 227206 (2012);
   T. Barthel, New J. Phys. **15**, 073010 (2013). (Entanglement control in
   purified time evolution — the ancilla gauge freedom that the Liouvillian
   formulation makes automatic in frequency space.)
8. A. C. Tiegel, *Finite-temperature dynamics of low-dimensional quantum systems
   with DMRG methods*, PhD thesis, Göttingen (2016).
9. S. Singh, R. N. C. Pfeifer, G. Vidal, Phys. Rev. A **82**, 050301(R) (2010) and
   Phys. Rev. B **83**, 115125 (2011); A. Weichselbaum, Ann. Phys. **327**, 2972 (2012).
   (Symmetric tensor networks.)
10. A. Holzner, A. Weichselbaum, I. P. McCulloch, U. Schollwöck, J. von Delft,
    Phys. Rev. B **83**, 195115 (2011). (Chebyshev MPS.)
