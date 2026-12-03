# bl-preconditioner: solving the linear systems of singularly perturbed convection–diffusion

This repository reproduces the numerical experiments of

> S. MacLachlan, N. Madden, T. A. Nhan, **A boundary-layer preconditioner for singularly perturbed convection diffusion**, *SIAM J. Matrix Anal. Appl.* 43(2), 2022, 561–583 ([arXiv:2108.13468](https://arxiv.org/abs/2108.13468)).

It also compares that preconditioner with standard choices on the same matrices: no preconditioner, Jacobi, Gauss–Seidel, ILU, classical AMG and AIR AMG (`pyamg`). The comparison is explained through the spectrum and condition number of the preconditioned operator. Everything is Python (NumPy/SciPy/pyamg), and `make all` runs in about 10 minutes on a laptop.

## Main results

| What I checked | Verdict | Where |
|---|---|---|
| Paper's Table 1 (1D discretisation error) | ✅ All 10 entries with ε ≥ 0.1 agree to every printed digit. For ε ≤ 10⁻² the agreement is within 1%, with the gap traced to how the reference solution is computed | 1D section |
| Paper's Table 2 (1D GMRES iterations) | ✅ 19 of 26 entries identical and the rest off by 1 (stopping constant C = 0.25, which the paper does not state) | 1D section |
| Theorem 6: spec(M⁻¹A) ⊂ [1 − 8εN/(Cα), 1] | ✅ λ_min lies above the bound in all 12 cases. Spurious eigenvalues with Re λ > 1 in double precision turn out to be rounding error, shown by recomputing at 30 and 60 digits | Fig 1 |
| Paper's Tables 3 and 6 (2D errors, problems A and B) | ✅ Within 0.3–1.1% at N = 128 … 1024 for every ε | 2D section |
| Paper's Tables 4 and 7 (2D iterations) | ✅ The trend is reproduced: iterations grow with εN and fall as ε → 0. At the hardest settings the counts are **identical** (B, ε = 10⁻⁴: 6 and 14 at N = 512 and 1024; A, ε = 10⁻⁵: 5 and 9). Elsewhere I need 1–3 fewer iterations | 2D section |
| The BL preconditioner beats standard solvers in the singularly perturbed regime | ✅ 1–14 iterations in every case. No preconditioner, Jacobi and downstream Gauss–Seidel never converge (500 iterations). ILUT converges on problem A (with counts growing in N) and classical AMG only for the larger ε there; both fail on problem B. AIR AMG is the only robust standard method, but it needs 5–54 iterations, and **more** as ε → 0, whereas BL needs **fewer** | Fig 2 |
| Spectral explanation | κ(A) grows like 1/ε (10× per decade). Jacobi scaling removes the ε-dependence, but κ(D⁻¹A) still grows like N². For BL with an exact corner block, ρ(I − M⁻¹A) ≈ (0.6–0.8) εN in 2D too: linear in εN, like the 1D theorem, and much smaller than the εN²-type 2D bound | Fig 4 |


## 1D: problem (13) of the paper

$-\varepsilon u'' - (2+\sin 5x)\,u' + u = 4e^{-x}$ on (0, 1) with $u(0)=u(1)=0$. The problem is discretised with upwind differences on a Shishkin mesh, $\tau=\min\{1/2,\ 2\varepsilon\ln N/C_{low}\}$ and $C_{low}=1$.

The **preconditioner** splits the unknowns into the layer part L ($x_1,\dots,x_{N/2}$, including the transition point) and the interior part I. It keeps $A_{LL}, A_{LI}, A_{IL}$ exactly and replaces $A_{II}$ by its upper triangle:

$$M=\begin{pmatrix}A_{LL}&A_{LI}\\A_{IL}&\mathrm{triu}(A_{II})\end{pmatrix}.$$

Away from the layer the mesh is coarse ($h\gg\varepsilon$), so the dropped entries $-\varepsilon/(h_i\bar h_i)=O(\varepsilon N^2)$ are small compared with the convective ones. In the layer nothing is dropped. This gives Theorem 6 of the paper: all eigenvalues of $M^{-1}A$ lie in $[1-8\varepsilon N/(C_{low}\alpha),\,1]$.

**Table 1 (discretisation error) is reproduced.** For ε = 1 and 0.1 the mesh is uniform and all 10 entries agree with the paper to every printed digit. For ε ≤ 10⁻², my errors against the paper's stated reference (same transition point, 64N intervals) are 0.8–1.0% below the paper's. With a 512N reference they are 0.4–0.7% above it. The paper's values sit between the two, so the small gap is in how the reference solution was computed, which the paper describes only briefly. The full side-by-side table is in [`results/tables.md`](results/tables.md).

**Table 2 (GMRES iterations) is reproduced to within one iteration.** The stopping rule is $\|R\|_\infty\le C\,\|U^E\|_\infty N^{-1}\ln N$, and the constant C is not given in the paper. With C = 0.25, 19 of the 26 reported entries are identical and the others differ by exactly 1. For example, the hardest row ε = 10⁻⁴ gives 2, 4, 6, 14, 37 against the paper's 2, 4, 6, 14, 38. The iteration count grows with εN, exactly as Theorem 6 predicts.

**Theorem 6 (eigenvalues).** In every case (ε ∈ {10⁻⁴, 10⁻⁵, 10⁻⁶}, N = 128 … 1024), λ_min(M⁻¹A) lies above the bound 1 − 8t, where t = εN/(C α). At least N/2 eigenvalues equal 1, as in Theorem 2. The paper also reports an empirical band [1 − 4t, 1 − t/2]. λ_min lies inside it whenever λ_min is clearly separated from rounding noise.

![eig1d](figures/fig1_eig_1d.png)

**A floating-point subtlety worth knowing.** In double precision, `eig(M⁻¹A)` returns eigenvalues with Re λ > 1 and Im λ ≠ 0, for example max Re λ = 1.0007 and |Im λ| = 8·10⁻⁴ at ε = 10⁻⁴, N = 128. That would contradict λ ≤ 1. Recomputing the same spectrum in multiprecision (mpmath) shows it is rounding error, amplified by the strong non-normality of M⁻¹A:

| digits | λ_min | max Re λ − 1 | max \|Im λ\| |
|---|---|---|---|
| 16 (double) | 0.97745881185515 | 6.9e-04 | 8.0e-04 |
| 30 | 0.97745881185516 | 2.3e-04 | 2.5e-04 |
| 60 | 0.97745881185516 | 3.2e-05 | 3.3e-05 |

λ_min is stable to 13 digits. The spurious cloud around 1 shrinks as precision increases. The eigenvalue equal to 1 is highly defective (the block $M_{II}^{-1}A_{II}=I+M_{II}^{-1}L$ is a perturbed Jordan-like structure), so perturbations of size δ move it by much more than δ. This is also a reminder that for non-normal matrices the GMRES iteration count is governed by more than the eigenvalues.


## 2D: test problems (17) and (18) of the paper

$-\varepsilon\Delta u - c\cdot\nabla u + u = f$ on the unit square with homogeneous Dirichlet conditions. Both problems use manufactured solutions, and the right-hand sides are derived symbolically with sympy.

* **Problem A**: c = (1, 0). It has an exponential layer at x = 0 and a parabolic layer at y = 0.
* **Problem B**: c = (2, 3). It has exponential layers at x = 0 and y = 0.

Both are discretised with upwind differences on an N × N tensor-product Shishkin mesh with σ = 5/2. The paper's **preconditioner (16)** orders the unknowns as corner C, x-layer X, y-layer Y and interior I, and is block upper-triangular with the off-diagonal blocks taken from A. The diagonal blocks are:

| block | paper | here |
|---|---|---|
| M_II | one downstream Gauss–Seidel sweep | same: A_II without West/South couplings |
| M_YY, M_XX | line solves (Thomas algorithm), ordered downstream | same: A_YY without West, A_XX without South couplings |
| M_CC | geometric multigrid until the corner residual drops by 10³ | (a) exact sparse LU, the idealised M̂ of the 2D analysis; (b) AIR AMG until the residual drops by 10³ |

The outer solver is FGMRES, stopped when ‖r‖₂ ≤ 10 N⁻¹ ln N, the paper's criterion.

**Errors (Tables 3 and 6).** For example, problem B at ε = 10⁻⁶ gives:

| N | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|
| paper (FGMRES iterate) | 3.729e-2 | 2.261e-2 | 1.325e-2 | 7.572e-3 |
| ours, direct solve | 3.711e-2 | 2.250e-2 | 1.319e-2 | 7.536e-3 |

All 32 (problem, ε, N) cells agree within 0.3–1.1%. My direct-solve errors are always slightly *smaller*. The paper reports the error of the FGMRES iterate, which includes the algebraic error left by the loose stopping tolerance. My own FGMRES iterates sometimes land even closer to the paper's numbers (e.g. 2.259e-2 vs the paper's 2.261e-2 for B, ε = 10⁻⁷, N = 256).

**Iterations (Tables 4 and 7)**, written as paper / ours with LU corner / ours with AMG corner:

| | N = 128 | 256 | 512 | 1024 |
|---|---|---|---|---|
| A, ε = 1e-5 | 3 / 2 / 2 | 4 / 3 / 3 | **5 / 5 / 5** | **9 / 9 / 9** |
| A, ε = 1e-8 | 4 / 1 / 1 | 4 / 1 / 1 | 4 / 2 / 2 | 5 / 2 / 2 |
| B, ε = 1e-4 | 3 / 2 / 2 | 4 / 3 / 3 | **6 / 6 / 6** | **14 / 14 / 14** |
| B, ε = 1e-7 | 4 / 1 / 2 | 5 / 1 / 2 | 5 / 2 / 2 | 5 / 2 / 2 |

Where εN is large, which is the regime that determines the iteration count, the numbers coincide exactly. Where εN is tiny, the paper reports 3–5 and I get 1–2. The likely reason is that the paper's corner multigrid and line solves introduce an O(1) inexactness that my exact or AIR-based blocks do not. The FGMRES initial guess and restart are not stated in the paper either.

**Comparison with standard preconditioners.** All use FGMRES(50) with the same stopping test and a cap of 500 iterations. Full tables are in [`results/tables.md`](results/tables.md).

![iterations](figures/fig2_iterations_2d.png)

| method | A, ε = 1e-8 (N = 128 / 256 / 512) | B, ε = 1e-7 (N = 128 / 256 / 512) |
|---|---|---|
| none, Jacobi, downstream GS | 500† / 500† / 500† | 500† / 500† / 500† |
| ILUT(10⁻⁴, fill 5), natural ordering | 25 / 45 / 118 | 500† / 500† / 500† |
| classical AMG (Ruge–Stüben), 1 V-cycle | 500† / 343 / 500† | 500† / 500† / 500† |
| AIR AMG, 1 V-cycle | 10 / 12 / 12 | 18 / 23 / 54 |
| **BL, corner LU** | **1 / 1 / 2** | **1 / 1 / 2** |
| **BL, corner AIR** | **1 / 1 / 2** | **2 / 2 / 2** |

Why these methods behave as they do:

* **Jacobi** fixes the scaling: κ(D⁻¹A) is independent of ε (Fig 4). But κ(D⁻¹A) still grows like N², and the operator is strongly non-normal, so restarted GMRES makes almost no progress.
* **Downstream Gauss–Seidel** is exact for the reduced (ε = 0) operator, so it is excellent away from the layers. Inside the layers, where diffusion and convection balance (mesh Péclet number O(1)), dropping the West/South couplings is an O(1) error. GMRES cannot repair that on N² unknowns. This is exactly why the BL preconditioner treats the layer blocks separately.
* **ILUT** works for the parabolic-layer problem A, but its iteration count grows with N. On problem B it stalls. It also needed natural ordering without pivoting: SuperLU's defaults break down ("exactly singular") for small ε.
* **Classical AMG** assumes near-symmetric M-matrix behaviour and fails once convection dominates. **AIR** is designed for advection and stays robust, but its count grows as ε → 0 on problem B (18 → 54). BL behaves the opposite way, because its error is O(εN).

**Wall time (Python, single core).** At N = 1024 (about 1.05M unknowns) the BL-preconditioned solve, setup included, takes 2.2–3.7 s, against 5.2–5.5 s for SuperLU. That is a **1.5–2.4× speedup**, similar to AIR (2.1–4.3 s). The paper reports up to 40× over UMFPACK with a C implementation and a cheap geometric multigrid on the corner. Here the corner solve (sparse LU or AMG setup on a quarter of the unknowns) and Python overhead dominate, so I do not claim the paper's timings.

![time](figures/fig3_time_2d.png)

**Spectra (problem B, dense, N ≤ 64).**

![spectra](figures/fig4_spectra_2d.png)

* κ₂(A) ≈ 3·10⁹ at N = 16, ε = 10⁻⁸, and grows by exactly 10× per decade of ε. κ₂(D⁻¹A) = 89, 342, 1420 for N = 16, 32, 64: independent of ε and ∝ N², consistent with the C N²/ln N bound the paper quotes from Roos.
* For BL with the exact corner block, ρ(I − M⁻¹A)/(εN) = 0.58–0.78 over 21 (N, ε) pairs. The paper proves only ρ ≤ CεN²/(1 + CεN²) in 2D. These data suggest the 1D-type estimate O(εN) also holds in 2D, at least for problem B and an exact corner solve. This would be the natural thing to try to prove.
* The eigenvalues near 1 form a small complex cloud (|Im λ| ≲ 3·10⁻³ at ε = 10⁻³). As in 1D, this is most likely rounding error amplified by non-normality and should not be read as a real spectrum.

## Reproduce

```bash
make setup   # uv venv (Python 3.12) + numpy, scipy, pyamg, sympy, mpmath
make all     # pytest (11 tests), scripts/run_all.py (~9 min), scripts/report.py
```

* [`src/blp/oned.py`](src/blp/oned.py): 1D problem, mesh, preconditioner (9) and reference solution.
* [`src/blp/twod.py`](src/blp/twod.py): 2D upwind/Shishkin discretisation, manufactured solutions and the C/X/Y/I partition.
* [`src/blp/precond.py`](src/blp/precond.py): the boundary-layer preconditioner (16) and all baselines.
* [`src/blp/krylov.py`](src/blp/krylov.py): FGMRES with a true-residual (2- or ∞-norm) stopping test.
* [`src/blp/experiments.py`](src/blp/experiments.py): the paper's tables (as transcribed) and all experiments.

## References

* S. MacLachlan, N. Madden, T. A. Nhan, A boundary-layer preconditioner for singularly perturbed convection diffusion, SIAM J. Matrix Anal. Appl. 43(2), 2022, 561–583.
* T. A. Nhan, S. MacLachlan, N. Madden, Boundary layer preconditioners for finite-element discretizations of singularly perturbed reaction-diffusion problems, Numer. Algorithms 79, 2018, 281–310.
* S. MacLachlan, N. Madden, Robust solution of singularly perturbed problems using multigrid methods, SIAM J. Sci. Comput. 35(5), 2013.
* T. A. Manteuffel, S. Münzenmaier, J. Ruge, B. Southworth, Nonsymmetric reduction-based algebraic multigrid (AIR), SIAM J. Sci. Comput. 41(5), 2019.
