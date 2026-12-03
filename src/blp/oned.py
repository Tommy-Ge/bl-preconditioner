"""1D experiments of MacLachlan, Madden & Nhan, SIMAX 43(2), 2022 (arXiv:2108.13468), Sec. 2.

Problem (13):  -eps u'' - (2 + sin 5x) u' + u = 4 e^{-x} on (0,1), u(0) = u(1) = 0.
Layer at x = 0. Upwind scheme (5) on the Shishkin mesh (6) with
tau = min(1/2, 2 eps / C_low ln N), N/2 intervals on each side, C_low = 1.

Boundary-layer preconditioner (9): split the interior unknowns into L (x_1..x_{N/2},
up to and including the transition point) and I (the rest). Keep A_LL, A_LI, A_IL
exactly and replace A_II by its upper triangle (incl. the diagonal).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

C_LOW = 1.0


def c(x):
    return 2.0 + np.sin(5.0 * x)


def r(x):
    return np.ones_like(x)


def f(x):
    return 4.0 * np.exp(-x)


def shishkin(N: int, eps: float, n_fine_per_coarse: int = 1) -> np.ndarray:
    """Shishkin mesh with N intervals; n_fine_per_coarse > 1 refines each piece uniformly
    with the SAME transition point (used for the reference solution, as in the paper)."""
    tau = min(0.5, 2.0 * eps / C_LOW * np.log(N))
    m = N // 2 * n_fine_per_coarse
    return np.concatenate([np.linspace(0, tau, m + 1), np.linspace(tau, 1, m + 1)[1:]])


def assemble(x: np.ndarray, eps: float):
    """Upwind matrix (5) for the interior nodes and the right-hand side."""
    h = np.diff(x)
    hl, hr = h[:-1], h[1:]
    hb = 0.5 * (hl + hr)
    xi = x[1:-1]
    ci = c(xi)
    lower = -eps / (hl * hb)
    diag = eps / hb * (1 / hl + 1 / hr) + ci / hr + r(xi)
    upper = -eps / (hr * hb) - ci / hr
    A = sp.diags([lower[1:], diag, upper[:-1]], [-1, 0, 1], format="csr")
    return A, f(xi)


def bl_preconditioner(A: sp.spmatrix, N: int) -> sp.csr_matrix:
    """M of eq. (9): drop the strictly lower part of A_II (I = interior unknowns past tau)."""
    nL = N // 2  # unknowns x_1 .. x_{N/2}
    A = sp.csr_matrix(A)
    L = sp.tril(A, k=-1).tolil()
    L[:nL, :] = 0  # keep rows in L
    L[:, :nL] = 0  # keep the A_IL block (columns in L)
    return sp.csr_matrix(A - L.tocsr())


def discrete_solution(N: int, eps: float) -> np.ndarray:
    A, b = assemble(shishkin(N, eps), eps)
    return spsolve(A.tocsc(), b)


def error_vs_reference(N: int, eps: float, refine: int = 64) -> float:
    """Max nodal error against the solution on the mesh with the same transition point
    and refine*N intervals (the paper's Table 1 uses refine = 64)."""
    U = discrete_solution(N, eps)
    x_ref = shishkin(N, eps, n_fine_per_coarse=refine)
    A, b = assemble(x_ref, eps)
    Uref = spsolve(A.tocsc(), b)
    return float(np.max(np.abs(U - Uref[refine - 1::refine][: N - 1])))


def coarse_alpha(N: int, eps: float) -> float:
    """alpha with alpha/N <= h_i on the coarse part: h = 2(1 - tau)/N."""
    tau = min(0.5, 2.0 * eps / C_LOW * np.log(N))
    return 2.0 * (1.0 - tau)
