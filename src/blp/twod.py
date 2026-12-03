"""2D experiments of MacLachlan, Madden & Nhan (2022), Sec. 3, plus standard solver baselines.

  -eps Lap u - c1 u_x - c2 u_y + r u = f  on (0,1)^2,  u = 0 on the boundary,  c1, c2 >= 0.

Upwind finite differences (forward differences for -c.grad u) on a tensor-product Shishkin
mesh with N x N intervals, sigma = 5/2 and N/2 intervals on each side of each transition point.

Test problem A (eq. 17): c = (1, 0), r = 1; exponential layer at x = 0, parabolic layer at y = 0.
Test problem B (eq. 18): c = (2, 3), r = 1; exponential layers at x = 0 and y = 0.
Both use manufactured solutions; f is derived symbolically with sympy.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import sympy as sy

SIGMA = 2.5


@dataclass(frozen=True)
class Problem2D:
    name: str
    c1: float
    c2: float
    r: float
    parabolic_y: bool  # True: tau_y ~ sqrt(eps) (problem A); False: tau_y ~ eps / c2


@lru_cache(maxsize=None)
def _manufactured(name: str):
    x, y, e = sy.symbols("x y e", positive=True)
    if name == "A":
        X = sy.cos(sy.pi * x / 2) - (sy.exp(-x / e) - sy.exp(-1 / e)) / (1 - sy.exp(-1 / e))
        Y = (1 - sy.exp(-y / sy.sqrt(e))) / (1 - sy.exp(-1 / sy.sqrt(e))) - y ** sy.Rational(5, 2)
        c1, c2, r = 1, 0, 1
    else:
        X = sy.cos(sy.pi * x / 2) * (1 - sy.exp(-2 * x / e))
        Y = (1 - y) ** 3 * (1 - sy.exp(-3 * y / e))
        c1, c2, r = 2, 3, 1
    # u = X(x) Y(y): build f from 1D derivatives (no symbolic expansion, which would create
    # exp(+1/e) factors that overflow).
    fx = [sy.lambdify((x, e), sy.diff(X, x, k), "numpy") for k in range(3)]
    fy = [sy.lambdify((y, e), sy.diff(Y, y, k), "numpy") for k in range(3)]

    def u(xx, yy, ee):
        return fx[0](xx, ee) * fy[0](yy, ee)

    def f(xx, yy, ee):
        X0, X1, X2 = (g(xx, ee) for g in fx)
        Y0, Y1, Y2 = (g(yy, ee) for g in fy)
        return -ee * (X2 * Y0 + X0 * Y2) - c1 * X1 * Y0 - c2 * X0 * Y1 + r * X0 * Y0

    return u, f


PROBLEMS = {
    "A": Problem2D("A", 1.0, 0.0, 1.0, parabolic_y=True),
    "B": Problem2D("B", 2.0, 3.0, 1.0, parabolic_y=False),
}


def exact(p: Problem2D, X, Y, eps):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return _manufactured(p.name)[0](X, Y, eps)


def rhs(p: Problem2D, X, Y, eps):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return _manufactured(p.name)[1](X, Y, eps)


def _piecewise(N: int, tau: float) -> np.ndarray:
    m = N // 2
    return np.concatenate([np.linspace(0, tau, m + 1), np.linspace(tau, 1, m + 1)[1:]])


def mesh(p: Problem2D, N: int, eps: float):
    tx = min(0.5, SIGMA * eps * np.log(N) / p.c1)
    ty = min(0.5, SIGMA * np.sqrt(eps) * np.log(N)) if p.parabolic_y else min(0.5, SIGMA * eps * np.log(N) / p.c2)
    return _piecewise(N, tx), _piecewise(N, ty)


def assemble(p: Problem2D, N: int, eps: float):
    """Matrix for the (N-1)^2 interior unknowns, lexicographic with x fastest: k = (j-1)(N-1) + (i-1).

    Returns A (csr), b, the exact solution at the interior nodes, the meshes, and the
    five stencil arrays (W, E, S, Nn, C) on the interior grid (used to build preconditioners).
    """
    x, y = mesh(p, N, eps)
    h, k = np.diff(x), np.diff(y)
    hl, hr = h[:-1], h[1:]
    kl, kr = k[:-1], k[1:]
    hb, kb = 0.5 * (hl + hr), 0.5 * (kl + kr)
    HL, HR, HB = (np.broadcast_to(a[None, :], (N - 1, N - 1)) for a in (hl, hr, hb))  # [j, i]
    KL, KR, KB = (np.broadcast_to(a[:, None], (N - 1, N - 1)) for a in (kl, kr, kb))

    W = -eps / (HB * HL)
    E = -eps / (HB * HR) - p.c1 / HR
    S = -eps / (KB * KL)
    Nn = -eps / (KB * KR) - p.c2 / KR
    C = eps / HB * (1 / HL + 1 / HR) + eps / KB * (1 / KL + 1 / KR) + p.c1 / HR + p.c2 / KR + p.r

    n = N - 1
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [C.ravel()]
    for coef, dj, di in ((W, 0, -1), (E, 0, 1), (S, -1, 0), (Nn, 1, 0)):
        jj, ii = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        jn, iN = jj + dj, ii + di
        ok = (jn >= 0) & (jn < n) & (iN >= 0) & (iN < n)
        rows.append(idx[ok])
        cols.append(idx[jn[ok], iN[ok]])
        vals.append(coef[ok])
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n))

    Xi, Yi = np.meshgrid(x[1:-1], y[1:-1])  # [j, i]
    b = rhs(p, Xi, Yi, eps).ravel()
    u = exact(p, Xi, Yi, eps).ravel()
    return A, b, u, (x, y)


def partition(N: int):
    """Index sets C, X, Y, I of the paper's eq. (16) (interior unknowns, lexicographic).

    x-layer: i <= N/2 (x_i <= tau_x, transition point included); same for y.
    C = x-layer & y-layer, X = x-layer only ([0,tau_x] x (tau_y,1]),
    Y = y-layer only ((tau_x,1] x [0,tau_y]), I = the rest.
    """
    n = N - 1
    jj, ii = np.meshgrid(np.arange(1, N), np.arange(1, N), indexing="ij")
    inx, iny = (ii <= N // 2).ravel(), (jj <= N // 2).ravel()
    k = np.arange(n * n)
    return {"C": k[inx & iny], "X": k[inx & ~iny], "Y": k[~inx & iny], "I": k[~inx & ~iny]}
