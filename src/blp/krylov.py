"""Flexible GMRES (right preconditioned) with a stopping test on the TRUE residual.

The preconditioner may change from one iteration to the next (e.g. "V-cycles until the
residual drops by 10^3"), which is why FGMRES is used, as in MacLachlan, Madden & Nhan (2022).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Result:
    x: np.ndarray
    iters: int
    converged: bool
    resnorms: list = field(default_factory=list)


def fgmres(A, b, M: Callable[[np.ndarray], np.ndarray] | None = None, *, tol: float,
           norm: str = "2", x0=None, restart: int = 200, maxiter: int = 2000) -> Result:
    """Solve A x = b until ||b - A x||_norm <= tol (absolute). norm in {"2", "inf"}.

    For norm="2" the Arnoldi least-squares residual is used (it equals the true residual
    in exact arithmetic); a final true-residual check guards against drift. For "inf"
    the iterate is formed and the true residual is checked every step.
    """
    M = M or (lambda r: r)
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.astype(float).copy()
    r = b - A @ x
    nrm = (lambda v: np.linalg.norm(v)) if norm == "2" else (lambda v: np.max(np.abs(v)))
    hist = [nrm(r)]
    if hist[-1] <= tol:
        return Result(x, 0, True, hist)
    total = 0
    while total < maxiter:
        beta = np.linalg.norm(r)
        m = min(restart, maxiter - total)
        V = np.zeros((m + 1, n))
        Z = np.zeros((m, n))
        H = np.zeros((m + 1, m))
        V[0] = r / beta
        cs, sn = np.zeros(m), np.zeros(m)
        g = np.zeros(m + 1)
        g[0] = beta
        k_done = 0
        for k in range(m):
            Z[k] = M(V[k])
            w = A @ Z[k]
            for i in range(k + 1):  # modified Gram-Schmidt
                H[i, k] = w @ V[i]
                w -= H[i, k] * V[i]
            H[k + 1, k] = np.linalg.norm(w)
            if H[k + 1, k] > 0:
                V[k + 1] = w / H[k + 1, k]
            for i in range(k):  # apply previous Givens rotations
                t = cs[i] * H[i, k] + sn[i] * H[i + 1, k]
                H[i + 1, k] = -sn[i] * H[i, k] + cs[i] * H[i + 1, k]
                H[i, k] = t
            d = np.hypot(H[k, k], H[k + 1, k])
            cs[k], sn[k] = H[k, k] / d, H[k + 1, k] / d
            H[k, k] = d
            H[k + 1, k] = 0.0
            g[k + 1] = -sn[k] * g[k]
            g[k] = cs[k] * g[k]
            total += 1
            k_done = k + 1
            if norm == "2":
                res = abs(g[k + 1])
            else:
                y = np.linalg.solve(np.triu(H[:k_done, :k_done]), g[:k_done])
                res = nrm(b - A @ (x + Z[:k_done].T @ y))
            hist.append(res)
            if res <= tol or H[k + 1, k] == 0 and d == 0:
                break
        y = np.linalg.solve(np.triu(H[:k_done, :k_done]), g[:k_done])
        x = x + Z[:k_done].T @ y
        r = b - A @ x
        if nrm(r) <= tol:
            hist[-1] = nrm(r)
            return Result(x, total, True, hist)
    return Result(x, total, False, hist)
