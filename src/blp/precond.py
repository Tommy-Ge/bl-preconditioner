"""Preconditioners for the 2D upwind matrix. Each builder returns (apply, setup_seconds, info)."""

from __future__ import annotations

import time

import numpy as np
import pyamg
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from .twod import partition


def split_stencil(A: sp.csr_matrix, n: int) -> dict[str, sp.csr_matrix]:
    """Split A = C + W + E + S + N by stencil direction (offsets 0, -1, +1, -n, +n)."""
    A = A.tocoo()
    d = A.col - A.row
    out = {}
    for name, off in (("C", 0), ("W", -1), ("E", 1), ("S", -n), ("N", n)):
        m = d == off
        out[name] = sp.csr_matrix((A.data[m], (A.row[m], A.col[m])), shape=A.shape)
    return out


def _lu(M):
    lu = sla.splu(sp.csc_matrix(M))
    return lu.solve


# ------------------------------------------------------------------------------------------
# Boundary-layer preconditioner, eq. (16)
# ------------------------------------------------------------------------------------------
def boundary_layer(A: sp.csr_matrix, N: int, corner: str = "lu", corner_tol: float = 1e-3,
                   corner_maxcycles: int = 50):
    """Block upper-triangular M with block order C, X, Y, I (applied by back substitution
    I -> Y -> X -> C), off-diagonal blocks taken from A, and diagonal blocks

      M_II = A_II without West/South couplings  (one downstream Gauss-Seidel sweep)
      M_YY = A_YY without West couplings        (constant-x line solves, right to left)
      M_XX = A_XX without South couplings       (constant-y line solves, top to bottom)
      M_CC = A_CC exactly (corner="lu", the paper's idealised M-hat) or approximately by
             AIR AMG V-cycles until the corner residual drops by corner_tol (corner="amg").
             (The paper uses a geometric multigrid here. pyamg's classical Ruge-Stueben AMG
             diverges on this nonsymmetric block, so AIR is used instead.)

    The block-triangular M_II, M_YY, M_XX are applied with a sparse LU of each block; since
    each is (block) triangular with tridiagonal diagonal blocks this costs O(#unknowns).
    """
    t0 = time.perf_counter()
    n = N - 1
    P = partition(N)
    st = split_stencil(A, n)
    A_noW = A - st["W"]
    A_noS = A - st["S"]
    A_noWS = A - st["W"] - st["S"]

    def blk(M, r, c):
        return sp.csr_matrix(M[r][:, c])

    C, X, Y, I = P["C"], P["X"], P["Y"], P["I"]
    sII = _lu(blk(A_noWS, I, I))
    sYY = _lu(blk(A_noW, Y, Y))
    sXX = _lu(blk(A_noS, X, X))
    A_YI, A_XY, A_XI = blk(A, Y, I), blk(A, X, Y), blk(A, X, I)
    A_CX, A_CY, A_CI = blk(A, C, X), blk(A, C, Y), blk(A, C, I)
    A_CC = blk(A, C, C)
    info = {"sizes": {k: len(v) for k, v in P.items()}, "corner_cycles": []}
    if corner == "lu":
        sCC = _lu(A_CC)
    elif corner == "amg":
        ml = pyamg.air_solver(A_CC, max_coarse=500)
        info["amg_levels"] = len(ml.levels)

        def sCC(rc):
            res = []
            z = ml.solve(rc, x0=np.zeros_like(rc), tol=corner_tol, maxiter=corner_maxcycles,
                         cycle="V", residuals=res)
            info["corner_cycles"].append(len(res) - 1)
            return z
    else:
        raise ValueError(corner)

    def apply(r):
        z = np.empty_like(r)
        zI = sII(r[I])
        zY = sYY(r[Y] - A_YI @ zI)
        zX = sXX(r[X] - A_XY @ zY - A_XI @ zI)
        zC = sCC(r[C] - A_CX @ zX - A_CY @ zY - A_CI @ zI)
        z[I], z[Y], z[X], z[C] = zI, zY, zX, zC
        return z

    return apply, time.perf_counter() - t0, info


# ------------------------------------------------------------------------------------------
# Baselines
# ------------------------------------------------------------------------------------------
def identity(A, N):
    return (lambda r: r), 0.0, {}


def jacobi(A, N):
    t0 = time.perf_counter()
    dinv = 1.0 / A.diagonal()
    return (lambda r: dinv * r), time.perf_counter() - t0, {}


def downstream_gs(A, N):
    """One Gauss-Seidel sweep ordered against the flow (from (1,1) towards (0,0)):
    M = C + E + N, an upper-triangular matrix in lexicographic order."""
    t0 = time.perf_counter()
    st = split_stencil(A, N - 1)
    M = sp.csr_matrix(st["C"] + st["E"] + st["N"])
    solve = _lu(M)
    return solve, time.perf_counter() - t0, {}


def ilut(A, N, drop_tol=1e-4, fill_factor=5):
    """SuperLU ILUT in the natural (lexicographic) ordering without pivoting. With SuperLU's
    default column ordering + partial pivoting the factorisation breaks down ("exactly
    singular") for small eps on this badly scaled matrix."""
    t0 = time.perf_counter()
    ilu = sla.spilu(sp.csc_matrix(A), drop_tol=drop_tol, fill_factor=fill_factor,
                    permc_spec="NATURAL", diag_pivot_thresh=0.0)
    return ilu.solve, time.perf_counter() - t0, {"nnz_ratio": (ilu.L.nnz + ilu.U.nnz) / A.nnz}


def amg_classical(A, N):
    """Classical (Ruge-Stueben) AMG, one V-cycle per application."""
    t0 = time.perf_counter()
    ml = pyamg.ruge_stuben_solver(sp.csr_matrix(A), max_coarse=500)
    Mop = ml.aspreconditioner(cycle="V")
    return (lambda r: Mop @ r), time.perf_counter() - t0, {"levels": len(ml.levels)}


def amg_air(A, N):
    """AIR (approximate ideal restriction) AMG, built for advection-dominated problems."""
    t0 = time.perf_counter()
    ml = pyamg.air_solver(sp.csr_matrix(A), max_coarse=500)
    Mop = ml.aspreconditioner(cycle="V")
    return (lambda r: Mop @ r), time.perf_counter() - t0, {"levels": len(ml.levels)}


def bl_lu(A, N):
    return boundary_layer(A, N, corner="lu")


def bl_amg(A, N):
    return boundary_layer(A, N, corner="amg")


PRECONDITIONERS = {
    "none": identity,
    "Jacobi": jacobi,
    "downstream GS": downstream_gs,
    "ILUT(1e-4,5)": ilut,
    "AMG (classical)": amg_classical,
    "AMG (AIR)": amg_air,
    "BL, corner LU": bl_lu,
    "BL, corner AMG": bl_amg,
}
