"""Experiments; each returns a JSON-serialisable dict (see scripts/run_all.py)."""

from __future__ import annotations

import time
import warnings

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from . import oned
from .krylov import fgmres
from .precond import PRECONDITIONERS, boundary_layer
from .twod import PROBLEMS, assemble

warnings.filterwarnings("ignore")

PAPER_T1 = {  # Table 1 of arXiv:2108.13468, N = 128 ... 2048
    1.0: [2.425e-3, 1.220e-3, 6.120e-4, 3.065e-4, 1.534e-4],
    1e-1: [2.725e-2, 1.409e-2, 7.173e-3, 3.619e-3, 1.818e-3],
    1e-2: [4.963e-2, 3.007e-2, 1.742e-2, 9.851e-3, 5.473e-3],
    1e-3: [4.822e-2, 2.927e-2, 1.699e-2, 9.627e-3, 5.357e-3],
    1e-4: [4.800e-2, 2.914e-2, 1.692e-2, 9.586e-3, 5.334e-3],
    1e-5: [4.798e-2, 2.913e-2, 1.691e-2, 9.582e-3, 5.332e-3],
    1e-6: [4.798e-2, 2.912e-2, 1.691e-2, 9.581e-3, 5.332e-3],
    1e-7: [4.798e-2, 2.912e-2, 1.691e-2, 9.581e-3, 5.332e-3],
    1e-8: [4.798e-2, 2.912e-2, 1.691e-2, 9.581e-3, 5.332e-3],
}
PAPER_T2 = {  # Table 2: GMRES iterations with M of (9); None = not reported
    1e-3: [4, None, None, None, None],
    1e-4: [2, 4, 6, 14, 38],
    1e-5: [1, 2, 3, 5, 9],
    1e-6: [1, 1, 2, 2, 4],
    1e-7: [1, 1, 1, 2, 2],
    1e-8: [1, 1, 1, 1, 2],
}
# Tables 3/4 (problem A) and 6/7 (problem B): errors and FGMRES iterations, N = 2^7 ... 2^11
PAPER_ERR = {
    "A": {1e-5: [3.822e-2, 2.204e-2, 1.242e-2, 6.915e-3, 3.783e-3],
          1e-6: [3.823e-2, 2.205e-2, 1.244e-2, 6.903e-3, 3.783e-3],
          1e-7: [3.823e-2, 2.205e-2, 1.244e-2, 6.902e-3, 3.783e-3],
          1e-8: [3.823e-2, 2.205e-2, 1.244e-2, 6.902e-3, 3.783e-3]},
    "B": {1e-4: [3.728e-2, 2.260e-2, 1.323e-2, 7.570e-3, 4.248e-3],
          1e-5: [3.729e-2, 2.261e-2, 1.325e-2, 7.572e-3, 4.248e-3],
          1e-6: [3.729e-2, 2.261e-2, 1.325e-2, 7.572e-3, 4.248e-3],
          1e-7: [3.730e-2, 2.261e-2, 1.325e-2, 7.572e-3, 4.248e-3]},
}
PAPER_ITERS = {
    "A": {1e-5: [3, 4, 5, 9, 23], 1e-6: [3, 3, 4, 5, 8], 1e-7: [3, 4, 4, 4, 5], 1e-8: [4, 4, 4, 5, 5]},
    "B": {1e-4: [3, 4, 6, 14, 40], 1e-5: [4, 4, 4, 6, 10], 1e-6: [4, 4, 5, 5, 5], 1e-7: [4, 5, 5, 5, 6]},
}
PAPER_NS_2D = [128, 256, 512, 1024, 2048]


# ------------------------------------------------------------------------------------------
# 1D
# ------------------------------------------------------------------------------------------
def table1(Ns=(128, 256, 512, 1024, 2048), refines=(64, 512)) -> dict:
    out = {"Ns": list(Ns), "paper": {str(k): v for k, v in PAPER_T1.items()}, "ours": {}}
    for ref in refines:
        out["ours"][str(ref)] = {str(e): [oned.error_vs_reference(N, e, ref) for N in Ns] for e in PAPER_T1}
    return out


def table2(Ns=(128, 256, 512, 1024, 2048), Cs=(1.0, 0.5, 0.25, 0.1)) -> dict:
    out = {"Ns": list(Ns), "paper": {str(k): v for k, v in PAPER_T2.items()}, "ours": {}}
    for C in Cs:
        rows = {}
        for eps in PAPER_T2:
            row = []
            for N in Ns:
                A, b = oned.assemble(oned.shishkin(N, eps), eps)
                UE = sla.spsolve(A.tocsc(), b)
                solve = sla.splu(oned.bl_preconditioner(A, N).tocsc()).solve
                res = fgmres(A, b, solve, tol=C * np.max(np.abs(UE)) * np.log(N) / N, norm="inf")
                row.append(res.iters)
            rows[str(eps)] = row
        out["ours"][str(C)] = rows
    return out


def eig1d(epss=(1e-4, 1e-5, 1e-6), Ns=(128, 256, 512, 1024)) -> dict:
    """Spectrum of M^{-1}A against Theorem 6: 1 - 8 eps N/(C alpha) <= lambda <= 1, and the
    empirical band [1 - 4t, 1 - t/2], t = eps N/(C alpha), reported in the paper."""
    out = []
    for eps in epss:
        for N in Ns:
            A, _ = oned.assemble(oned.shishkin(N, eps), eps)
            M = oned.bl_preconditioner(A, N)
            lam = la.eigvals(la.solve(M.toarray(), A.toarray()))
            t = eps * N / (oned.C_LOW * oned.coarse_alpha(N, eps))
            out.append({"eps": eps, "N": N, "lam_min": float(lam.real.min()), "lam_max": float(lam.real.max()),
                        "max_imag": float(np.abs(lam.imag).max()),
                        "n_unit": int(np.sum(np.abs(lam - 1) < 1e-8)),
                        "thm6_lower": 1 - 8 * t, "band": [1 - 4 * t, 1 - t / 2]})
    return {"rows": out}


def eig1d_precision(eps: str = "1e-4", N: int = 128, digits=(30, 60)) -> dict:
    """Re-compute the spectrum in multiprecision: the part of the spectrum that leaves the
    real interval (Re > 1, Im != 0) shrinks with precision, so it is rounding, amplified by
    the non-normality of M^{-1}A."""
    import mpmath as mp

    out = []
    A, _ = oned.assemble(oned.shishkin(N, float(eps)), float(eps))
    lam = la.eigvals(la.solve(oned.bl_preconditioner(A, N).toarray(), A.toarray()))
    out.append({"digits": 16, "lam_max": float(lam.real.max()), "max_imag": float(np.abs(lam.imag).max()),
                "lam_min": float(lam.real.min())})
    for d in digits:
        mp.mp.dps = d
        e = mp.mpf(eps)
        tau = min(mp.mpf(1) / 2, 2 * e / oned.C_LOW * mp.log(N))
        x = [tau * i / (N // 2) for i in range(N // 2 + 1)] + [tau + (1 - tau) * i / (N // 2) for i in range(1, N // 2 + 1)]
        n = N - 1
        Am = mp.zeros(n, n)
        for k in range(n):
            i = k + 1
            hl, hr = x[i] - x[i - 1], x[i + 1] - x[i]
            hb = (hl + hr) / 2
            ci = 2 + mp.sin(5 * x[i])
            Am[k, k] = e / hb * (1 / hl + 1 / hr) + ci / hr + 1
            if k > 0:
                Am[k, k - 1] = -e / (hl * hb)
            if k < n - 1:
                Am[k, k + 1] = -e / (hr * hb) - ci / hr
        Mm = Am.copy()
        for k in range(N // 2 + 1, n):
            Mm[k, k - 1] = 0
        E = mp.eig(mp.inverse(Mm) * Am, left=False, right=False)
        out.append({"digits": d, "lam_max": float(max(mp.re(v) for v in E)),
                    "max_imag": float(max(abs(mp.im(v)) for v in E)),
                    "lam_min": float(min(mp.re(v) for v in E))})
    mp.mp.dps = 15
    return {"eps": eps, "N": N, "rows": out}


# ------------------------------------------------------------------------------------------
# 2D
# ------------------------------------------------------------------------------------------
EPS_2D = {"A": [1e-5, 1e-6, 1e-7, 1e-8], "B": [1e-4, 1e-5, 1e-6, 1e-7]}
FAST = ("AMG (AIR)", "BL, corner LU", "BL, corner AMG")


def solver_comparison(Ns=(128, 256, 512, 1024), all_upto: int = 512, maxiter: int = 500,
                      restart: int = 50, problems=("A", "B")) -> dict:
    """FGMRES with each preconditioner; stopping ||b - A x||_2 <= 10 N^-1 ln N (the paper's).
    Every preconditioner is run for N <= all_upto; only the fast ones (and the direct
    solver) above that."""
    out = {"Ns": list(Ns), "maxiter": maxiter, "restart": restart, "results": []}
    for pn in problems:
        p = PROBLEMS[pn]
        for eps in EPS_2D[pn]:
            for N in Ns:
                A, b, u, _ = assemble(p, N, eps)
                t = time.perf_counter()
                U = sla.spsolve(A.tocsc(), b)
                t_direct = time.perf_counter() - t
                base = {"problem": pn, "eps": eps, "N": N, "n": int(A.shape[0])}
                out["results"].append({**base, "method": "direct (SuperLU)", "iters": 0, "converged": True,
                                       "setup": 0.0, "solve": t_direct, "err": float(np.max(np.abs(U - u)))})
                tol = 10 * np.log(N) / N
                for name, build in PRECONDITIONERS.items():
                    if N > all_upto and name not in FAST:
                        continue
                    try:
                        Mf, ts, info = build(A, N)
                        t = time.perf_counter()
                        res = fgmres(A, b, Mf, tol=tol, restart=restart, maxiter=maxiter)
                        tsol = time.perf_counter() - t
                        row = {**base, "method": name, "iters": res.iters, "converged": res.converged,
                               "setup": ts, "solve": tsol, "err": float(np.max(np.abs(res.x - u))),
                               "alg_err": float(np.max(np.abs(res.x - U)))}
                        if "corner_cycles" in info and info["corner_cycles"]:
                            row["corner_cycles_mean"] = float(np.mean(info["corner_cycles"]))
                        if "nnz_ratio" in info:
                            row["nnz_ratio"] = info["nnz_ratio"]
                    except Exception as ex:  # noqa: BLE001
                        row = {**base, "method": name, "failed": repr(ex)[:120]}
                    out["results"].append(row)
                print(f"  {pn} eps={eps:g} N={N} done", flush=True)
    return out


def spectra2d(Ns=(16, 32, 64), epss=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8), pn: str = "B") -> dict:
    """Dense spectral quantities on small meshes: cond_2(A), cond_2(D^{-1}A) (Jacobi
    scaling) and the spread of the spectrum of M^{-1}A for the BL preconditioner (exact corner)."""
    p = PROBLEMS[pn]
    rows = []
    for N in Ns:
        for eps in epss:
            A, _, _, _ = assemble(p, N, eps)
            Ad = A.toarray()
            s = la.svdvals(Ad)
            Dinv = 1.0 / np.diag(Ad)
            s2 = la.svdvals(Dinv[:, None] * Ad)
            apply, _, _ = boundary_layer(A, N, corner="lu")
            MinvA = np.column_stack([apply(Ad[:, j]) for j in range(Ad.shape[0])])
            lam = la.eigvals(MinvA)
            rho = float(np.max(np.abs(1 - lam)))
            rows.append({"N": N, "eps": eps, "cond_A": float(s[0] / s[-1]), "cond_DA": float(s2[0] / s2[-1]),
                         "rho_I_minus_MinvA": rho, "eps_N2": eps * N**2,
                         "lam": {"re": lam.real.tolist(), "im": lam.imag.tolist()} if N == Ns[-1] else None})
    return {"problem": pn, "rows": rows}
