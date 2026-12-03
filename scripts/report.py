"""Make figures/*.png and results/tables.md from results/*.json.  Usage: python scripts/report.py"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from blp.experiments import PAPER_ERR, PAPER_ITERS, PAPER_NS_2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
COLOR = {  # fixed order, one hue per method
    "none": "#9c9c9c", "Jacobi": "#257de0", "downstream GS": "#f47230", "ILUT(1e-4,5)": "#00b894",
    "AMG (classical)": "#f2a600", "AMG (AIR)": "#ee7fac", "BL, corner LU": "#6a4ce2",
    "BL, corner AMG": "#008a17", "direct (SuperLU)": "#191919",
}
MARK = {"none": "x", "Jacobi": "o", "downstream GS": "s", "ILUT(1e-4,5)": "^", "AMG (classical)": "v",
        "AMG (AIR)": "D", "BL, corner LU": "P", "BL, corner AMG": "*", "direct (SuperLU)": "o"}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
    "savefig.dpi": 160, "savefig.bbox": "tight",
})


def load(n):
    return json.loads((RES / f"{n}.json").read_text())


def fmt(v):
    return f"{v:.3e}"


# ---------------------------------------------------------------------------------------
def fig_eig1d(d):
    rows = d["rows"]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for eps, col in [(1e-4, "#257de0"), (1e-5, "#f47230")]:
        rr = [r for r in rows if r["eps"] == eps]
        N = [r["N"] for r in rr]
        ax.semilogx(N, [1 - r["lam_min"] for r in rr], marker="o", color=col, label=f"ε = {eps:g}: 1 − λ_min")
        ax.semilogx(N, [1 - r["thm6_lower"] for r in rr], ls="--", color=col, lw=1.2, label="Thm 6 bound 8t")
        ax.fill_between(N, [1 - r["band"][1] for r in rr], [1 - r["band"][0] for r in rr], color=col, alpha=0.12,
                        label="empirical band [t/2, 4t]")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel("1 − λ_min(M⁻¹A)")
    ax.set_title("1D: smallest eigenvalue vs. Theorem 6 (t = εN / (C α))", color=INK, fontsize=10)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    fig.savefig(FIG / "fig1_eig_1d.png")
    plt.close(fig)


def _group(cmp):
    g = defaultdict(dict)
    for r in cmp["results"]:
        g[(r["problem"], r["eps"], r["method"])][r["N"]] = r
    return g


def fig_iters(cmp):
    g = _group(cmp)
    panels = [("B", 1e-4), ("B", 1e-6), ("A", 1e-5), ("A", 1e-8)]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, (pn, eps) in zip(axs, panels):
        for m in COLOR:
            if m == "direct (SuperLU)" or (pn, eps, m) not in g:
                continue
            rr = g[(pn, eps, m)]
            N = sorted(k for k in rr if "iters" in rr[k])
            it = [rr[k]["iters"] for k in N]
            conv = [rr[k]["converged"] for k in N]
            ax.loglog(N, it, color=COLOR[m], marker=MARK[m], label=m, mfc="white" if not all(conv) else None)
        ax.axhline(cmp["maxiter"], color=INK2, lw=1, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N  (N² unknowns)")
        ax.set_title(f"problem {pn}, ε = {eps:g}", color=INK, fontsize=10)
    axs[0].set_ylabel("FGMRES iterations (cap = dotted)")
    axs[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.savefig(FIG / "fig2_iterations_2d.png")
    plt.close(fig)


def fig_time(cmp):
    g = _group(cmp)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (pn, eps) in zip(axs, [("A", 1e-8), ("B", 1e-6)]):
        for m in ["direct (SuperLU)", "ILUT(1e-4,5)", "AMG (AIR)", "BL, corner LU", "BL, corner AMG"]:
            rr = g.get((pn, eps, m), {})
            N = sorted(k for k in rr if "solve" in rr[k] and rr[k]["converged"])
            if N:
                ax.loglog(N, [rr[k]["setup"] + rr[k]["solve"] for k in N], marker=MARK[m], color=COLOR[m], label=m)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N")
        ax.set_title(f"problem {pn}, ε = {eps:g}: setup + solve", color=INK, fontsize=10)
    axs[0].set_ylabel("wall time [s] (converged runs only)")
    axs[0].legend(fontsize=8, loc="upper left")
    fig.savefig(FIG / "fig3_time_2d.png")
    plt.close(fig)


def fig_spectra(sp):
    rows = sp["rows"]
    Ns = sorted({r["N"] for r in rows})
    big = [r for r in rows if r["lam"] is not None]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    ax = axs[0]
    cols = ["#257de0", "#f47230", "#6a4ce2", "#008a17"]
    for r, c in zip([r for r in big if r["eps"] in (1e-3, 1e-4, 1e-6, 1e-8)], cols):
        ax.scatter(r["lam"]["re"], r["lam"]["im"], s=6, color=c, label=f"ε = {r['eps']:g}")
    ax.set_xlabel("Re λ")
    ax.set_ylabel("Im λ")
    ax.set_title(f"spectrum of M⁻¹A (BL, exact corner), N = {big[0]['N']}", color=INK, fontsize=10)
    ax.legend(fontsize=8, markerscale=2)

    ax = axs[1]
    for N, c in zip(Ns, cols):
        rr = [r for r in rows if r["N"] == N]
        e = [r["eps"] for r in rr]
        ax.loglog(e, [r["cond_A"] for r in rr], color=c, marker="o", label=f"κ(A), N={N}")
        ax.loglog(e, [r["cond_DA"] for r in rr], color=c, marker="s", ls="--", label=f"κ(D⁻¹A), N={N}")
    ax.invert_xaxis()
    ax.set_xlabel("ε")
    ax.set_title("2-norm condition numbers", color=INK, fontsize=10)
    ax.legend(fontsize=7, ncol=2)

    ax = axs[2]
    for N, c in zip(Ns, cols):
        rr = [r for r in rows if r["N"] == N]
        ax.loglog([r["eps"] * N for r in rr], [r["rho_I_minus_MinvA"] for r in rr], color=c, marker="o",
                  label=f"N={N}")
    x = np.logspace(-7, 0, 50)
    ax.loglog(x, x, color=INK2, ls="--", lw=1, label="εN")
    ax.set_xlabel("εN")
    ax.set_ylabel("ρ(I − M⁻¹A)")
    ax.set_title("BL (exact corner): ρ(I − M⁻¹A) ≈ εN", color=INK, fontsize=10)
    ax.legend(fontsize=8)
    fig.savefig(FIG / "fig4_spectra_2d.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
def tables(t1, t2, e1, ep, cmp, sp):
    out = ["# Tables (generated by scripts/report.py)\n"]
    Ns = t1["Ns"]
    out.append("## 1D Table 1: max-norm error of the upwind/Shishkin solution, problem (13)\n")
    out.append("Each cell: **paper** / ours (reference on the same-τ mesh with 64N intervals, the paper's stated method) / ours (512N reference).\n")
    out.append("| ε \\ N | " + " | ".join(map(str, Ns)) + " |")
    out.append("|" + "---|" * (len(Ns) + 1))
    for eps, pv in t1["paper"].items():
        o64 = t1["ours"]["64"][eps]
        o512 = t1["ours"].get("512", {}).get(eps, [np.nan] * len(Ns))
        out.append(f"| {float(eps):g} | " + " | ".join(
            f"**{a:.3e}** / {b:.3e} / {c:.3e}" for a, b, c in zip(pv, o64, o512)) + " |")

    out.append("\n## 1D Table 2: GMRES iterations with the boundary-layer preconditioner M of (9)\n")
    out.append("Stopping rule ‖R‖∞ ≤ C ‖U^E‖∞ N⁻¹ ln N, zero initial guess. The paper does not state C. Each cell: **paper** / ours for C = 1, 0.5, 0.25, 0.1.\n")
    out.append("| ε \\ N | " + " | ".join(map(str, t2["Ns"])) + " |")
    out.append("|" + "---|" * (len(t2["Ns"]) + 1))
    Cs = list(t2["ours"])
    for eps, pv in t2["paper"].items():
        cells = []
        for j, a in enumerate(pv):
            ours = "/".join(str(t2["ours"][C][eps][j]) for C in Cs)
            cells.append(f"**{a if a is not None else '–'}** / {ours}")
        out.append(f"| {float(eps):g} | " + " | ".join(cells) + " |")
    for C in Cs:
        diff = [abs(t2["ours"][C][e][j] - a) for e, pv in t2["paper"].items() for j, a in enumerate(pv) if a is not None]
        out.append(f"\nC = {C}: {sum(d == 0 for d in diff)}/{len(diff)} entries equal, max |difference| = {max(diff)}")

    out.append("\n\n## 1D eigenvalues of M⁻¹A vs. Theorem 6\n")
    out.append("| ε | N | λ_min | Thm 6 lower bound 1−8t | empirical band [1−4t, 1−t/2] | in band? | max Re λ | max |Im λ| | #λ=1 |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for r in e1["rows"]:
        inb = r["band"][0] <= r["lam_min"] <= r["band"][1]
        out.append(f"| {r['eps']:g} | {r['N']} | {r['lam_min']:.6f} | {r['thm6_lower']:.6f} | [{r['band'][0]:.6f}, {r['band'][1]:.6f}] | "
                   f"{'yes' if inb else 'no'} | {r['lam_max']:.6f} | {r['max_imag']:.1e} | {r['n_unit']} |")
    out.append(f"\nSame spectrum in multiprecision (ε = {ep['eps']}, N = {ep['N']}):\n")
    out.append("| digits | λ_min | max Re λ − 1 | max |Im λ| |")
    out.append("|---|---|---|---|")
    for r in ep["rows"]:
        out.append(f"| {r['digits']} | {r['lam_min']:.6f} | {r['lam_max'] - 1:.2e} | {r['max_imag']:.2e} |")

    g = _group(cmp)
    out.append("\n\n## 2D: errors and iterations of the boundary-layer preconditioner vs. the paper\n")
    out.append("Error cells: **paper (FGMRES iterate)** / ours direct solve / ours BL-FGMRES iterate. Iteration cells: **paper** / ours (corner LU) / ours (corner AIR-AMG).\n")
    for pn in ("A", "B"):
        Nc = [N for N in cmp["Ns"] if N in PAPER_NS_2D]
        out.append(f"\n### Problem {pn}\n")
        out.append("| ε \\ N | " + " | ".join(map(str, Nc)) + " |")
        out.append("|" + "---|" * (len(Nc) + 1))
        for eps in PAPER_ERR[pn]:
            cells = []
            for N in Nc:
                j = PAPER_NS_2D.index(N)
                d = g[(pn, eps, "direct (SuperLU)")].get(N, {})
                bl = g[(pn, eps, "BL, corner LU")].get(N, {})
                cells.append(f"**{PAPER_ERR[pn][eps][j]:.3e}** / {d.get('err', np.nan):.3e} / {bl.get('err', np.nan):.3e}")
            out.append(f"| {eps:g} | " + " | ".join(cells) + " |")
        out.append("")
        out.append("| ε \\ N (iterations) | " + " | ".join(map(str, Nc)) + " |")
        out.append("|" + "---|" * (len(Nc) + 1))
        for eps in PAPER_ITERS[pn]:
            cells = []
            for N in Nc:
                j = PAPER_NS_2D.index(N)
                a = g[(pn, eps, "BL, corner LU")].get(N, {}).get("iters", "–")
                b = g[(pn, eps, "BL, corner AMG")].get(N, {}).get("iters", "–")
                cells.append(f"**{PAPER_ITERS[pn][eps][j]}** / {a} / {b}")
            out.append(f"| {eps:g} | " + " | ".join(cells) + " |")

    out.append("\n\n## 2D solver comparison (FGMRES(50), ‖r‖₂ ≤ 10 N⁻¹ ln N, at most 500 iterations)\n")
    out.append("Cell: iterations (setup + solve seconds). † = not converged within the cap. Direct = SuperLU time.\n")
    methods = list(COLOR)
    for pn in ("A", "B"):
        for eps in sorted({r["eps"] for r in cmp["results"] if r["problem"] == pn}, reverse=True):
            out.append(f"\n### Problem {pn}, ε = {eps:g}\n")
            out.append("| method | " + " | ".join(f"N={N}" for N in cmp["Ns"]) + " |")
            out.append("|" + "---|" * (len(cmp["Ns"]) + 1))
            for m in methods:
                rr = g.get((pn, eps, m), {})
                cells = []
                for N in cmp["Ns"]:
                    r = rr.get(N)
                    if r is None:
                        cells.append("")
                    elif "failed" in r:
                        cells.append("breakdown")
                    elif m == "direct (SuperLU)":
                        cells.append(f"({r['solve']:.2f}s)")
                    else:
                        cells.append(f"{r['iters']}{'' if r['converged'] else '†'} ({r['setup'] + r['solve']:.2f}s)")
                out.append(f"| {m} | " + " | ".join(cells) + " |")

    out.append("\n\n## 2D spectral quantities (problem B, dense)\n")
    out.append("| N | ε | κ₂(A) | κ₂(D⁻¹A) | ρ(I − M⁻¹A) | εN² | ρ/(εN) |")
    out.append("|---|---|---|---|---|---|---|")
    for r in sp["rows"]:
        out.append(f"| {r['N']} | {r['eps']:g} | {r['cond_A']:.2e} | {r['cond_DA']:.2e} | {r['rho_I_minus_MinvA']:.2e} | {r['eps_N2']:.1e} | {r['rho_I_minus_MinvA'] / (r['eps'] * r['N']):.2f} |")
    (RES / "tables.md").write_text("\n".join(out) + "\n")


def main():
    FIG.mkdir(exist_ok=True)
    t1, t2, e1, ep, cmp, sp = (load(n) for n in ["t1_errors_1d", "t2_iters_1d", "e1_eig_1d",
                                                  "e1_eig_1d_precision", "e2_solvers_2d", "e3_spectra_2d"])
    fig_eig1d(e1)
    fig_iters(cmp)
    fig_time(cmp)
    fig_spectra(sp)
    tables(t1, t2, e1, ep, cmp, sp)
    print("wrote figures/ and results/tables.md")


if __name__ == "__main__":
    main()
