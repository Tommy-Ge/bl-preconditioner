"""Run all experiments and write results/*.json.  Usage: python scripts/run_all.py [--quick]"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from blp import experiments as ex

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def dump(name: str, obj) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes, for a smoke test")
    args = ap.parse_args()

    if args.quick:
        cfg = dict(t1=dict(Ns=(128, 256), refines=(64,)), t2=dict(Ns=(128, 256), Cs=(0.25,)),
                   e1=dict(epss=(1e-4,), Ns=(128,)), ep=dict(digits=(30,)),
                   cmp=dict(Ns=(64, 128), all_upto=128, maxiter=100), sp=dict(Ns=(16,), epss=(1e-4, 1e-6)))
    else:
        cfg = dict(t1={}, t2={}, e1={}, ep={}, cmp={}, sp={})

    t0 = time.time()
    steps = [
        ("t1_errors_1d", ex.table1, cfg["t1"]),
        ("t2_iters_1d", ex.table2, cfg["t2"]),
        ("e1_eig_1d", ex.eig1d, cfg["e1"]),
        ("e1_eig_1d_precision", ex.eig1d_precision, cfg["ep"]),
        ("e2_solvers_2d", ex.solver_comparison, cfg["cmp"]),
        ("e3_spectra_2d", ex.spectra2d, cfg["sp"]),
    ]
    for name, fn, kw in steps:
        t = time.time()
        dump(name, fn(**kw))
        print(f"{name}: {time.time() - t:.1f}s", flush=True)
    dump("meta", {"quick": args.quick, "python": platform.python_version(),
                  "machine": platform.machine(), "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
