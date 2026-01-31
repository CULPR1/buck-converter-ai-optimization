#!/usr/bin/env python3
"""Run the GA / PSO optimisation of the Type-III compensator ("training").

Examples
--------
    python train.py                       # GA + PSO, 3 runs each, paper settings
    python train.py --algo pso --runs 5   # PSO only
    python train.py --quick               # smoke test (small population)
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from buckopt.config import OptimConfig, PARAM_NAMES
from buckopt.fitness import Fitness
from buckopt.optimizers import genetic_algorithm, particle_swarm

ALGOS = {"ga": genetic_algorithm, "pso": particle_swarm}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["ga", "pso", "both"], default="both")
    ap.add_argument("--runs", type=int, default=3, help="independent runs per algorithm (best is kept)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--stall", type=int, default=3, help="stop after N iterations without improvement")
    ap.add_argument("--max-gen", type=int, default=200)
    ap.add_argument("--quick", action="store_true", help="tiny population / few generations")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    if args.quick:
        args.pop, args.max_gen, args.runs = 20, 8, 1
    cfg = OptimConfig(pop_size=args.pop, stall_generations=args.stall, max_generations=args.max_gen)
    os.makedirs(args.out, exist_ok=True)
    fitness = Fitness()
    algos = ["ga", "pso"] if args.algo == "both" else [args.algo]

    for name in algos:
        runs = []
        for r in range(args.runs):
            seed = args.seed + r
            print(f"\n=== {name.upper()} run {r + 1}/{args.runs} (seed {seed}) ===")
            t0 = time.time()
            res = ALGOS[name](fitness, cfg, seed=seed)
            res["time_s"] = time.time() - t0
            print(f"-> F = {res['F']:.4e} in {len(res['history'])} iterations, {res['time_s']:.1f}s")
            runs.append(res)
            with open(os.path.join(args.out, f"{name}_run{r}_history.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(res["history"][0]))
                w.writeheader()
                w.writerows(res["history"])
        best = min(runs, key=lambda d: d["F"])
        summary = dict(
            algorithm=name.upper(),
            best_fitness=best["F"],
            best_seed=best["seed"],
            components={k: float(v) for k, v in zip(PARAM_NAMES, best["x"])},
            runs=[dict(seed=d["seed"], F=d["F"], iterations=len(d["history"]), time_s=d["time_s"]) for d in runs],
            config=vars(cfg) | {"inertia_range": list(cfg.inertia_range)},
        )
        with open(os.path.join(args.out, f"{name}_best.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"\nBest {name.upper()} controller (F = {best['F']:.4e}):")
        for k, v in summary["components"].items():
            print(f"  {k} = {v:.4g}")
    print(f"\nSaved results to {args.out}/ — run `python evaluate.py` for plots and metrics.")


if __name__ == "__main__":
    main()
