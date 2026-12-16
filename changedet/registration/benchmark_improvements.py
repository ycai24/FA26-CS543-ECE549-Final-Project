"""Compare fixed baselines, fallback, and ECC on the same dataset.

Example:
    python -m changedet.registration.benchmark_improvements --dataset synth \
        --data data/synth/smoke --out results/registration_smoke

This runner preserves the original three-method experiments. It writes a normal
change-detection evaluation folder per method plus one registration summary CSV.
Use independent development/test data before claiming an improvement.
"""

import argparse
import csv
from pathlib import Path

import cv2

from ..datasets import open_dataset
from ..evaluate import evaluate, write_results
from ._methods import ALL_METHODS


def run(data, out, dataset="synth", sets=None, limit=None, change=None):
    samples = open_dataset(dataset, data, sets, limit)
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.mkdir(parents=True)
    comparison = []
    old_threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for name, method in ALL_METHODS.items():
            # Each method sees the same sample ordering and initial RNG seed.
            cv2.setRNGSeed(0)
            spec = f"{method.__module__}:{method.__name__}"
            print(f"Running {name}...", flush=True)
            rows, summary, curves = evaluate(samples, register=spec, change=change)
            config = dict(dataset=dataset, data=str(data), sets=sets, limit=limit,
                          register=spec, change=change, opencv=cv2.__version__,
                          rng_seed=0, threads=1)
            write_results(out / name, rows, summary, curves, config)
            for group, values in summary.items():
                stats = values.get("registration", {})
                subset = [r for r in rows if r["group"] == group]
                comparison.append(dict(
                    method=name, group=group, **stats,
                    fallback_count=sum(r.get("reg_fallback_reason", "ok") != "ok" for r in subset),
                    ecc_accepted=sum(bool(r.get("reg_ecc_accepted", False)) for r in subset),
                ))
    finally:
        cv2.setNumThreads(old_threads)
    fields = list(dict.fromkeys(k for row in comparison for k in row))
    with (out / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparison)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synth", "hpatches"], default="synth")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sets", help="Comma-separated synthetic patterns, or i/v for HPatches")
    parser.add_argument("--limit", type=int, help="Pairs per synthetic set or HPatches sequences")
    parser.add_argument("--change", help="Optional absdiff or module:function for end-to-end scoring")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    sets = args.sets.split(",") if args.sets else None
    run(args.data, args.out, args.dataset, sets, args.limit, args.change)


if __name__ == "__main__":
    main()
