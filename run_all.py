"""Batch-run all dataset × model combinations.

Usage:
    python run_all.py                          # run all 76 combinations sequentially
    python run_all.py --dataset cifar10        # all models on cifar10 only
    python run_all.py --model resnet18         # all datasets on resnet18 only
    python run_all.py --parallel 2             # run 2 experiments in parallel (multi-GPU)
    python run_all.py --epochs 100             # fewer epochs for quick sweep
    python run_all.py --dry-run                # print what would run without executing
"""

import os
import sys
import json
import time
import argparse
import subprocess
import csv
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

DATASETS = ["cifar10", "cifar100", "mnist", "fashionmnist"]

MODELS = [
    "resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
    "vgg11", "vgg13", "vgg16", "vgg19",
    "shufflenet_v2_x0_5", "shufflenet_v2_x1_0", "shufflenet_v2_x1_5", "shufflenet_v2_x2_0",
    "mobilenet_v2",
    "mobilenet_v3_small", "mobilenet_v3_large",
]

RESULTS_FILE = "results.csv"


def build_cmd(dataset: str, model: str, args) -> list[str]:
    """Build the train.py command line for a single run."""
    cmd = [
        sys.executable, "train.py",
        "--dataset", dataset,
        "--model", model,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--image-size", str(args.image_size),
        "--save-dir", os.path.join("checkpoints", f"{dataset}_{model}"),
        "--log-dir", os.path.join("logs", f"{dataset}_{model}"),
        "--gpu", str(args.gpu),
        "--seed", str(args.seed),
    ]
    if args.scheduler:
        cmd += ["--scheduler", args.scheduler]
    if args.pretrained:
        cmd.append("--pretrained")
    return cmd


def run_one(dataset: str, model: str, args) -> dict:
    """Run a single training and return result dict."""
    cmd = build_cmd(dataset, model, args)
    name = f"{dataset}/{model}"
    start = time.time()

    print(f"\n{'=' * 70}")
    print(f"[{name}] START  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[{name}] CMD: {' '.join(cmd)}")
    print(f"{'=' * 70}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        elapsed = time.time() - start
        success = result.returncode == 0

        # Parse best accuracy from output
        best_acc = 0.0
        for line in result.stdout.splitlines():
            if "Best test accuracy" in line:
                try:
                    best_acc = float(line.strip().split(":")[-1].replace("%", "").strip())
                except ValueError:
                    pass

        record = {
            "dataset": dataset,
            "model": model,
            "success": success,
            "best_acc": best_acc,
            "time_sec": round(elapsed, 1),
            "returncode": result.returncode,
            "timestamp": datetime.now().isoformat(),
        }

        status = f"BEST={best_acc:.2f}%" if success else f"FAIL(rc={result.returncode})"
        print(f"[{name}] {status}  ({elapsed:.0f}s)")

        if not success:
            print(f"[{name}] STDERR:\n{result.stderr[-500:]}")

    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        record = {
            "dataset": dataset, "model": model,
            "success": False, "best_acc": 0.0,
            "time_sec": round(elapsed, 1),
            "returncode": -1,
            "timestamp": datetime.now().isoformat(),
        }
        print(f"[{name}] TIMEOUT ({elapsed:.0f}s)")

    return record


def append_csv(record: dict):
    """Append a result record to CSV, creating it with header if needed."""
    write_header = not os.path.exists(RESULTS_FILE)
    with open(RESULTS_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=record.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(record)


def run_sequential(combinations, args):
    """Run combinations one at a time."""
    print(f"Running {len(combinations)} experiments sequentially.\n")
    for dataset, model in combinations:
        record = run_one(dataset, model, args)
        append_csv(record)


def run_parallel(combinations, args):
    """Run combinations in parallel across GPUs (round-robin GPU assignment)."""
    n = len(combinations)
    n_workers = min(args.parallel, n)
    print(f"Running {n} experiments with {n_workers} workers.\n")

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {}
        gpus_per_worker = max(1, args.parallel_gpus // n_workers)

        for i, (dataset, model) in enumerate(combinations):
            # Round-robin GPU assignment across workers
            gpu_id = (i % max(1, args.parallel_gpus))
            import copy
            worker_args = copy.copy(args)
            worker_args.gpu = gpu_id
            fut = executor.submit(run_one, dataset, model, worker_args)
            futures[fut] = (dataset, model)

        for fut in as_completed(futures):
            record = fut.result()
            append_csv(record)
            dataset, model = futures[fut]
            print(f"[progress] {sum(1 for f in futures if f.done())}/{n} done")


def main():
    parser = argparse.ArgumentParser(description="Batch run all dataset-model combinations.")
    # Filter which to run
    parser.add_argument("--dataset", nargs="+", choices=DATASETS,
                        help="Datasets to run (default: all)")
    parser.add_argument("--model", nargs="+", choices=MODELS,
                        help="Models to run (default: all)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip combinations that already have a best.pth checkpoint.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print planned runs without executing.")
    # Parallel
    parser.add_argument("--parallel", type=int, default=1,
                        help="Number of parallel workers (default: 1 = sequential)")
    parser.add_argument("--parallel-gpus", type=int, default=1,
                        help="Number of GPUs available (round-robin assignment)")
    # Passed through to train.py
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--scheduler", type=str, default="cosine")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=86400,
                        help="Timeout per experiment in seconds (default: 24h)")
    args = parser.parse_args()

    datasets = args.dataset if args.dataset else DATASETS
    models = args.model if args.model else MODELS

    combinations = []
    skipped = 0
    for ds in datasets:
        for mdl in models:
            if args.skip_existing:
                best_path = os.path.join("checkpoints", f"{ds}_{mdl}", "best.pth")
                if os.path.exists(best_path):
                    skipped += 1
                    continue
            combinations.append((ds, mdl))

    if args.dry_run:
        print(f"Planned runs ({len(combinations)} total, {skipped} skipped):")
        for ds, mdl in combinations:
            print(f"  {ds:15s} + {mdl}")
        return

    if skipped:
        print(f"Skipped {skipped} completed runs (--skip-existing).")
    print(f"Total experiments: {len(combinations)}")
    print(f"Datasets: {datasets}")
    print(f"Models: {models}\n")

    if args.parallel > 1:
        run_parallel(combinations, args)
    else:
        run_sequential(combinations, args)

    # Summary
    print(f"\n{'=' * 70}")
    print("All experiments complete.")
    if os.path.exists(RESULTS_FILE):
        print(f"Results saved to {RESULTS_FILE}")
        with open(RESULTS_FILE, "r") as f:
            lines = f.readlines()
            print(f"  {len(lines) - 1} records")


if __name__ == "__main__":
    main()
