"""
Main HPC collection loop.

Usage:
  python -m data_collector.collector \\
    --mode simulated \\
    --label benign \\
    --duration 60 \\
    --interval 10 \\
    --output dataset/raw/trace.csv
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

VALID_LABELS = [
    "benign", "flush_reload", "prime_probe",
    "flush_flush", "spectre_v1", "spectre_v2", "meltdown",
]

SIMULATED_PROFILE_MAP = {
    "benign":       ["benign_gcc", "benign_mcf", "benign_lbm"],
    "flush_reload": ["flush_reload"],
    "prime_probe":  ["prime_probe"],
    "flush_flush":  ["flush_flush"],
    "spectre_v1":   ["spectre_v1"],
    "spectre_v2":   ["spectre_v2"],
    "meltdown":     ["meltdown"],
}

COUNTER_NAMES = [
    "llc_misses", "llc_refs", "l1_misses",
    "branch_misses", "instructions", "cycles",
    "tlb_misses", "cache_refs",
]


def collect_simulated(label: str, duration_s: int, interval_ms: int) -> list:
    from data_collector.hpc_reader_simulated import read_hpc_simulated
    import random

    profiles = SIMULATED_PROFILE_MAP.get(label, ["benign_gcc"])
    num_samples = int(duration_s * 1000 / interval_ms)
    samples = []
    for i in range(num_samples):
        profile = random.choice(profiles)
        sample = read_hpc_simulated(profile=profile, num_samples=1)[0]
        sample["timestamp"] = i * interval_ms / 1000.0
        sample["label"] = label
        samples.append(sample)
    return samples


def collect_real(pid: int, label: str, duration_s: int, interval_ms: int) -> list:
    from data_collector.hpc_reader import read_hpc_continuous

    raw = read_hpc_continuous(pid, interval_ms, duration_s)
    samples = []
    for i, row in enumerate(raw):
        row["timestamp"] = i * interval_ms / 1000.0
        row["label"] = label
        samples.append(row)
    return samples


def save_csv(samples: list, output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["timestamp"] + COUNTER_NAMES + ["label"]
    write_header = not os.path.exists(output_path)
    with open(output_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(samples)
    print(f"Saved {len(samples)} samples → {output_path}")


def main():
    parser = argparse.ArgumentParser(description="CacheGuard — HPC Collector")
    parser.add_argument("--mode", choices=["real", "simulated"], default="simulated")
    parser.add_argument("--label", choices=VALID_LABELS, default="benign")
    parser.add_argument("--pid", type=int, default=None, help="Target PID (real mode only)")
    parser.add_argument("--duration", type=int, default=60, help="Collection duration (seconds)")
    parser.add_argument("--interval", type=int, default=10, help="Sampling interval (ms)")
    parser.add_argument("--output", default="dataset/raw/trace.csv")
    args = parser.parse_args()

    print(f"[collector] mode={args.mode} label={args.label} duration={args.duration}s interval={args.interval}ms")

    if args.mode == "real":
        if args.pid is None:
            parser.error("--pid required in real mode")
        samples = collect_real(args.pid, args.label, args.duration, args.interval)
    else:
        samples = collect_simulated(args.label, args.duration, args.interval)

    save_csv(samples, args.output)


if __name__ == "__main__":
    main()
