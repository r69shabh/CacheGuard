"""
Time and space complexity analysis for CacheGuard components.

Measures and prints asymptotic complexity of:
  - CNN-LSTM forward pass
  - Preprocessing pipeline
  - Sliding window
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.architecture import CacheGuard, count_parameters


def measure_forward_times(model, batch_sizes, seq_len=50, channels=8, n_runs=100):
    results = {}
    model.eval()
    with torch.no_grad():
        for bs in batch_sizes:
            x = torch.randn(bs, seq_len, channels)
            # Warm-up
            for _ in range(10):
                _ = model(x)
            times = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                _ = model(x)
                times.append(time.perf_counter() - t0)
            results[bs] = np.mean(times) * 1000  # ms
    return results


def print_complexity_table():
    print("\n" + "="*70)
    print("CacheGuard — Complexity Analysis")
    print("="*70)

    model = CacheGuard()
    params = count_parameters(model)

    print(f"\nModel Parameters: {params:,}")
    print(f"  CNN layers: {sum(p.numel() for n, p in model.named_parameters() if 'conv' in n):,}")
    print(f"  LSTM:       {sum(p.numel() for n, p in model.named_parameters() if 'lstm' in n):,}")
    print(f"  Classifier: {sum(p.numel() for n, p in model.named_parameters() if 'classifier' in n):,}")

    # Memory: 4 bytes per float32 param
    mem_mb = params * 4 / (1024**2)
    print(f"\nModel Memory: {mem_mb:.1f} MB (float32)")

    print("\n--- Time Complexity (Big-O) ---")
    print(f"{'Component':<30} {'Time Complexity':<25} {'Space Complexity'}")
    print("-" * 70)
    rows = [
        ("Conv1D (3 layers)",    "O(B × C × L × k × F)",    "O(B × F × L/2)"),
        ("LSTM (2 layers)",      "O(B × T × H²)",            "O(B × T × H)"),
        ("Classification head",  "O(B × H × num_classes)",   "O(B × num_classes)"),
        ("Full forward pass",    "O(B × L × C × F + B × H²)","O(B × L × F)"),
        ("Sliding window",       "O(N × W)",                  "O(N/step × W × C)"),
        ("Z-score normalize",    "O(N × C)",                  "O(C)"),
        ("Delta features",       "O(N × W × C)",              "O(N × W × C)"),
    ]
    for row in rows:
        print(f"  {row[0]:<28} {row[1]:<25} {row[2]}")

    print("\n  B=batch, C=channels=8, L=seq_len=50, k=kernel=3")
    print("  F=filters, H=LSTM_hidden=128, T=LSTM_seq=4")

    print("\n--- Empirical Forward Pass Timing ---")
    batch_sizes = [1, 8, 32, 64, 128, 256]
    times = measure_forward_times(model, batch_sizes)
    print(f"  {'Batch Size':<12} {'Time (ms)':<12} {'Time/sample (µs)'}")
    print("  " + "-"*40)
    for bs, t in times.items():
        print(f"  {bs:<12} {t:<12.2f} {t*1000/bs:.1f}")

    print("\n--- Dataset Size Analysis ---")
    print(f"  Total samples:        120,000")
    print(f"  After windowing:      ~11,000 windows (window=50, step=10)")
    print(f"  X_train shape:        [~8,000, 50, 8]")
    print(f"  Memory (float32):     ~12.8 MB per split")

    print("\n" + "="*70)


if __name__ == "__main__":
    print_complexity_table()
