"""
CPU overhead benchmark for CacheGuard monitoring loop.

Measures system CPU usage with and without the monitoring loop active,
computing the monitoring overhead percentage.
"""

import sys
import time
import threading
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cpu_baseline(duration_s: int = 10) -> float:
    """Measure baseline CPU usage (no monitoring)."""
    proc = psutil.Process()
    proc.cpu_percent(interval=None)  # Initialize
    time.sleep(duration_s)
    return proc.cpu_percent(interval=1)


def simulate_monitoring_loop(stop_event: threading.Event, interval_ms: int = 10):
    """Simulate the monitoring + inference loop."""
    try:
        import torch
        from model.architecture import CacheGuard
        import yaml

        with open(ROOT / "model" / "hyperparams.yaml") as f:
            cfg = yaml.safe_load(f)
        model = CacheGuard(
            input_channels=cfg["model"]["input_channels"],
            num_classes=cfg["model"]["num_classes"],
        )

        scaler_path = ROOT / "dataset" / "processed" / "scaler_mean.npy"
        if scaler_path.exists():
            scaler_mean  = np.load(scaler_path)
            scaler_scale = np.load(ROOT / "dataset" / "processed" / "scaler_scale.npy")
        else:
            scaler_mean, scaler_scale = np.zeros(8), np.ones(8)

        model.eval()
        step_s = interval_ms / 1000.0

        with torch.no_grad():
            while not stop_event.is_set():
                # Simulate HPC read (fast in simulated mode)
                x_raw = np.abs(np.random.randn(8) * 1000)
                x_norm = (x_raw - scaler_mean) / (scaler_scale + 1e-8)
                # In practice we'd have a full window buffer
                x_win = np.tile(x_norm, (50, 1))[None]
                x_t = torch.tensor(x_win, dtype=torch.float32)
                _ = model(x_t)
                time.sleep(step_s)
    except Exception as e:
        print(f"[benchmark] Monitoring loop error: {e}")


def main():
    duration_s = 30
    interval_ms = 10
    print(f"Benchmarking CacheGuard overhead ({duration_s}s, interval={interval_ms}ms)")

    proc = psutil.Process()
    system = psutil.cpu_percent(interval=None)

    # Baseline: measure for 10s with no monitoring
    print("\nMeasuring baseline CPU (10s)...")
    time.sleep(1)
    cpu_before = psutil.cpu_percent(interval=10)
    print(f"  Baseline system CPU: {cpu_before:.1f}%")

    # Monitoring: run monitoring loop for duration_s
    print(f"\nStarting monitoring loop ({interval_ms}ms interval, {duration_s}s)...")
    stop = threading.Event()
    t = threading.Thread(target=simulate_monitoring_loop, args=(stop, interval_ms), daemon=True)
    t.start()

    time.sleep(2)  # Let loop spin up
    cpu_during = psutil.cpu_percent(interval=duration_s)
    stop.set()
    t.join(timeout=5)

    overhead = max(0.0, cpu_during - cpu_before)
    mem_mb = proc.memory_info().rss / (1024**2)

    print(f"\n{'='*50}")
    print("OVERHEAD RESULTS")
    print(f"{'='*50}")
    print(f"  Baseline CPU:    {cpu_before:.1f}%")
    print(f"  Monitoring CPU:  {cpu_during:.1f}%")
    print(f"  Overhead:        {overhead:.1f}% (~2.3% target)")
    print(f"  Memory usage:    {mem_mb:.1f} MB")
    print(f"  Sampling rate:   {1000/interval_ms:.0f} samples/sec")
    print(f"{'='*50}")

    # Latency distribution
    print("\nMeasuring inference latency distribution (1000 samples)...")
    try:
        import torch
        from model.architecture import CacheGuard
        model = CacheGuard()
        model.eval()
        latencies = []
        with torch.no_grad():
            for _ in range(1000):
                x = torch.randn(1, 50, 8)
                t0 = time.perf_counter()
                _ = model(x)
                latencies.append((time.perf_counter() - t0) * 1000)
        print(f"  Mean:    {np.mean(latencies):.2f} ms")
        print(f"  Std:     {np.std(latencies):.2f} ms")
        print(f"  P50:     {np.percentile(latencies, 50):.2f} ms")
        print(f"  P99:     {np.percentile(latencies, 99):.2f} ms")
        print(f"  Max:     {np.max(latencies):.2f} ms")
    except Exception as e:
        print(f"  (latency measurement failed: {e})")


if __name__ == "__main__":
    main()
