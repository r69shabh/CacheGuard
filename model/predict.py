"""
Real-time prediction loop for CacheGuard.

Maintains a sliding window buffer per process, runs inference when the window
fills, and prints ALERT messages when attack confidence exceeds the threshold.

Usage:
  python -m model.predict --mode simulated --interval 10 --duration 60
  python -m model.predict --mode real --pid <PID>
"""

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.architecture import CacheGuard
import yaml

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["benign", "flush_reload", "prime_probe", "flush_flush",
               "spectre_v1", "spectre_v2", "meltdown"]

WINDOW_SIZE   = 50
ALERT_THRESH  = 0.85  # confidence threshold for raising an alert


def load_model_and_scaler(models_dir: Path, processed_dir: Path):
    with open(ROOT / "model" / "hyperparams.yaml") as f:
        cfg = yaml.safe_load(f)

    model = CacheGuard(
        input_channels=cfg["model"]["input_channels"],
        num_classes=cfg["model"]["num_classes"],
        window_size=cfg["model"]["window_size"],
        cnn_filters=cfg["model"]["cnn_filters"],
        lstm_hidden=cfg["model"]["lstm_hidden"],
        lstm_layers=cfg["model"]["lstm_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(DEVICE)

    ckpt = models_dir / "final_model.pth"
    if not ckpt.exists():
        ckpt = models_dir / "stage1_best.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"No trained model found in {models_dir}. Run train.py first.")

    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.eval()

    scaler_mean  = np.load(processed_dir / "scaler_mean.npy")
    scaler_scale = np.load(processed_dir / "scaler_scale.npy")

    return model, scaler_mean, scaler_scale


@torch.no_grad()
def infer(model, window: np.ndarray, scaler_mean, scaler_scale) -> tuple:
    """window: [50, 8] → (class_name, confidence)"""
    X_norm = (window - scaler_mean) / scaler_scale
    X_t = torch.tensor(X_norm[None], dtype=torch.float32).to(DEVICE)
    logits = model(X_t)
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    pred_idx = int(probs.argmax())
    return CLASS_NAMES[pred_idx], float(probs[pred_idx])


def format_alert(ts: float, pid: int, label: str, conf: float) -> str:
    if label == "benign":
        status = "✅ benign"
        color = ""
    else:
        status = f"🚨 ATTACK: {label.upper()}"
        color = "\033[91m"  # red
    reset = "\033[0m" if color else ""
    return f"{color}[{ts:8.2f}s] PID={pid:6d} | {status:<30} | conf={conf:.3f}{reset}"


def run_simulated(model, scaler_mean, scaler_scale, interval_ms: int, duration_s: int, attack_demo: str):
    from data_collector.hpc_reader_simulated import read_hpc_simulated, PROFILES

    profile_map = {
        "benign":       "benign_gcc",
        "flush_reload": "flush_reload",
        "prime_probe":  "prime_probe",
        "flush_flush":  "flush_flush",
        "spectre_v1":   "spectre_v1",
        "spectre_v2":   "spectre_v2",
        "meltdown":     "meltdown",
    }
    profile = profile_map.get(attack_demo, "benign_gcc")
    pid = 99999  # fake PID for demo

    buf = deque(maxlen=WINDOW_SIZE)
    n_samples = int(duration_s * 1000 / interval_ms)
    step_s = interval_ms / 1000.0

    print(f"[predict] Simulated mode | profile={profile} | {n_samples} samples")
    print(f"{'Time':>8} {'PID':>6} | {'Prediction':<30} | Confidence")
    print("-" * 70)

    for i in range(n_samples):
        sample = read_hpc_simulated(profile=profile, num_samples=1)[0]
        row = np.array([sample[k] for k in
                        ["llc_misses", "llc_refs", "l1_misses", "branch_misses",
                         "instructions", "cycles", "tlb_misses", "cache_refs"]])
        buf.append(row)

        if len(buf) == WINDOW_SIZE:
            window = np.array(buf)
            label, conf = infer(model, window, scaler_mean, scaler_scale)
            ts = i * step_s
            print(format_alert(ts, pid, label, conf))
            buf.clear()  # non-overlapping windows for demo clarity

        time.sleep(step_s)


def run_real(model, scaler_mean, scaler_scale, pid: int, interval_ms: int, duration_s: int):
    from data_collector.hpc_reader import read_hpc

    buf = deque(maxlen=WINDOW_SIZE)
    n_samples = int(duration_s * 1000 / interval_ms)
    step_s = interval_ms / 1000.0

    print(f"[predict] Real mode | PID={pid} | {n_samples} samples")
    print(f"{'Time':>8} {'PID':>6} | {'Prediction':<30} | Confidence")
    print("-" * 70)

    for i in range(n_samples):
        sample = read_hpc(pid, interval_ms)
        row = np.array([sample[k] for k in
                        ["llc_misses", "llc_refs", "l1_misses", "branch_misses",
                         "instructions", "cycles", "tlb_misses", "cache_refs"]])
        buf.append(row)

        if len(buf) == WINDOW_SIZE:
            window = np.array(buf)
            label, conf = infer(model, window, scaler_mean, scaler_scale)
            ts = i * step_s
            alert = format_alert(ts, pid, label, conf)
            if label != "benign" and conf >= ALERT_THRESH:
                print(alert)
            else:
                print(alert)
            buf.clear()

        time.sleep(step_s)


def main():
    parser = argparse.ArgumentParser(description="CacheGuard real-time predictor")
    parser.add_argument("--mode", choices=["real", "simulated"], default="simulated")
    parser.add_argument("--pid", type=int, default=None)
    parser.add_argument("--interval", type=int, default=10, help="Sampling interval (ms)")
    parser.add_argument("--duration", type=int, default=30, help="Duration (seconds)")
    parser.add_argument("--attack-demo", default="benign",
                        choices=["benign", "flush_reload", "prime_probe", "flush_flush",
                                 "spectre_v1", "spectre_v2", "meltdown"],
                        help="Simulated attack profile to demo")
    args = parser.parse_args()

    models_dir    = ROOT / "model" / "saved_models"
    processed_dir = ROOT / "dataset" / "processed"

    if not (processed_dir / "scaler_mean.npy").exists():
        print("ERROR: Scaler not found. Run dataset/generate_dataset.py first.")
        sys.exit(1)

    model, scaler_mean, scaler_scale = load_model_and_scaler(models_dir, processed_dir)
    print(f"Model loaded. Device: {DEVICE}")

    if args.mode == "real":
        if args.pid is None:
            parser.error("--pid required in real mode")
        run_real(model, scaler_mean, scaler_scale, args.pid, args.interval, args.duration)
    else:
        run_simulated(model, scaler_mean, scaler_scale, args.interval, args.duration, args.attack_demo)


if __name__ == "__main__":
    main()
