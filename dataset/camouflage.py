"""
CacheGuard Camouflage Data Generator — FIXED

Audit fixes applied:
  - Imports PROFILES from generate_synthetic_dataset (single source of truth)
  - Uses seed=12345 (different from training seed=42) to ensure different data
  - Labels are 7-class integers {0..6}, NOT binary — compatible with 7-class loss
  - Output in dataset/camouflage/ (not dataset/processed/) as raw windows
    (normalization is applied at training / evaluation time with training scaler)
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.generate_synthetic_dataset import PROFILES, generate_ar1_series  # noqa: E402

WINDOW_SIZE      = 50
HOST_PROFILE     = "benign_gcc"
ATTACK_PROFILE   = "flush_reload"
ATTACK_LABEL     = 1   # 7-class label for flush_reload
BENIGN_LABEL     = 0

INJECTION_PROBS  = [1/100, 1/500, 1/1000, 1/5000, 1/10000]


def generate_camouflage_dataset(
    host_profile:    str   = HOST_PROFILE,
    attack_profile:  str   = ATTACK_PROFILE,
    attack_label:    int   = ATTACK_LABEL,
    injection_probs: list  = INJECTION_PROBS,
    n_samples:       int   = 20_000,
    seed:            int   = 12345,       # MUST differ from training seed (42)
    output_dir:      str   = "dataset/camouflage",
):
    """
    Generate camouflaged traces: benign host with attack samples injected at
    varying probabilities. Windows are saved unnormalized — apply training
    scaler before feeding to model (train.py Stage 2, evaluate.py).
    """
    assert seed != 42, "Camouflage seed must differ from training seed=42 to avoid data leakage"

    rng = np.random.default_rng(seed)
    out = ROOT / output_dir
    out.mkdir(parents=True, exist_ok=True)

    print(f"Camouflage: host={host_profile}, attack={attack_profile}, n_samples={n_samples:,}")
    print(f"Seed: {seed}  (training seed=42 — different, so no overlap)\n")

    for prob in injection_probs:
        prob_str = f"1_{int(round(1 / prob))}"

        # Fresh data per injection rate (no re-use of training data)
        host_data   = generate_ar1_series(host_profile,   n_samples, rng, contamination_rate=0.0)
        attack_data = generate_ar1_series(attack_profile, n_samples, rng, contamination_rate=0.0)

        # Inject attack samples at specified probability
        attack_mask = rng.random(n_samples) < prob
        camo_flat   = host_data.copy()
        camo_flat[attack_mask] = attack_data[attack_mask]

        # Window-level labeling: window is "attack" if it contains ≥1 attack sample
        n_wins  = n_samples // WINDOW_SIZE
        X_wins  = camo_flat[:n_wins * WINDOW_SIZE].reshape(n_wins, WINDOW_SIZE, -1).astype(np.float32)
        m_wins  = attack_mask[:n_wins * WINDOW_SIZE].reshape(n_wins, WINDOW_SIZE)
        y_wins  = np.where(m_wins.any(axis=1), attack_label, BENIGN_LABEL).astype(np.int64)

        n_atk = int((y_wins == attack_label).sum())
        n_ben = int((y_wins == BENIGN_LABEL).sum())

        np.save(out / f"X_camo_{prob_str}.npy", X_wins)
        np.save(out / f"y_camo_{prob_str}.npy", y_wins)

        print(f"  p=1/{int(round(1/prob)):6d}: {n_wins} windows | "
              f"attack={n_atk} ({100*n_atk/n_wins:.1f}%) | "
              f"benign={n_ben} ({100*n_ben/n_wins:.1f}%)")

    print(f"\nCamouflage data saved to {out}")
    print("NOTE: Windows are raw (unnormalized). Apply training scaler before use.")


if __name__ == "__main__":
    generate_camouflage_dataset()
