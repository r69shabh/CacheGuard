"""
CacheGuard Preprocessing Pipeline — FIXED

Audit fixes applied:
  1. Time-forward split per class FIRST (no temporal leakage)
  2. StandardScaler fit on TRAINING set only (no data leakage)
  3. Windowing done AFTER split and normalization (no cross-split windows)

Pipeline:
  X_raw.npy → per-class chronological split → fit scaler on train →
  normalize all splits → non-overlapping windows → save
"""

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WINDOW_SIZE = 50
N_CHANNELS  = 8
N_CLASSES   = 7
SEED        = 42


def _time_forward_split(X_cls: np.ndarray, ratios=(0.70, 0.15, 0.15)):
    """Split time series chronologically — never shuffles."""
    n       = len(X_cls)
    tr_end  = int(n * ratios[0])
    va_end  = int(n * (ratios[0] + ratios[1]))
    return X_cls[:tr_end], X_cls[tr_end:va_end], X_cls[va_end:]


def _create_windows(X_flat: np.ndarray, window_size: int = WINDOW_SIZE) -> np.ndarray:
    """Non-overlapping windows from flat data. Returns shape [n_windows, W, C]."""
    n_win = len(X_flat) // window_size
    if n_win == 0:
        return np.empty((0, window_size, X_flat.shape[1]), dtype=np.float32)
    return X_flat[:n_win * window_size].reshape(n_win, window_size, X_flat.shape[1]).astype(np.float32)


def preprocess(raw_dir: str = "dataset/raw", out_dir: str = "dataset/processed", seed: int = SEED):
    raw_path = ROOT / raw_dir
    out_path = ROOT / out_dir
    out_path.mkdir(parents=True, exist_ok=True)

    X_raw = np.load(raw_path / "X_raw.npy")
    y_raw = np.load(raw_path / "y_raw.npy")
    print(f"Loaded: X={X_raw.shape}, y={y_raw.shape}")
    assert X_raw.shape[1] == N_CHANNELS, f"Expected {N_CHANNELS} channels, got {X_raw.shape[1]}"

    # ── STEP 1: Time-forward split per class ─────────────────────────────────
    # Each class is split chronologically so first 70% → train, etc.
    # This prevents temporal leakage (no adjacent windows across splits).
    tr_X, tr_y = [], []
    va_X, va_y = [], []
    te_X, te_y = [], []

    for cls in range(N_CLASSES):
        mask  = y_raw == cls
        X_cls = X_raw[mask]
        x_tr, x_va, x_te = _time_forward_split(X_cls)
        tr_X.append(x_tr);  tr_y.append(np.full(len(x_tr), cls))
        va_X.append(x_va);  va_y.append(np.full(len(x_va), cls))
        te_X.append(x_te);  te_y.append(np.full(len(x_te), cls))

    X_tr_flat = np.vstack(tr_X);  y_tr_flat = np.concatenate(tr_y)
    X_va_flat = np.vstack(va_X);  y_va_flat = np.concatenate(va_y)
    X_te_flat = np.vstack(te_X);  y_te_flat = np.concatenate(te_y)

    print(f"Split (flat samples): train={len(y_tr_flat):,}, val={len(y_va_flat):,}, test={len(y_te_flat):,}")

    # ── STEP 2: Fit scaler on TRAINING data only ──────────────────────────────
    # Fitting on val/test would leak their statistics into normalization.
    scaler = StandardScaler()
    X_tr_norm = scaler.fit_transform(X_tr_flat).astype(np.float32)
    X_va_norm  = scaler.transform(X_va_flat).astype(np.float32)
    X_te_norm  = scaler.transform(X_te_flat).astype(np.float32)

    # Save scaler (both formats for compatibility)
    joblib.dump(scaler, out_path / "scaler.pkl")
    np.save(out_path / "scaler_mean.npy",  scaler.mean_)
    np.save(out_path / "scaler_scale.npy", scaler.scale_)

    # ── STEP 3: Windowing per class per split ────────────────────────────────
    # Done after normalization to prevent any information leakage.
    # Non-overlapping to avoid identical windows in train & val.
    tr_wins_X, tr_wins_y = [], []
    va_wins_X, va_wins_y = [], []
    te_wins_X, te_wins_y = [], []

    for cls in range(N_CLASSES):
        mask = y_tr_flat == cls
        w = _create_windows(X_tr_norm[mask])
        tr_wins_X.append(w);  tr_wins_y.append(np.full(len(w), cls))

        mask = y_va_flat == cls
        w = _create_windows(X_va_norm[mask])
        va_wins_X.append(w);  va_wins_y.append(np.full(len(w), cls))

        mask = y_te_flat == cls
        w = _create_windows(X_te_norm[mask])
        te_wins_X.append(w);  te_wins_y.append(np.full(len(w), cls))

    X_train = np.vstack(tr_wins_X);  y_train = np.concatenate(tr_wins_y)
    X_val   = np.vstack(va_wins_X);  y_val   = np.concatenate(va_wins_y)
    X_test  = np.vstack(te_wins_X);  y_test  = np.concatenate(te_wins_y)

    # Shuffle training windows only (preserve val/test order for reproducibility)
    rng = np.random.default_rng(seed)
    perm   = rng.permutation(len(y_train))
    X_train = X_train[perm]
    y_train = y_train[perm]

    # ── Save ──────────────────────────────────────────────────────────────────
    np.save(out_path / "X_train.npy", X_train)
    np.save(out_path / "y_train.npy", y_train)
    np.save(out_path / "X_val.npy",   X_val)
    np.save(out_path / "y_val.npy",   y_val)
    np.save(out_path / "X_test.npy",  X_test)
    np.save(out_path / "y_test.npy",  y_test)

    print(f"\nFinal shapes:")
    print(f"  X_train: {X_train.shape},  y_train: {y_train.shape}")
    print(f"  X_val:   {X_val.shape},    y_val:   {y_val.shape}")
    print(f"  X_test:  {X_test.shape},   y_test:  {y_test.shape}")
    print()
    for cls in range(N_CLASSES):
        print(f"  Class {cls}: train={np.sum(y_train==cls):,}, "
              f"val={np.sum(y_val==cls):,}, test={np.sum(y_test==cls):,}")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    preprocess()
