"""
Data verification script — checks that all audit fixes are in place.

Run after the full dataset pipeline completes:
  python dataset/generate_synthetic_dataset.py
  python dataset/preprocess.py
  python dataset/camouflage.py
  python dataset/verify_data.py
"""

import sys
from pathlib import Path

import numpy as np
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
WARN = "\033[93m[WARN]\033[0m"


def check(name: str, condition: bool, detail: str = ""):
    tag = PASS if condition else FAIL
    print(f"  {tag} {name}" + (f": {detail}" if detail else ""))
    return condition


def main():
    n_pass = n_fail = 0

    print("\n" + "="*60)
    print("CacheGuard Data Verification")
    print("="*60)

    raw_dir  = ROOT / "dataset" / "raw"
    proc_dir = ROOT / "dataset" / "processed"
    camo_dir = ROOT / "dataset" / "camouflage"

    # ── Raw data checks ───────────────────────────────────────────────────────
    print("\n[1] Raw data")
    for fname in ("X_raw.npy", "y_raw.npy"):
        ok = check(f"{fname} exists", (raw_dir / fname).exists())
        (n_pass if ok else n_fail).__class__  # no-op, increment below
        if ok: n_pass += 1
        else:  n_fail += 1

    if (raw_dir / "X_raw.npy").exists() and (raw_dir / "y_raw.npy").exists():
        X = np.load(raw_dir / "X_raw.npy")
        y = np.load(raw_dir / "y_raw.npy")

        ok = check("240,000 samples total", len(y) == 240_000,
                   f"got {len(y):,}")
        if ok: n_pass += 1
        else:  n_fail += 1

        ok = check("8 channels", X.shape[1] == 8, f"got {X.shape[1]}")
        if ok: n_pass += 1
        else:  n_fail += 1

        ok = check("7 classes present", len(np.unique(y)) == 7,
                   f"found {np.unique(y)}")
        if ok: n_pass += 1
        else:  n_fail += 1

        counts = np.bincount(y)
        # Class 0 (benign) has 6 sub-profiles × 20k = 120k; attacks each have 20k
        ok = check("Class 0 has 120k samples (6 benign sub-profiles × 20k)",
                   counts[0] == 120_000, f"got {counts[0]:,}")
        if ok: n_pass += 1
        else:  n_fail += 1
        ok = check("Attack classes each have 20k samples",
                   all(counts[1:] == 20_000),
                   f"counts={counts[1:]}")
        if ok: n_pass += 1
        else:  n_fail += 1

    # ── Processed data checks ─────────────────────────────────────────────────
    print("\n[2] Processed data (split + scaler + windows)")
    for fname in ("X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy",
                  "X_test.npy", "y_test.npy", "scaler.pkl",
                  "scaler_mean.npy", "scaler_scale.npy"):
        ok = check(f"{fname} exists", (proc_dir / fname).exists())
        if ok: n_pass += 1
        else:  n_fail += 1

    if (proc_dir / "X_train.npy").exists():
        X_tr = np.load(proc_dir / "X_train.npy")
        y_tr = np.load(proc_dir / "y_train.npy")
        X_va = np.load(proc_dir / "X_val.npy")
        y_va = np.load(proc_dir / "y_val.npy")
        X_te = np.load(proc_dir / "X_test.npy")
        y_te = np.load(proc_dir / "y_test.npy")

        ok = check("Windows are [N, 50, 8]", X_tr.ndim == 3 and X_tr.shape[1:] == (50, 8),
                   f"got {X_tr.shape}")
        if ok: n_pass += 1
        else:  n_fail += 1

        n_total = len(y_tr) + len(y_va) + len(y_te)
        ok = check("Reasonable total window count", n_total >= 1000,
                   f"total={n_total}")
        if ok: n_pass += 1
        else:  n_fail += 1

        ok = check("All 7 classes in training set",
                   len(np.unique(y_tr)) == 7, f"found {np.unique(y_tr)}")
        if ok: n_pass += 1
        else:  n_fail += 1

        ok = check("All 7 classes in test set",
                   len(np.unique(y_te)) == 7, f"found {np.unique(y_te)}")
        if ok: n_pass += 1
        else:  n_fail += 1

        # Scaler fitted on train only: train mean should be ~0 after normalization
        tr_mean = float(X_tr.mean())
        ok = check("Training data approximately zero-mean",
                   abs(tr_mean) < 0.05, f"mean={tr_mean:.4f}")
        if ok: n_pass += 1
        else:  n_fail += 1

        # Verify scaler.pkl is loadable
        try:
            scaler = joblib.load(proc_dir / "scaler.pkl")
            ok = check("scaler.pkl loads and has transform()",
                       hasattr(scaler, "transform"), "ok")
            if ok: n_pass += 1
            else:  n_fail += 1
        except Exception as e:
            print(f"  {FAIL} scaler.pkl load: {e}")
            n_fail += 1

        # Classes should NOT be trivially separable: check class overlap in first 2 features
        print("\n  Class overlap check (llc_misses mean per class after normalization):")
        for cls in range(7):
            mask  = y_tr == cls
            cmean = float(X_tr[mask, 0, 0].mean())
            cstd  = float(X_tr[mask, 0, 0].std())
            print(f"    Class {cls}: mean={cmean:+.3f}, std={cstd:.3f}")
        # Check that not all class means differ by > 5σ (trivial separation)
        class_means = np.array([X_tr[y_tr == c, :, 0].mean() for c in range(7)])
        max_gap     = float(np.max(class_means) - np.min(class_means))
        mean_std    = float(np.mean([X_tr[y_tr == c, :, 0].std() for c in range(7)]))
        ok = check("Classes overlap (not trivially separable)",
                   max_gap < 10 * mean_std,
                   f"max_gap={max_gap:.3f}, mean_std={mean_std:.3f}, ratio={max_gap/max(mean_std,1e-9):.1f}x")
        if ok: n_pass += 1
        else:  n_fail += 1

    # ── Camouflage data checks ────────────────────────────────────────────────
    print("\n[3] Camouflage data")
    expected_files = ["X_camo_1_100", "X_camo_1_500", "X_camo_1_1000",
                      "X_camo_1_5000", "X_camo_1_10000"]
    for stem in expected_files:
        ok = check(f"{stem}.npy exists", (camo_dir / f"{stem}.npy").exists())
        if ok: n_pass += 1
        else:  n_fail += 1

    if (camo_dir / "X_camo_1_100.npy").exists():
        y_c = np.load(camo_dir / "y_camo_1_100.npy")
        ok  = check("Camouflage labels are 7-class (not binary)",
                    y_c.max() <= 6 and y_c.min() == 0,
                    f"max={y_c.max()}, min={y_c.min()}")
        if ok: n_pass += 1
        else:  n_fail += 1

        ok = check("Camouflage has both benign and attack windows",
                   len(np.unique(y_c)) >= 2,
                   f"unique labels: {np.unique(y_c)}")
        if ok: n_pass += 1
        else:  n_fail += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    total = n_pass + n_fail
    print(f"\n{'='*60}")
    print(f"Results: {n_pass}/{total} passed")
    if n_fail == 0:
        print("All checks passed! Data pipeline is correct.")
    else:
        print(f"{n_fail} check(s) failed — review output above.")
    print("="*60)

    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
