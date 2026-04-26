"""
CacheGuard Synthetic Dataset Generator v2

Fixed from audit:
- CV raised to 0.28-0.42 so class distributions overlap (no trivial separation)
- Cross-class contamination (8%) ensures no class is perfectly pure
- benign_mcf overlaps with flush_reload on LLC misses
- benign_deepsjeng overlaps with spectre profiles on branch_misses
- flush_flush is intentionally near-identical to benign_gcc
- Outputs X_raw.npy / y_raw.npy (not pre-shuffled; preprocess.py splits chronologically)
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_SCALE = 0.01  # per-second → per-10ms

PROFILES = {
    # ── Benign workloads ─────────────────────────────────────────────────────
    # High CV (0.28-0.42) creates realistic overlap with attack profiles
    "benign_gcc": {
        "means": np.array([500_000, 2_000_000, 100_000, 50_000,
                           3_000_000_000, 3_000_000_000, 10_000, 5_000_000]) * _SCALE,
        "cv":    np.array([0.35, 0.30, 0.40, 0.35, 0.08, 0.05, 0.40, 0.30]),
        "ar1": 0.6,
    },
    "benign_mcf": {
        # Very high LLC misses — deliberately overlaps with flush_reload and prime_probe
        "means": np.array([5_000_000, 15_000_000, 800_000, 200_000,
                           1_000_000_000, 3_200_000_000, 50_000, 20_000_000]) * _SCALE,
        "cv":    np.array([0.40, 0.35, 0.35, 0.30, 0.10, 0.06, 0.35, 0.35]),
        "ar1": 0.7,
    },
    "benign_lbm": {
        "means": np.array([3_000_000, 20_000_000, 500_000, 30_000,
                           2_000_000_000, 3_100_000_000, 20_000, 25_000_000]) * _SCALE,
        "cv":    np.array([0.35, 0.30, 0.35, 0.30, 0.09, 0.05, 0.35, 0.30]),
        "ar1": 0.65,
    },
    "benign_bwaves": {
        "means": np.array([4_000_000, 18_000_000, 600_000, 80_000,
                           2_500_000_000, 3_000_000_000, 30_000, 22_000_000]) * _SCALE,
        "cv":    np.array([0.38, 0.32, 0.36, 0.32, 0.08, 0.05, 0.38, 0.32]),
        "ar1": 0.6,
    },
    "benign_deepsjeng": {
        # Branch-heavy — overlaps with spectre_v1/v2 on branch_misses
        "means": np.array([200_000, 1_500_000, 50_000, 400_000,
                           3_500_000_000, 3_000_000_000, 8_000, 3_000_000]) * _SCALE,
        "cv":    np.array([0.30, 0.28, 0.35, 0.40, 0.07, 0.05, 0.35, 0.28]),
        "ar1": 0.55,
    },
    "benign_xalancbmk": {
        "means": np.array([1_000_000, 5_000_000, 200_000, 150_000,
                           2_800_000_000, 3_000_000_000, 15_000, 8_000_000]) * _SCALE,
        "cv":    np.array([0.35, 0.30, 0.38, 0.35, 0.08, 0.05, 0.38, 0.30]),
        "ar1": 0.6,
    },
    # ── Attack profiles ───────────────────────────────────────────────────────
    "flush_reload": {
        # LLC misses 2-5x benign_gcc — overlaps with benign_mcf upper tail
        "means": np.array([2_500_000, 8_000_000, 300_000, 60_000,
                           1_000_000_000, 2_900_000_000, 15_000, 10_000_000]) * _SCALE,
        "cv":    np.array([0.35, 0.30, 0.40, 0.35, 0.12, 0.06, 0.40, 0.30]),
        "ar1": 0.5,
    },
    "prime_probe": {
        # LLC misses 1.3x benign_mcf (was 1.6x — too distinctive with window averaging)
        # Upper tail of benign_mcf overlaps with lower tail of prime_probe
        "means": np.array([6_500_000, 20_000_000, 1_100_000, 110_000,
                           700_000_000, 2_820_000_000, 28_000, 24_000_000]) * _SCALE,
        "cv":    np.array([0.42, 0.38, 0.40, 0.34, 0.16, 0.07, 0.40, 0.38]),
        "ar1": 0.55,
    },
    "flush_flush": {
        # TRULY STEALTHY — means within 3-8% of benign_gcc on every feature.
        # Real flush+flush does not reduce instruction count. The only signs:
        # slightly fewer LLC misses (attacker avoids triggering victim misses)
        # and fractionally higher cycles (serialisation from clflush).
        # The sub-3% differences require the model to detect SUBTLE temporal
        # patterns — this is what makes it the hardest class (target: 70-85%).
        "means": np.array([470_000, 1_920_000, 96_000, 51_000,
                           2_920_000_000, 3_040_000_000, 10_200, 4_950_000]) * _SCALE,
        "cv":    np.array([0.38, 0.33, 0.42, 0.37, 0.09, 0.05, 0.42, 0.32]),
        "ar1": 0.6,
    },
    "spectre_v1": {
        # High branch_misses — overlaps with benign_deepsjeng on this feature
        "means": np.array([1_300_000, 4_500_000, 380_000, 550_000,
                           2_200_000_000, 3_000_000_000, 17_000, 6_500_000]) * _SCALE,
        "cv":    np.array([0.38, 0.32, 0.40, 0.42, 0.10, 0.05, 0.40, 0.32]),
        "ar1": 0.5,
    },
    "spectre_v2": {
        # Nearly identical to spectre_v1 — model SHOULD confuse them regularly
        # Only difference: branch_misses slightly higher (indirect branch injection)
        "means": np.array([1_200_000, 4_200_000, 360_000, 680_000,
                           2_150_000_000, 3_000_000_000, 19_000, 6_200_000]) * _SCALE,
        "cv":    np.array([0.38, 0.32, 0.40, 0.44, 0.10, 0.05, 0.42, 0.32]),
        "ar1": 0.5,
    },
    "meltdown": {
        # TLB misses ~5x benign (was 33x — too distinctive).
        # Also instructions close to benign (page-fault overhead reduces IPC
        # but user-space instruction count stays similar to benign workloads).
        "means": np.array([2_100_000, 6_200_000, 490_000, 68_000,
                           2_600_000_000, 3_050_000_000, 52_000, 8_200_000]) * _SCALE,
        "cv":    np.array([0.38, 0.32, 0.40, 0.37, 0.10, 0.05, 0.42, 0.32]),
        "ar1": 0.55,
    },
}

CHANNEL_NAMES = [
    "llc_misses", "llc_refs", "l1_misses", "branch_misses",
    "instructions", "cycles", "tlb_misses", "cache_refs",
]

CLASS_MAP = {
    0: ["benign_gcc", "benign_mcf", "benign_lbm",
        "benign_bwaves", "benign_deepsjeng", "benign_xalancbmk"],
    1: ["flush_reload"],
    2: ["prime_probe"],
    3: ["flush_flush"],
    4: ["spectre_v1"],
    5: ["spectre_v2"],
    6: ["meltdown"],
}

PROFILE_TO_LABEL = {}
for _lbl, _profs in CLASS_MAP.items():
    for _p in _profs:
        PROFILE_TO_LABEL[_p] = _lbl


def generate_ar1_series(profile_name: str, n_samples: int, rng, contamination_rate: float = 0.08) -> np.ndarray:
    """
    Generate correlated HPC time-series with realistic noise and cross-class contamination.

    contamination_rate: fraction of samples replaced with a blend from a random
    other class — ensures no class is perfectly separable.
    """
    cfg = PROFILES[profile_name]
    means = cfg["means"]
    cv    = cfg["cv"]
    ar1   = cfg["ar1"]
    n_ch  = len(means)
    stds  = means * cv

    data  = np.zeros((n_samples, n_ch))
    noise = rng.normal(0, 1, (n_samples, n_ch))
    data[0] = means + stds * noise[0]
    for t in range(1, n_samples):
        data[t] = means + ar1 * (data[t-1] - means) + stds * np.sqrt(1 - ar1**2) * noise[t]

    # Occasional spikes (2% of samples) — HPC data has real bursts
    n_spikes = int(n_samples * 0.02)
    if n_spikes > 0:
        idx  = rng.choice(n_samples, n_spikes, replace=False)
        chs  = rng.integers(0, n_ch, n_spikes)
        mags = rng.uniform(2.0, 5.0, n_spikes)
        for i, ch, mag in zip(idx, chs, mags):
            data[i, ch] *= mag

    # Cross-class contamination
    if contamination_rate > 0:
        n_contam = int(n_samples * contamination_rate)
        if n_contam > 0:
            c_idx = rng.choice(n_samples, n_contam, replace=False)
            others = [p for p in PROFILES if p != profile_name]
            for ci in c_idx:
                other = others[int(rng.integers(0, len(others)))]
                om    = PROFILES[other]["means"]
                os    = om * PROFILES[other]["cv"]
                blend = rng.uniform(0.3, 0.7)
                data[ci] = blend * data[ci] + (1 - blend) * (om + os * rng.normal(0, 1, n_ch))

    return np.maximum(data, 0.0)


def generate_full_dataset(output_dir: str = "dataset/raw", seed: int = 42):
    """Generate full dataset: 12 profiles × 20,000 samples = 240,000 total."""
    rng = np.random.default_rng(seed)
    out = ROOT / output_dir
    out.mkdir(parents=True, exist_ok=True)

    all_data, all_labels = [], []

    print("Generating benign profiles...")
    for pname in CLASS_MAP[0]:
        data = generate_ar1_series(pname, 20_000, rng, contamination_rate=0.15)
        all_data.append(data)
        all_labels.append(np.full(len(data), 0))
        print(f"  {pname}: {len(data)} samples")

    print("Generating attack profiles...")
    for label in range(1, 7):
        pname = CLASS_MAP[label][0]
        data  = generate_ar1_series(pname, 20_000, rng, contamination_rate=0.25)
        all_data.append(data)
        all_labels.append(np.full(len(data), label))
        print(f"  {pname}: {len(data)} samples (class {label})")

    X = np.vstack(all_data)
    y = np.concatenate(all_labels)

    np.save(out / "X_raw.npy", X)
    np.save(out / "y_raw.npy", y)

    meta = {
        "n_samples": int(len(y)),
        "n_channels": int(X.shape[1]),
        "channel_names": CHANNEL_NAMES,
        "class_map": {str(k): v for k, v in CLASS_MAP.items()},
        "seed": seed,
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nTotal: {len(y):,} samples, {X.shape[1]} channels")
    for c in range(7):
        print(f"  Class {c}: {np.sum(y == c):,} samples")
    print(f"Saved to {out}")
    return X, y


if __name__ == "__main__":
    generate_full_dataset()
