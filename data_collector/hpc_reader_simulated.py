"""
Simulated HPC reader — generates realistic synthetic hardware performance counter
data for machines without perf_events access.

Audit fix: PROFILES dict is no longer duplicated here.
Imports PROFILES and generate_ar1_series from the single source of truth
(dataset/generate_synthetic_dataset.py) to eliminate dual-PROFILES divergence.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.generate_synthetic_dataset import (  # noqa: E402
    PROFILES,
    CHANNEL_NAMES as COUNTER_NAMES,
    generate_ar1_series,
)


def generate_profile(
    profile_name: str,
    num_samples: int,
    load_factor: float = 1.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a synthetic HPC trace for a given profile.

    Returns ndarray of shape [num_samples, 8].
    load_factor scales the base rates to simulate system load variation (0.5-3.0).
    """
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown profile '{profile_name}'. Valid: {list(PROFILES.keys())}")

    rng  = np.random.default_rng(seed)
    data = generate_ar1_series(profile_name, num_samples, rng, contamination_rate=0.0)

    if load_factor != 1.0:
        data = data * load_factor

    return np.maximum(data, 0.0)


def read_hpc_simulated(
    profile: str = "benign_gcc",
    num_samples: int = 1,
    load_factor: float = 1.0,
    seed: Optional[int] = None,
) -> List[Dict[str, float]]:
    """
    Return a list of HPC sample dicts, matching the interface of hpc_reader.read_hpc().
    Each dict maps counter name → value.
    load_factor=1.0 matches the training distribution exactly.
    """
    data = generate_profile(profile, num_samples, load_factor, seed)
    return [
        {name: float(data[i, j]) for j, name in enumerate(COUNTER_NAMES)}
        for i in range(num_samples)
    ]
