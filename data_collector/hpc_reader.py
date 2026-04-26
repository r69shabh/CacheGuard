"""
Real HPC reader using Linux perf_events via `perf stat`.

Reads 8 hardware performance counters from a target process.
Falls back to simulated mode automatically when perf is unavailable.
"""

import re
import shutil
import subprocess
import time
from typing import Dict, List, Optional

EVENTS = (
    "LLC-load-misses,LLC-loads,L1-dcache-load-misses,"
    "branch-misses,instructions,cpu-cycles,dTLB-load-misses,cache-references"
)

COUNTER_NAMES = [
    "llc_misses", "llc_refs", "l1_misses",
    "branch_misses", "instructions", "cycles",
    "tlb_misses", "cache_refs",
]

_PERF_AVAILABLE: Optional[bool] = None


def _check_perf() -> bool:
    global _PERF_AVAILABLE
    if _PERF_AVAILABLE is None:
        _PERF_AVAILABLE = shutil.which("perf") is not None
    return _PERF_AVAILABLE


def _parse_perf_csv(output: str) -> Dict[str, float]:
    """Parse `perf stat -x,` CSV output into a counter dict."""
    result = {name: 0.0 for name in COUNTER_NAMES}
    event_map = {
        "LLC-load-misses": "llc_misses",
        "LLC-loads": "llc_refs",
        "L1-dcache-load-misses": "l1_misses",
        "branch-misses": "branch_misses",
        "instructions": "instructions",
        "cpu-cycles": "cycles",
        "dTLB-load-misses": "tlb_misses",
        "cache-references": "cache_refs",
    }
    for line in output.splitlines():
        parts = line.split(",")
        if len(parts) < 3:
            continue
        value_str, _, event_name = parts[0], parts[1], parts[2]
        value_str = value_str.strip()
        event_name = event_name.strip()
        if value_str in ("<not counted>", "<not supported>", ""):
            continue
        try:
            value = float(value_str.replace(",", ""))
        except ValueError:
            continue
        if event_name in event_map:
            result[event_map[event_name]] = value
    return result


def read_hpc(pid: int, duration_ms: int = 10) -> Dict[str, float]:
    """
    Read HPC values for a given PID over duration_ms milliseconds.
    Returns dict of 8 counter values.
    Falls back to simulated data if perf is unavailable.
    """
    if not _check_perf():
        from data_collector.hpc_reader_simulated import read_hpc_simulated
        return read_hpc_simulated(num_samples=1)[0]

    cmd = [
        "perf", "stat",
        "-e", EVENTS,
        "-p", str(pid),
        "-x", ",",
        "--", "sleep", str(duration_ms / 1000),
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=duration_ms / 1000 + 2
        )
        return _parse_perf_csv(result.stderr)
    except (subprocess.TimeoutExpired, FileNotFoundError, PermissionError):
        from data_collector.hpc_reader_simulated import read_hpc_simulated
        return read_hpc_simulated(num_samples=1)[0]


def read_hpc_continuous(
    pid: int,
    interval_ms: int = 10,
    total_seconds: int = 60,
) -> List[Dict[str, float]]:
    """
    Continuously sample HPCs for pid at interval_ms, for total_seconds.
    Returns a list of counter dicts (one per interval).
    """
    num_samples = int(total_seconds * 1000 / interval_ms)
    samples: List[Dict[str, float]] = []

    if not _check_perf():
        from data_collector.hpc_reader_simulated import read_hpc_simulated
        return read_hpc_simulated(num_samples=num_samples)

    cmd = [
        "perf", "stat",
        "-e", EVENTS,
        "-p", str(pid),
        "-x", ",",
        f"--interval-print={interval_ms}",
        "--", "sleep", str(total_seconds),
    ]
    try:
        proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True)
        buffer: List[str] = []
        assert proc.stderr is not None
        for line in proc.stderr:
            buffer.append(line)
            # perf prints a blank line between intervals
            if line.strip() == "" and buffer:
                samples.append(_parse_perf_csv("".join(buffer)))
                buffer = []
        proc.wait()
    except (FileNotFoundError, PermissionError):
        from data_collector.hpc_reader_simulated import read_hpc_simulated
        return read_hpc_simulated(num_samples=num_samples)

    return samples
