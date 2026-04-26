"""
Attack trace orchestrator.

For machines WITH perf and root access:
  - Compiles and launches each C attack binary
  - Simultaneously collects HPC traces for the attack process
  - Saves labeled CSV traces

For machines WITHOUT perf (default/fallback):
  - Delegates to the simulated collector
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ATTACK_DIRS = {
    "flush_reload": "attacks/flush_reload",
    "prime_probe":  "attacks/prime_probe",
    "flush_flush":  "attacks/flush_flush",
    "spectre_v1":   "attacks/spectre",
    "spectre_v2":   "attacks/spectre",
    "meltdown":     "attacks/meltdown",
}

ATTACK_BINARIES = {
    "flush_reload": "./flush_reload",
    "prime_probe":  "./prime_probe",
    "flush_flush":  "./flush_flush",
    "spectre_v1":   "./spectre_v1",
    "spectre_v2":   "./spectre_v2",
    "meltdown":     "./meltdown",
}

BENIGN_CMDS = [
    (["python3", "-c", "import hashlib; [hashlib.sha256(b'x'*10000).hexdigest() for _ in range(100000)]"], "benign_gcc"),
    (["python3", "-c", "x=[i*i for i in range(10_000_000)]"], "benign_mcf"),
    (["python3", "-c", "import zlib; [zlib.compress(b'a'*65536) for _ in range(100)]"], "benign_lbm"),
]

ROOT = Path(__file__).resolve().parents[1]


def build_attack(attack_name: str) -> bool:
    attack_dir = ROOT / ATTACK_DIRS[attack_name]
    result = subprocess.run(["make", "-C", str(attack_dir)], capture_output=True)
    if result.returncode != 0:
        print(f"[build] FAILED for {attack_name}: {result.stderr.decode()[:200]}")
        return False
    print(f"[build] OK: {attack_name}")
    return True


def collect_trace_real(pid: int, label: str, duration_s: int, output: str):
    cmd = [
        sys.executable, "-m", "data_collector.collector",
        "--mode", "real",
        "--label", label,
        "--pid", str(pid),
        "--duration", str(duration_s),
        "--output", output,
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def collect_trace_simulated(label: str, duration_s: int, output: str):
    cmd = [
        sys.executable, "-m", "data_collector.collector",
        "--mode", "simulated",
        "--label", label,
        "--duration", str(duration_s),
        "--output", output,
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def run_attack_with_tracing(attack_name: str, duration_s: int, output: str, mode: str):
    if mode == "simulated":
        print(f"[{attack_name}] simulated mode — generating synthetic trace")
        collect_trace_simulated(attack_name, duration_s, output)
        return

    attack_dir = ROOT / ATTACK_DIRS[attack_name]
    binary = ATTACK_BINARIES[attack_name]

    if not build_attack(attack_name):
        print(f"[{attack_name}] falling back to simulated mode")
        collect_trace_simulated(attack_name, duration_s, output)
        return

    try:
        proc = subprocess.Popen(
            [binary], cwd=str(attack_dir),
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        print(f"[{attack_name}] started PID={proc.pid}")
        collect_trace_real(proc.pid, attack_name, duration_s, output)
    except (FileNotFoundError, PermissionError) as e:
        print(f"[{attack_name}] could not start attack: {e} — using simulated")
        collect_trace_simulated(attack_name, duration_s, output)
        return
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="Generate labeled attack HPC traces")
    parser.add_argument("--mode", choices=["real", "simulated"], default="simulated")
    parser.add_argument("--duration", type=int, default=30, help="Seconds per attack trace")
    parser.add_argument("--output-dir", default="dataset/raw")
    args = parser.parse_args()

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    attacks = list(ATTACK_DIRS.keys())
    print(f"Generating traces for: {attacks} + benign")
    print(f"Mode: {args.mode}, duration: {args.duration}s each\n")

    # Collect benign traces
    benign_output = str(output_dir / "benign.csv")
    collect_trace_simulated("benign", args.duration, benign_output)

    # Collect attack traces
    for attack in attacks:
        out = str(output_dir / f"{attack}.csv")
        run_attack_with_tracing(attack, args.duration, out, args.mode)
        print()

    print(f"\nAll traces saved to {output_dir}")


if __name__ == "__main__":
    main()
