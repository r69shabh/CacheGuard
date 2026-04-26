"""
Master dataset generator — runs all dataset generation steps in sequence.

This is the one-stop script called by setup.sh.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script: str, *args):
    cmd = [sys.executable, str(ROOT / script)] + list(args)
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print('='*60)
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        print(f"ERROR: {script} failed with exit code {result.returncode}")
        sys.exit(result.returncode)


def main():
    print("CacheGuard — Full Dataset Generation Pipeline")
    print("="*60)

    run("dataset/generate_synthetic_dataset.py")
    run("dataset/preprocess.py")
    run("dataset/camouflage.py")

    print("\n" + "="*60)
    print("Dataset generation complete.")
    print("  Raw data:       dataset/raw/")
    print("  Processed data: dataset/processed/")
    print("="*60)


if __name__ == "__main__":
    main()
