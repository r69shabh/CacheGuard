"""
Training verification script — confirms model learned all 7 classes with
realistic (non-perfect) performance.

Run after model/train.py and model/evaluate.py:
  python model/verify_training.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.architecture import CacheGuard

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
WARN = "\033[93m[WARN]\033[0m"

CLASS_NAMES = ["benign", "flush_reload", "prime_probe", "flush_flush",
               "spectre_v1", "spectre_v2", "meltdown"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check(name: str, condition: bool, detail: str = ""):
    tag = PASS if condition else FAIL
    print(f"  {tag} {name}" + (f": {detail}" if detail else ""))
    return condition


def warn(name: str, condition: bool, detail: str = ""):
    tag = PASS if condition else WARN
    print(f"  {tag} {name}" + (f": {detail}" if detail else ""))
    return True  # warnings don't count as failures


def main():
    n_pass = n_fail = 0

    print("\n" + "="*60)
    print("CacheGuard Training Verification")
    print("="*60)

    models_dir    = ROOT / "model" / "saved_models"
    processed_dir = ROOT / "dataset" / "processed"

    # ── Model file checks ─────────────────────────────────────────────────────
    print("\n[1] Model checkpoints")
    for fname in ("final_model.pth", "training_history.json"):
        ok = check(f"{fname} exists", (models_dir / fname).exists())
        if ok: n_pass += 1
        else:  n_fail += 1

    # ── Load and run model on test set ────────────────────────────────────────
    print("\n[2] Model inference")
    if not (processed_dir / "X_test.npy").exists():
        print(f"  {FAIL} X_test.npy not found — run dataset pipeline first")
        n_fail += 1
    elif not (models_dir / "final_model.pth").exists():
        print(f"  {FAIL} final_model.pth not found — run train.py first")
        n_fail += 1
    else:
        import yaml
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
        model.load_state_dict(
            torch.load(models_dir / "final_model.pth",
                       map_location=DEVICE, weights_only=True)
        )
        model.eval()

        X_test = np.load(processed_dir / "X_test.npy")
        y_test = np.load(processed_dir / "y_test.npy")

        with torch.no_grad():
            preds_list = []
            for i in range(0, len(X_test), 256):
                X_b    = torch.tensor(X_test[i:i+256], dtype=torch.float32).to(DEVICE)
                logits = model(X_b)
                preds_list.append(logits.argmax(1).cpu().numpy())
        preds = np.concatenate(preds_list)

        acc = float((preds == y_test).mean())
        ok  = check(f"Accuracy in realistic range 75-99%",
                    0.75 <= acc <= 0.99, f"acc={acc*100:.1f}%")
        if ok: n_pass += 1
        else:  n_fail += 1

        ok = check("Accuracy NOT suspiciously perfect (< 99.5%)",
                   acc < 0.995, f"acc={acc*100:.2f}% — if 100%, data is still trivially separable")
        if ok: n_pass += 1
        else:  n_fail += 1

        predicted_classes = np.unique(preds)
        ok = check("Model predicts all 7 classes on test set",
                   len(predicted_classes) == 7,
                   f"predicted classes: {predicted_classes}")
        if ok: n_pass += 1
        else:  n_fail += 1

        # Per-class accuracy
        print("\n  Per-class accuracy:")
        flush_flush_acc = 0.0
        sv1_acc = sv2_acc = 0.0
        for cls in range(7):
            mask     = y_test == cls
            cls_acc  = float((preds[mask] == cls).mean()) if mask.sum() > 0 else 0.0
            if cls == 3:
                flush_flush_acc = cls_acc
            if cls == 4:
                sv1_acc = cls_acc
            if cls == 5:
                sv2_acc = cls_acc
            note = ""
            if cls == 3 and cls_acc > 0.95:
                note = " ← suspiciously high for F+F (stealthy attack)"
            if cls in (4, 5) and cls_acc > 0.98:
                note = " ← suspiciously high for Spectre (v1/v2 should be confused)"
            print(f"    Class {cls} ({CLASS_NAMES[cls]:<16}): {cls_acc*100:.1f}%{note}")

        # Flush+Flush should be the hardest
        ok = check("Flush+Flush not perfectly detected (< 100%)",
                   flush_flush_acc < 1.00,
                   f"acc={flush_flush_acc*100:.1f}% — any confusion with benign is realistic")
        if ok: n_pass += 1
        else:  n_fail += 1

        # Spectre v1/v2 confusion — they should cross-misclassify
        mask_v1 = y_test == 4
        mask_v2 = y_test == 5
        v1_as_v2 = float((preds[mask_v1] == 5).mean()) if mask_v1.sum() > 0 else 0.0
        v2_as_v1 = float((preds[mask_v2] == 4).mean()) if mask_v2.sum() > 0 else 0.0
        warn("Spectre v1↔v2 cross-confusion > 1% (realistic since they're similar)",
             v1_as_v2 > 0.01 or v2_as_v1 > 0.01,
             f"v1→v2={v1_as_v2*100:.1f}%, v2→v1={v2_as_v1*100:.1f}%")

    # ── eval_results.json checks ──────────────────────────────────────────────
    print("\n[3] eval_results.json")
    result_path = models_dir / "eval_results.json"
    if not result_path.exists():
        ok = check("eval_results.json exists", False,
                   "run model/evaluate.py to generate it")
        n_fail += 1
    else:
        with open(result_path) as f:
            results = json.load(f)

        ok = check("eval_results.json present", True)
        n_pass += 1

        acc = results["overall"]["accuracy"]
        ok  = check("accuracy field is realistic (75-99%)",
                    0.75 <= acc <= 0.99, f"{acc*100:.1f}%")
        if ok: n_pass += 1
        else:  n_fail += 1

        auc = results["overall"]["auc_macro"]
        ok  = check("AUC-ROC < 1.0 (not perfect)",
                    auc < 1.0, f"auc={auc:.4f}")
        if ok: n_pass += 1
        else:  n_fail += 1

        cm = np.array(results["confusion_matrix"])
        off_diag = cm.sum() - np.diag(cm).sum()
        ok = check("Confusion matrix has off-diagonal entries (realistic errors)",
                   off_diag > 0, f"off-diagonal={off_diag}")
        if ok: n_pass += 1
        else:  n_fail += 1

        if results.get("camouflage"):
            det_100   = results["camouflage"].get("1/100",   {}).get("detection_rate", 0)
            det_500   = results["camouflage"].get("1/500",   {}).get("detection_rate", 0)
            n_atk_100 = results["camouflage"].get("1/100",   {}).get("n_attack_windows", 0)
            n_atk_500 = results["camouflage"].get("1/500",   {}).get("n_attack_windows", 0)
            # Check trend only for rates with ≥10 attack windows (< 10 = noisy)
            if n_atk_100 >= 10 and n_atk_500 >= 10:
                ok = check("Camouflage detection degrades from 1/100 to 1/500",
                           det_100 >= det_500 - 0.05,  # allow 5% noise
                           f"1/100={det_100:.2f}, 1/500={det_500:.2f}")
                if ok: n_pass += 1
                else:  n_fail += 1
            else:
                warn("Camouflage sample size too small for trend check (< 10 attack windows)",
                     True, f"skipping monotonicity check")
        else:
            print(f"  {WARN} No camouflage results in eval_results.json")

    # ── Summary ───────────────────────────────────────────────────────────────
    total = n_pass + n_fail
    print(f"\n{'='*60}")
    print(f"Results: {n_pass}/{total} passed")
    if n_fail == 0:
        print("All checks passed! Model training is correct.")
    else:
        print(f"{n_fail} check(s) failed — review output above.")
    print("="*60)

    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
