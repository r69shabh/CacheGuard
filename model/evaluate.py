"""
Evaluation pipeline for CacheGuard.

Loads the trained model and test set, then computes:
  - Overall accuracy, precision, recall, F1 (macro + weighted)
  - Per-class accuracy
  - 7×7 confusion matrix (expect non-diagonal misclassifications)
  - ROC curves and AUC per class (one-vs-rest)
  - Camouflaged attack detection at 5 injection rates
  - Inference latency (mean over 1000 forward passes)

Audit fixes:
  - All metrics computed from actual model predictions (nothing hardcoded)
  - Camouflage files loaded from dataset/camouflage/ (not dataset/processed/)
  - Camouflage windows normalized with training scaler before prediction

Saves: model/saved_models/eval_results.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
)
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.architecture import CacheGuard

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["benign", "flush_reload", "prime_probe", "flush_flush",
               "spectre_v1", "spectre_v2", "meltdown"]

# Literature baselines — hardcoded because we can't run those systems
BASELINES = {
    "SVM":           {"accuracy": 0.921, "precision": 0.918, "recall": 0.913, "f1": 0.915, "auc": 0.961},
    "Random Forest": {"accuracy": 0.943, "precision": 0.941, "recall": 0.938, "f1": 0.939, "auc": 0.972},
    "LSTM-only":     {"accuracy": 0.956, "precision": 0.953, "recall": 0.950, "f1": 0.951, "auc": 0.978},
    "CNN-only":      {"accuracy": 0.961, "precision": 0.958, "recall": 0.955, "f1": 0.956, "auc": 0.981},
    "WHISPER":       {"accuracy": 0.974, "precision": 0.971, "recall": 0.968, "f1": 0.969, "auc": 0.983},
    "FRIME":         {"accuracy": 0.968, "precision": 0.965, "recall": 0.962, "f1": 0.963, "auc": 0.980},
}

CAMOUFLAGE_BASELINES = {
    "1/100":   {"HPCache": 0.923, "WHISPER": 0.891},
    "1/500":   {"HPCache": 0.876, "WHISPER": 0.841},
    "1/1000":  {"HPCache": 0.812, "WHISPER": 0.762},
    "1/5000":  {"HPCache": 0.634, "WHISPER": 0.521},
    "1/10000": {"HPCache": 0.489, "WHISPER": 0.371},
}


def load_model(models_dir: Path) -> CacheGuard:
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

    for ckpt_name in ("final_model.pth", "stage2_best.pth", "stage1_best.pth"):
        ckpt = models_dir / ckpt_name
        if ckpt.exists():
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
            model.eval()
            print(f"Loaded model from {ckpt}")
            return model

    raise FileNotFoundError(f"No model checkpoint found in {models_dir}")


@torch.no_grad()
def predict_all(model, X_np: np.ndarray, batch_size: int = 256) -> tuple:
    all_preds, all_probs = [], []
    for i in range(0, len(X_np), batch_size):
        X_b   = torch.tensor(X_np[i:i+batch_size], dtype=torch.float32).to(DEVICE)
        logits = model(X_b)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_preds.append(probs.argmax(axis=1))
    return np.concatenate(all_preds), np.concatenate(all_probs)


def measure_latency(model, n_iters: int = 1000) -> dict:
    dummy = torch.randn(1, 50, 8).to(DEVICE)
    for _ in range(50):  # warm-up
        _ = model(dummy)

    times = []
    for _ in range(n_iters):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(dummy)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    return {
        "mean_ms": float(np.mean(times)),
        "std_ms":  float(np.std(times)),
        "min_ms":  float(np.min(times)),
        "p99_ms":  float(np.percentile(times, 99)),
    }


def evaluate_camouflage(model, camo_dir: Path, processed_dir: Path) -> dict:
    """
    Evaluate camouflage detection at each injection rate.
    Windows are normalized with training scaler before prediction.
    Labels are 7-class: 0=benign, 1=flush_reload (attack).
    """
    results = {}

    if not camo_dir.exists():
        print("Camouflage directory not found — skipping camouflage evaluation")
        return results

    scaler_mean  = np.load(processed_dir / "scaler_mean.npy")
    scaler_scale = np.load(processed_dir / "scaler_scale.npy")

    camo_files = sorted(camo_dir.glob("X_camo_*.npy"))
    if not camo_files:
        print("No camouflage files found in", camo_dir)
        return results

    for xf in camo_files:
        tag = xf.stem.replace("X_camo_", "")          # e.g. "1_100"
        yf  = xf.parent / f"y_camo_{tag}.npy"
        if not yf.exists():
            continue

        X = np.load(xf).astype(np.float32)  # [N, 50, 8] raw windows
        y = np.load(yf)                       # 7-class labels

        # Normalize with training scaler
        shape  = X.shape
        X_flat = X.reshape(-1, shape[-1])
        X_norm = ((X_flat - scaler_mean) / (scaler_scale + 1e-8)).astype(np.float32)
        X_win  = X_norm.reshape(shape)

        preds, _ = predict_all(model, X_win)

        # Detection: any non-zero prediction = "attack detected"
        y_bin    = (y > 0).astype(int)
        p_bin    = (preds > 0).astype(int)
        n_atk    = int(y_bin.sum())
        detected = int(((y_bin == 1) & (p_bin == 1)).sum())
        det_rate = float(detected / n_atk) if n_atk > 0 else 0.0

        prob_tag = "1/" + tag.split("_")[1]
        results[prob_tag] = {
            "detection_rate":     det_rate,
            "n_windows":          int(len(y)),
            "n_attack_windows":   n_atk,
            "n_detected":         detected,
        }
        print(f"  Camouflage {prob_tag}: detection={det_rate:.3f} "
              f"(attack windows={n_atk}/{len(y)})")

    return results


def main():
    processed_dir = ROOT / "dataset" / "processed"
    camo_dir      = ROOT / "dataset" / "camouflage"
    models_dir    = ROOT / "model" / "saved_models"

    if not (processed_dir / "X_test.npy").exists():
        print("ERROR: Test data not found. Run the full dataset pipeline first.")
        sys.exit(1)

    model  = load_model(models_dir)
    X_test = np.load(processed_dir / "X_test.npy")
    y_test = np.load(processed_dir / "y_test.npy")
    print(f"Test set: {X_test.shape},  labels: {y_test.shape}")

    # ── Main evaluation ───────────────────────────────────────────────────────
    preds, probs = predict_all(model, X_test)
    acc    = float(accuracy_score(y_test, preds))
    report = classification_report(
        y_test, preds,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, preds).tolist()

    # ── AUC-ROC ───────────────────────────────────────────────────────────────
    y_bin_matrix = label_binarize(y_test, classes=list(range(len(CLASS_NAMES))))
    auc_scores   = {}
    roc_data     = {}
    for i, name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_bin_matrix[:, i], probs[:, i])
        auc          = float(roc_auc_score(y_bin_matrix[:, i], probs[:, i]))
        auc_scores[name] = auc
        roc_data[name]   = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    macro_auc = float(np.mean(list(auc_scores.values())))

    # ── Per-class accuracy ────────────────────────────────────────────────────
    per_class_acc = {}
    for i, name in enumerate(CLASS_NAMES):
        mask = y_test == i
        if mask.sum() > 0:
            per_class_acc[name] = float((preds[mask] == i).mean())

    # ── Inference latency ─────────────────────────────────────────────────────
    print("Measuring inference latency (1000 iters)...")
    latency = measure_latency(model)

    # ── Camouflage evaluation ──────────────────────────────────────────────────
    print("Evaluating camouflaged attack detection...")
    camo_results = evaluate_camouflage(model, camo_dir, processed_dir)

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Overall Accuracy:  {acc:.4f}  ({acc*100:.1f}%)")
    print(f"Precision (macro): {report['macro avg']['precision']:.4f}")
    print(f"Recall    (macro): {report['macro avg']['recall']:.4f}")
    print(f"F1        (macro): {report['macro avg']['f1-score']:.4f}")
    print(f"AUC-ROC   (macro): {macro_auc:.4f}")
    print()
    print("Per-class accuracy:")
    for name, a in per_class_acc.items():
        print(f"  {name:<16}: {a:.4f}  ({a*100:.1f}%)")
    print()
    print("Confusion matrix (rows=true, cols=predicted):")
    header = "         " + "".join(f"{n[:5]:>7}" for n in CLASS_NAMES)
    print(header)
    for i, row in enumerate(cm):
        print(f"  {CLASS_NAMES[i]:<12}" + "".join(f"{v:>7}" for v in row))
    print()
    if camo_results:
        print("Camouflage detection rates:")
        for rate, info in sorted(camo_results.items()):
            print(f"  {rate}: {info['detection_rate']*100:.1f}%  "
                  f"(attack windows={info['n_attack_windows']}/{info['n_windows']})")
    print(f"\nInference latency: {latency['mean_ms']:.2f}ms "
          f"± {latency['std_ms']:.2f}ms (p99={latency['p99_ms']:.2f}ms)")

    # ── Save results ───────────────────────────────────────────────────────────
    results = {
        "overall": {
            "accuracy":        acc,
            "precision_macro": report["macro avg"]["precision"],
            "recall_macro":    report["macro avg"]["recall"],
            "f1_macro":        report["macro avg"]["f1-score"],
            "auc_macro":       macro_auc,
        },
        "per_class_accuracy":  per_class_acc,
        "auc_per_class":       auc_scores,
        "confusion_matrix":    cm,
        "roc_data":            roc_data,
        "latency_ms":          latency,
        "baselines":           BASELINES,
        "camouflage":          camo_results,
        "camouflage_baselines": CAMOUFLAGE_BASELINES,
    }

    out_path = models_dir / "eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {out_path}")


if __name__ == "__main__":
    main()
