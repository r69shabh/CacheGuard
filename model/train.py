"""
Two-stage adversarial training pipeline for CacheGuard.

Stage 1: Train on clean processed data (full 7-class dataset).
Stage 2: Fine-tune on 50/50 mix of clean + camouflaged data for robustness.

Audit fixes in Stage 2:
  - Loads camouflage from dataset/camouflage/ (not dataset/processed/)
  - Normalizes camouflage windows with training scaler (scaler.pkl)
  - Labels are 7-class {0..6} — uses same CrossEntropyLoss as Stage 1
  - Asserts labels are in valid 7-class range before training
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.architecture import CacheGuard, count_parameters

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config():
    with open(ROOT / "model" / "hyperparams.yaml") as f:
        return yaml.safe_load(f)


def load_split(split: str, processed_dir: Path) -> TensorDataset:
    X = torch.tensor(np.load(processed_dir / f"X_{split}.npy"), dtype=torch.float32)
    y = torch.tensor(np.load(processed_dir / f"y_{split}.npy"), dtype=torch.long)
    return TensorDataset(X, y)


def compute_class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts  = np.bincount(y, minlength=num_classes).astype(float)
    counts  = np.where(counts == 0, 1.0, counts)
    weights = len(y) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def train_epoch(model, loader, optimizer, criterion, amp_scaler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(X_b)
            loss   = criterion(logits, y_b)
        amp_scaler.scale(loss).backward()
        amp_scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        amp_scaler.step(optimizer)
        amp_scaler.update()
        total_loss += loss.item() * len(y_b)
        correct    += (logits.argmax(1) == y_b).sum().item()
        total      += len(y_b)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        logits     = model(X_b)
        loss       = criterion(logits, y_b)
        total_loss += loss.item() * len(y_b)
        correct    += (logits.argmax(1) == y_b).sum().item()
        total      += len(y_b)
    return total_loss / total, correct / total


def run_training(model, train_loader, val_loader, optimizer, scheduler, criterion,
                 max_epochs, patience, save_path, history, stage_name, device):
    amp_scaler  = torch.amp.GradScaler(enabled=(device.type == "cuda"))
    best_val_loss   = float("inf")
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, amp_scaler, device)
        va_loss, va_acc = eval_epoch(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        history.setdefault(stage_name, []).append({
            "epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
            "train_acc": tr_acc, "val_acc": va_acc,
        })
        print(f"[{stage_name}] Epoch {epoch:3d}/{max_epochs} | "
              f"loss {tr_loss:.4f}→{va_loss:.4f} | "
              f"acc  {tr_acc:.4f}→{va_acc:.4f} | {elapsed:.1f}s")

        scheduler.step(va_loss)
        if va_loss < best_val_loss:
            best_val_loss    = va_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            print(f"  ↳ checkpoint saved (val_loss={va_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    return model


def load_camouflage_for_training(camo_dir: Path, processed_dir: Path, train_probs=None) -> TensorDataset:
    """
    Load camouflage windows, normalize with the training scaler, and return
    a TensorDataset with 7-class labels.

    Only the 1/100 and 1/500 rates are used for Stage 2 training; harder
    rates (1/1000+) are reserved for evaluation.
    """
    if train_probs is None:
        train_probs = ["1_100", "1_500"]

    scaler = joblib.load(processed_dir / "scaler.pkl")

    X_list, y_list = [], []
    for prob_str in train_probs:
        xf = camo_dir / f"X_camo_{prob_str}.npy"
        yf = camo_dir / f"y_camo_{prob_str}.npy"
        if not xf.exists():
            print(f"  [Stage 2] WARNING: {xf.name} not found — skipping")
            continue

        X_c = np.load(xf).astype(np.float32)  # [N, 50, 8] — raw windows
        y_c = np.load(yf).astype(np.int64)

        # Validate 7-class labels
        assert y_c.max() <= 6, f"Camouflage labels must be 0-6, got max={y_c.max()}"
        assert y_c.min() >= 0, f"Camouflage labels must be 0-6, got min={y_c.min()}"

        # Normalize each window with the TRAINING scaler
        shape   = X_c.shape
        X_flat  = X_c.reshape(-1, shape[-1])
        X_norm  = scaler.transform(X_flat).astype(np.float32)
        X_c     = X_norm.reshape(shape)

        X_list.append(X_c)
        y_list.append(y_c)
        n_atk = int((y_c > 0).sum())
        print(f"  [Stage 2] Loaded {xf.name}: {len(y_c)} windows "
              f"({n_atk} attack, {len(y_c)-n_atk} benign)")

    if not X_list:
        return None

    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    return TensorDataset(
        torch.tensor(X_all, dtype=torch.float32),
        torch.tensor(y_all, dtype=torch.long),
    )


def main():
    cfg  = load_config()
    seed = cfg["training"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    processed_dir = ROOT / "dataset" / "processed"
    camo_dir      = ROOT / "dataset" / "camouflage"
    models_dir    = ROOT / "model" / "saved_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if not (processed_dir / "X_train.npy").exists():
        print("ERROR: Processed data not found. Run dataset/generate_synthetic_dataset.py "
              "then dataset/preprocess.py first.")
        sys.exit(1)

    print(f"Device: {DEVICE}")
    print(f"Loading data from {processed_dir}")

    train_ds = load_split("train", processed_dir)
    val_ds   = load_split("val",   processed_dir)

    y_train_np  = train_ds.tensors[1].numpy()
    n_classes   = cfg["model"]["num_classes"]
    class_weights = compute_class_weights(y_train_np, n_classes)
    print(f"Class weights: {class_weights.numpy().round(3)}")

    bs = cfg["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,  num_workers=0,
                              pin_memory=(DEVICE.type == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=bs, shuffle=False, num_workers=0,
                              pin_memory=(DEVICE.type == "cuda"))

    model = CacheGuard(
        input_channels=cfg["model"]["input_channels"],
        num_classes=n_classes,
        window_size=cfg["model"]["window_size"],
        cnn_filters=cfg["model"]["cnn_filters"],
        lstm_hidden=cfg["model"]["lstm_hidden"],
        lstm_layers=cfg["model"]["lstm_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(DEVICE)
    print(f"Model parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    history   = {}

    # ── Stage 1: Train on clean data ──────────────────────────────────────────
    print("\n" + "="*60)
    print("STAGE 1: Training on clean data")
    print("="*60)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        betas=tuple(cfg["training"]["betas"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=cfg["training"]["lr_scheduler_patience"],
        factor=cfg["training"]["lr_scheduler_factor"],
    )
    s1_path = models_dir / "stage1_best.pth"
    model = run_training(
        model, train_loader, val_loader, optimizer, scheduler, criterion,
        max_epochs=cfg["training"]["max_epochs"],
        patience=cfg["training"]["early_stopping_patience"],
        save_path=s1_path,
        history=history,
        stage_name="stage1",
        device=DEVICE,
    )
    print(f"Stage 1 complete. Best model: {s1_path}")

    # ── Stage 2: Fine-tune on 50/50 clean + camouflage mix ────────────────────
    print("\n" + "="*60)
    print("STAGE 2: Fine-tuning on camouflaged data")
    print("="*60)

    camo_ds = None
    if camo_dir.exists():
        camo_ds = load_camouflage_for_training(camo_dir, processed_dir)

    if camo_ds is not None and len(camo_ds) > 0:
        n_camo  = len(camo_ds)
        # Match camouflage size with equal-sized clean subset (50/50 mix)
        n_clean = min(n_camo, len(train_ds))
        clean_idx    = torch.randperm(len(train_ds))[:n_clean]
        clean_subset = TensorDataset(
            train_ds.tensors[0][clean_idx],
            train_ds.tensors[1][clean_idx],
        )
        stage2_ds     = ConcatDataset([clean_subset, camo_ds])
        stage2_loader = DataLoader(stage2_ds, batch_size=bs, shuffle=True, num_workers=0)

        print(f"Stage 2 dataset: {n_clean} clean + {n_camo} camouflage = {len(stage2_ds)} windows")

        # Lower learning rate for fine-tuning to avoid catastrophic forgetting
        optimizer2 = torch.optim.Adam(model.parameters(), lr=cfg["stage2"]["learning_rate"])
        scheduler2 = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer2, patience=3, factor=0.5)
        s2_path    = models_dir / "stage2_best.pth"

        model = run_training(
            model, stage2_loader, val_loader, optimizer2, scheduler2, criterion,
            max_epochs=cfg["stage2"]["max_epochs"],
            patience=cfg["stage2"]["early_stopping_patience"],
            save_path=s2_path,
            history=history,
            stage_name="stage2",
            device=DEVICE,
        )
        print(f"Stage 2 complete. Best model: {s2_path}")
        final_path = s2_path
    else:
        print("No camouflage data found — skipping Stage 2")
        final_path = s1_path

    # Use Stage 1 if Stage 2 degraded multi-class val accuracy by > 2%
    if "stage2" in history and "stage1" in history:
        s1_best = max(e["val_acc"] for e in history["stage1"])
        s2_best = max(e["val_acc"] for e in history["stage2"])
        if s1_best > s2_best + 0.02:
            print(f"\nStage 1 val_acc ({s1_best:.4f}) > Stage 2 ({s2_best:.4f}) — using Stage 1")
            model.load_state_dict(torch.load(s1_path, map_location=DEVICE, weights_only=True))

    torch.save(model.state_dict(), models_dir / "final_model.pth")
    with open(models_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nFinal model saved: {models_dir / 'final_model.pth'}")
    print(f"Training history:  {models_dir / 'training_history.json'}")


if __name__ == "__main__":
    main()
