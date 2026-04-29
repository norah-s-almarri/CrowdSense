"""
train.py — Crowd Emotion Recognition Training

Dataset: 300 videos, flat layout, no pre-existing split.
    root/
        Positive/  (100 videos)
        Negative/  (100 videos)
        Neutral/   (100 videos)

Split protocol
──────────────
  Step 0  Preprocess once (preprocess.py)

  Step 1  Hold out 30 videos (10/class) as a locked test set.
          These are NEVER seen during training or CV.
          Indices saved to:  checkpoints/holdout_indices.json

  Step 2  Run 5-fold stratified CV on the remaining 270 videos.
          Each fold: 216 train / 54 val.
          Outputs:   checkpoints/fold{1-5}_{mode}.pt
                     checkpoints/kfold_5_{mode}_summary.json

  Step 3  Train the final model on all 270 videos.
          Output:    checkpoints/best_{mode}.pt

  Step 4  Evaluate once on the 30 held-out videos (evaluate.py).

Usage
─────
  # Steps 1+2 — hold out, then K-fold CV:
  python train.py --mode fusion --cached --cache_dir /path/cache

  # Step 3 — final training on full 270:
  python train.py --mode fusion --cached --cache_dir /path/cache --final

  # (Steps 1-3 in one go, all three modes)
  for mode in face_only body_only fusion; do
      python train.py --mode $mode --cached --cache_dir /path/cache
      python train.py --mode $mode --cached --cache_dir /path/cache --final
  done
"""

import json
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold
import numpy as np

from dataset import (
    FlatCrowdEmotionDataset,
    FlatCachedCrowdEmotionDataset,
    collate_fn,
    EMOTION_CLASSES,
)
from fusion_model import CrowdEmotionModel
from face_model import NUM_CLASSES


# ─────────────────────────────────────────────────────────────────────────────
# Per-mode LR defaults
# ─────────────────────────────────────────────────────────────────────────────
MODE_LR = {
    "face_only": 5e-5,   # CHANGED: 1e-4→5e-5 (EmoNet frozen; only NVPF+GRU+head update)
    "body_only": 1e-4,
    "fusion":    3e-5,   # CHANGED: 5e-5→3e-5 (joint fine-tune; more conservative)
}

DEFAULTS = dict(
    epochs=40,              # CHANGED: 30→40 (more epochs; EmoNet freeze means less overfitting risk)
    batch_size=4,
    weight_decay=1e-3,      # CHANGED: 5e-4→1e-3 (stronger regularisation for small dataset)
    patience=10,            # CHANGED: 8→10 (give models more time before early stop)
    label_smoothing=0.15,   # CHANGED: 0.2→0.15 (slightly less smoothing; pretrained face head is already calibrated)
    lambda_init=0.1,        # body path is much stronger; start face-weight very low
    dropout=0.4,
    n_holdout=20,           # videos per class held out as test set
    kfold=5,
)


# ─────────────────────────────────────────────────────────────────────────────
# Freeze helpers
# ─────────────────────────────────────────────────────────────────────────────
def apply_mode_freezes(model, args):
    """Freeze path-level and optionally backbone weights."""
    if args.mode == "face_only":
        for p in model.body_path.parameters():
            p.requires_grad_(False)
    elif args.mode == "body_only":
        for p in model.face_path.parameters():
            p.requires_grad_(False)

    # Freeze EmoNet backbone — only NVPF + GRU + head train
    if getattr(args, "freeze_emonet", False) and args.mode in ("face_only", "fusion"):
        for p in model.face_path.emonet.parameters():
            p.requires_grad_(False)
        frozen = sum(p.numel() for p in model.face_path.emonet.parameters())
        print(f"  [EmoNet] Backbone frozen ({frozen:,} params). "
              f"Only NVPF + GRU + head will be updated.")

    # Freeze ResNet-18 backbone in body path — only ContIn + GRU + head train
    if getattr(args, "freeze_body", False) and args.mode in ("body_only", "fusion"):
        body = model.body_path.pas_resnet
        for part in [body.stem, body.layer1, body.layer2, body.layer3, body.layer4]:
            for p in part.parameters():
                p.requires_grad_(False)
        frozen = sum(
            p.numel() for part in
            [body.stem, body.layer1, body.layer2, body.layer3, body.layer4]
            for p in part.parameters()
        )
        print(f"  [BodyNet] ResNet-18 backbone frozen ({frozen:,} params). "
              f"Only ContIn + fc_feat + GRU + head will be updated.")


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_per_class = f1_score(
        y_true,
        y_pred,
        average=None,
        labels=list(range(NUM_CLASSES)),
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "f1_per_class": {
            EMOTION_CLASSES[i]: float(f1_per_class[i]) for i in range(NUM_CLASSES)
        },
        "confusion_matrix": cm.tolist(),
    }


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def forward_batch(model: CrowdEmotionModel, batch: dict, mode: str) -> dict:
    if mode == "face_only":
        return model.forward_face_only(batch)
    if mode == "body_only":
        return model.forward_body_only(batch)
    return model(batch)


def print_metrics(tag: str, m: dict):
    print(f"\n  [{tag}]")
    if "loss" in m:
        print(f"    Loss      : {m['loss']:.4f}")
    print(f"    Accuracy  : {m['accuracy']*100:.2f}%")
    print(f"    Precision : {m['precision']*100:.2f}%  (macro)")
    print(f"    Recall    : {m['recall']*100:.2f}%  (macro)")
    print(f"    F1        : {m['f1']*100:.2f}%  (macro)")
    for cls, f1v in m["f1_per_class"].items():
        print(f"      {cls:<12}: F1={f1v*100:.2f}%")
    cm = np.array(m["confusion_matrix"])
    header = "  ".join(f"{c[:3]:>5}" for c in EMOTION_CLASSES)
    print(f"    Confusion Matrix:\n      {'':12} {header}")
    for i, row in enumerate(cm):
        print(
            f"      {EMOTION_CLASSES[i][:12]:<12} "
            f"{'  '.join(f'{v:>5}' for v in row)}"
        )


def build_model(args: argparse.Namespace, device: torch.device) -> CrowdEmotionModel:
    model = CrowdEmotionModel(
        face_feat_dim=args.face_dim,
        body_feat_dim=args.body_dim,
        gru_hidden=args.gru_hidden,
        num_classes=NUM_CLASSES,
        lambda_init=args.lambda_init,
        dropout=args.dropout,
    ).to(device)

    # Load pretrained EmoNet weights if provided (from pretrain.py)
    if getattr(args, "emonet_weights", None):
        emonet_path = Path(args.emonet_weights)
        if not emonet_path.exists():
            raise FileNotFoundError(f"--emonet_weights not found: {emonet_path}")
        state = torch.load(emonet_path, map_location=device, weights_only=True)

        # If pretrained with 3 classes (matches our task), load fc_cls too.
        # If pretrained with more classes (old 7-class run), discard fc_cls.
        fc_cls_w = state.get("fc_cls.weight")
        if fc_cls_w is not None and fc_cls_w.shape[0] != NUM_CLASSES:
            state = {k: v for k, v in state.items() if not k.startswith("fc_cls")}
            print(f"\n  [EmoNet] Loaded pretrained weights from {emonet_path}")
            print(f"           fc_cls discarded (pretrained on "
                  f"{fc_cls_w.shape[0]} classes, task has {NUM_CLASSES})")
        else:
            print(f"\n  [EmoNet] Loaded pretrained weights from {emonet_path}")
            print(f"           fc_cls included (pretrained on {NUM_CLASSES} classes ✓)")

        missing, unexpected = model.face_path.emonet.load_state_dict(
            state, strict=False)
        if missing:
            print(f"           Missing  (re-init): {missing}")
        if unexpected:
            print(f"           Unexpected (ignored): {unexpected}")
        print()

    return model


def make_loaders(train_ds, val_ds, args: argparse.Namespace, device: torch.device):
    pin = device.type == "cuda"
    return (
        DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=pin,
        ),
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=pin,
        ),
    )


def load_flat_dataset(args: argparse.Namespace, augment: bool = False):
    if args.cached:
        return FlatCachedCrowdEmotionDataset(cache_dir=args.cache_dir,
                                             augment=augment)
    if not args.root:
        raise ValueError("--root is required when --cached is not set.")
    return FlatCrowdEmotionDataset(
        root=args.root,
        fps=args.fps,
        max_frames=args.max_frames,
        use_detectors=not args.no_detectors,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Stratified holdout split
# ─────────────────────────────────────────────────────────────────────────────
def make_holdout_split(
    labels_all: np.ndarray,
    n_per_class: int,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """
    Randomly hold out exactly `n_per_class` videos per class.

    Returns
    ───────
    holdout_idx  : list of ints  — locked test set  (n_per_class × n_classes)
    trainval_idx : list of ints  — remaining pool for CV + final training
    """
    rng = np.random.default_rng(seed)
    holdout_idx, trainval_idx = [], []

    for cls_id in range(NUM_CLASSES):
        cls_positions = np.where(labels_all == cls_id)[0]
        chosen = rng.choice(cls_positions, size=n_per_class, replace=False)
        chosen_set = set(chosen.tolist())
        holdout_idx.extend(chosen.tolist())
        trainval_idx.extend(i for i in cls_positions if i not in chosen_set)

    # Sort + cast to native Python int for JSON compatibility
    holdout_idx = [int(x) for x in sorted(holdout_idx)]
    trainval_idx = [int(x) for x in sorted(trainval_idx)]
    return holdout_idx, trainval_idx


def load_or_create_holdout(
    args: argparse.Namespace,
    labels_all: np.ndarray,
) -> tuple[list[int], list[int]]:
    """
    Load an existing holdout split from disk, or create and save a new one.

    The split file lives at  {save_dir}/holdout_indices.json  so that
    every subsequent run (different modes, re-runs) uses exactly the same
    30 held-out videos.
    """
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    split_path = save_dir / "holdout_indices.json"

    if split_path.exists():
        with open(split_path) as f:
            saved = json.load(f)
        holdout_idx = [int(x) for x in saved["holdout_idx"]]
        trainval_idx = [int(x) for x in saved["trainval_idx"]]
        print(f"  [Split] Loaded existing holdout split from {split_path}")
    else:
        holdout_idx, trainval_idx = make_holdout_split(
            labels_all,
            n_per_class=args.n_holdout,
            seed=42,
        )
        with open(split_path, "w") as f:
            json.dump(
                {
                    "holdout_idx": [int(x) for x in holdout_idx],
                    "trainval_idx": [int(x) for x in trainval_idx],
                    "n_holdout_per_class": int(args.n_holdout),
                    "total_holdout": int(len(holdout_idx)),
                    "total_trainval": int(len(trainval_idx)),
                },
                f,
                indent=2,
            )
        print(f"  [Split] Created new holdout split → {split_path}")

    return holdout_idx, trainval_idx


# ─────────────────────────────────────────────────────────────────────────────
# Core single-split training loop
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device, mode, epoch) -> dict:
    model.train()
    total_loss, n_samples = 0.0, 0
    all_preds, all_labels = [], []
    n_steps = len(loader)
    log_every = max(1, n_steps // 4)

    for step, batch in enumerate(loader):
        batch = move_batch(batch, device)
        labels = batch["label"]
        optimizer.zero_grad()
        output = forward_batch(model, batch, mode)
        loss = criterion(output["logits_fused"], labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        n_samples += bs
        all_preds.extend(output["pred"].cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

        if (step + 1) % log_every == 0:
            print(f"    step {step+1}/{n_steps}  loss={total_loss/n_samples:.4f}")

    m = compute_metrics(all_labels, all_preds)
    m["loss"] = total_loss / n_samples
    return m


@torch.no_grad()
def validate(model, loader, criterion, device, mode) -> dict:
    model.eval()
    total_loss, n_samples = 0.0, 0
    all_preds, all_labels = [], []

    for batch in loader:
        batch = move_batch(batch, device)
        labels = batch["label"]
        output = forward_batch(model, batch, mode)
        loss = criterion(output["logits_fused"], labels)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        n_samples += bs
        all_preds.extend(output["pred"].cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    m = compute_metrics(all_labels, all_preds)
    m["loss"] = total_loss / n_samples
    return m


def run_split(
    args: argparse.Namespace,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    save_tag: str,
) -> tuple[list[dict], float]:
    """Train + early-stop on one data split. Returns (history, best_val_f1)."""
    model = build_model(args, device)
    apply_mode_freezes(model, args)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Trainable parameters : {trainable:,}")

    effective_lr = args.lr if args.lr is not None else MODE_LR[args.mode]
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=effective_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = save_dir / f"{save_tag}.pt"

    best_f1, patience_count = 0.0, 0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        print(f"\n{'─'*60}")
        print(
            f"  Epoch {epoch}/{args.epochs}  "
            f"(mode={args.mode}  LR={scheduler.get_last_lr()[0]:.2e})"
        )

        train_m = train_one_epoch(
            model, train_loader, optimizer, criterion, device, args.mode, epoch
        )
        val_m = validate(model, val_loader, criterion, device, args.mode)
        scheduler.step()

        print(f"  ⏱  {time.time()-t0:.1f}s")
        print_metrics("TRAIN", train_m)
        print_metrics("VAL  ", val_m)
        if args.mode == "fusion":
            print(f"\n  Fusion λ = {model.lambda_val.item():.4f}")

        if val_m["f1"] > best_f1:
            best_f1, patience_count = val_m["f1"], 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_metrics": val_m,
                    "args": vars(args),
                },
                best_ckpt,
            )
            print(f"\n  ✓ New best  (val F1={best_f1*100:.2f}%  epoch={epoch})")
        else:
            patience_count += 1
            print(f"\n  No improvement  (patience {patience_count}/{args.patience})")
            if patience_count >= args.patience:
                print(
                    f"\n  ⏹  Early stopping at epoch {epoch}.  "
                    f"Best val F1 = {best_f1*100:.2f}%"
                )
                history.append({"epoch": epoch, "train": train_m, "val": val_m})
                break

        history.append({"epoch": epoch, "train": train_m, "val": val_m})

    return history, best_f1


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — 5-fold CV on the 270-video trainval pool
# ─────────────────────────────────────────────────────────────────────────────
def run_kfold_cv(
    args: argparse.Namespace,
    train_ds,
    val_ds,
    trainval_idx: list[int],
    labels_all: np.ndarray,
    device: torch.device,
) -> dict:
    """
    Stratified K-fold CV on the 270-video trainval pool.

    The 30-video holdout set is NEVER touched here.

    Returns the summary dict (also saved to disk).
    """
    k = args.kfold
    tv_labels = labels_all[trainval_idx]
    tv_index_arr = np.array(trainval_idx)

    effective_lr = args.lr if args.lr is not None else MODE_LR[args.mode]

    print(f"\n{'='*60}")
    print(f"  K-Fold CV on trainval pool  ({len(trainval_idx)} videos)")
    print(f"  Mode            : {args.mode}")
    print(
        f"  Folds           : {k}  "
        f"(~{len(trainval_idx)//k} val  /  "
        f"~{len(trainval_idx)-len(trainval_idx)//k} train per fold)"
    )
    print(f"  LR              : {effective_lr:.1e}")
    print(f"  Label smoothing : {args.label_smoothing}")
    print(f"  Lambda init     : {args.lambda_init}")
    print(f"  Dropout         : {args.dropout}")
    print(f"{'='*60}\n")

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    fold_f1s = []
    fold_data = []

    for fold_idx, (tv_train_pos, tv_val_pos) in enumerate(
        skf.split(np.zeros(len(trainval_idx)), tv_labels), start=1
    ):
        # Map local positions back to full-dataset indices
        fold_train_idx = [int(x) for x in tv_index_arr[tv_train_pos].tolist()]
        fold_val_idx = [int(x) for x in tv_index_arr[tv_val_pos].tolist()]

        val_labels_fold = labels_all[fold_val_idx]
        unique, cnts = np.unique(val_labels_fold, return_counts=True)
        dist_str = "  ".join(f"{EMOTION_CLASSES[u]}={c}" for u, c in zip(unique, cnts))

        print(f"\n{'='*60}")
        print(
            f"  FOLD {fold_idx}/{k}   "
            f"train={len(fold_train_idx)}  val={len(fold_val_idx)}"
        )
        print(f"  Val class dist : {dist_str}")
        print(f"{'='*60}")

        train_loader, val_loader = make_loaders(
            Subset(train_ds, fold_train_idx),
            Subset(val_ds,   fold_val_idx),
            args,
            device,
        )

        history, best_f1 = run_split(
            args,
            train_loader,
            val_loader,
            device,
            save_tag=f"fold{fold_idx}_{args.mode}",
        )

        fold_f1s.append(float(best_f1))
        fold_data.append(
            {
                "fold": int(fold_idx),
                "best_f1": float(best_f1),
                "train_idx": [int(x) for x in fold_train_idx],
                "val_idx": [int(x) for x in fold_val_idx],
                "history": history,
            }
        )
        print(f"\n  Fold {fold_idx} best val F1 : {best_f1*100:.2f}%")

    # ── Summary ───────────────────────────────────────────────────────────────
    mean_f1 = float(np.mean(fold_f1s))
    std_f1 = float(np.std(fold_f1s))
    best_fold = int(np.argmax(fold_f1s)) + 1

    print(f"\n{'='*60}")
    print(f"  {k}-FOLD CV SUMMARY  (mode={args.mode})")
    print(f"{'='*60}")
    for i, f1 in enumerate(fold_f1s, 1):
        marker = " ←best" if i == best_fold else ""
        print(f"    Fold {i}  :  {f1*100:.2f}%{marker}")
    print(f"  {'─'*38}")
    print(f"    Mean F1  :  {mean_f1*100:.2f}%")
    print(f"    Std  F1  :  {std_f1*100:.2f}%")
    print(f"{'='*60}")
    print(
        f"\n  Next: run with --final to train on all 270 videos → best_{args.mode}.pt"
    )

    summary = {
        "mode": args.mode,
        "k": int(k),
        "mean_f1": float(mean_f1),
        "std_f1": float(std_f1),
        "fold_f1s": [float(x) for x in fold_f1s],
        "best_fold": int(best_fold),
        "trainval_size": int(len(trainval_idx)),
        "folds": fold_data,
        "hyperparams": {
            "batch_size": int(args.batch_size),
            "lr": float(effective_lr),
            "weight_decay": float(args.weight_decay),
            "label_smoothing": float(args.label_smoothing),
            "lambda_init": float(args.lambda_init),
            "dropout": float(args.dropout),
            "epochs": int(args.epochs),
            "patience": int(args.patience),
        },
    }

    save_dir = Path(args.save_dir)
    summary_path = save_dir / f"kfold_{k}_{args.mode}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  K-fold summary saved → {summary_path}\n")
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Final model trained on ALL 270 trainval videos
# ─────────────────────────────────────────────────────────────────────────────
def run_final_training(
    args: argparse.Namespace,
    train_ds,
    trainval_idx: list[int],
    labels_all: np.ndarray,
    device: torch.device,
) -> dict:
    """
    Train the deployment model on the full 270-video trainval pool.

    There is no val set here — we train for a fixed number of epochs
    determined by the median early-stopping epoch across the K folds
    (read from the CV summary JSON).  This avoids wasting data on a
    validation split and avoids overfitting the epoch count.

    The 30-video holdout remains LOCKED and is NOT used here.
    """
    save_dir = Path(args.save_dir)
    summary_path = save_dir / f"kfold_{args.kfold}_{args.mode}_summary.json"

    # Determine training duration from CV summary if available
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        # Median of best epochs across folds (robust to outliers)
        best_epochs = []
        for fold in summary["folds"]:
            if fold["history"]:
                best_epochs.append(int(fold["history"][-1]["epoch"]))
        if best_epochs:
            final_epochs = int(np.median(best_epochs))
            print(
                f"  [Final] Using median CV epoch count: "
                f"{final_epochs}  (from {best_epochs})"
            )
        else:
            final_epochs = int(args.epochs)
    else:
        final_epochs = int(args.epochs)
        print(f"  [Final] No CV summary found — using --epochs {final_epochs}")

    effective_lr = args.lr if args.lr is not None else MODE_LR[args.mode]

    print(f"\n{'='*60}")
    print(f"  Final Training on full trainval pool")
    print(f"  Mode            : {args.mode}")
    print(f"  Training videos : {len(trainval_idx)}")
    print(f"  Epochs          : {final_epochs}  (from CV median)")
    print(f"  LR              : {effective_lr:.1e}")
    print(f"  Label smoothing : {args.label_smoothing}")
    print(f"  Lambda init     : {args.lambda_init}")
    print(f"  Dropout         : {args.dropout}")
    print(f"{'='*60}\n")

    # Build loader over full trainval pool (no val split, augmentation on)
    final_subset = Subset(train_ds, trainval_idx)
    train_loader = DataLoader(
        final_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(args, device)
    apply_mode_freezes(model, args)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters : {trainable:,}\n")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=effective_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=final_epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_ckpt = save_dir / f"best_{args.mode}.pt"
    history = []

    for epoch in range(1, final_epochs + 1):
        t0 = time.time()
        print(f"\n{'─'*60}")
        print(f"  Epoch {epoch}/{final_epochs}  (LR={scheduler.get_last_lr()[0]:.2e})")

        train_m = train_one_epoch(
            model, train_loader, optimizer, criterion, device, args.mode, epoch
        )
        scheduler.step()

        print(f"  ⏱  {time.time()-t0:.1f}s")
        print_metrics("TRAIN", train_m)
        if args.mode == "fusion":
            print(f"\n  Fusion λ = {model.lambda_val.item():.4f}")

        history.append({"epoch": int(epoch), "train": train_m})

    # Save final checkpoint (last epoch — no val-based selection)
    torch.save(
        {
            "epoch": int(final_epochs),
            "model_state": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "train_metrics": history[-1]["train"],
            "args": vars(args),
        },
        best_ckpt,
    )

    history_path = save_dir / f"history_final_{args.mode}.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Final training complete.")
    print(f"  Checkpoint : {best_ckpt}")
    print(f"  History    : {history_path}")
    print(f"\n  ⚠  Now evaluate ONCE on the 30-video holdout set with evaluate.py")
    print(f"{'='*60}\n")
    return history


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────
def main(args: argparse.Namespace):
    device = get_device()
    print(f"\n  Device : {device}")

    # ── Load full 300-video dataset (two instances: aug for train, clean for val)
    train_ds   = load_flat_dataset(args, augment=True)
    val_ds     = load_flat_dataset(args, augment=False)
    labels_all = np.array([s[1] for s in val_ds.samples])

    n_total = len(val_ds)
    unique, counts = np.unique(labels_all, return_counts=True)
    dist_str = "  ".join(f"{EMOTION_CLASSES[u]}={c}" for u, c in zip(unique, counts))
    print(f"\n  Full dataset : {n_total} videos  ({dist_str})")

    # ── Step 1: hold out 30 videos (10/class) — done once, shared across modes
    holdout_idx, trainval_idx = load_or_create_holdout(args, labels_all)

    tv_labels = labels_all[trainval_idx]
    ho_labels = labels_all[holdout_idx]
    _, tv_cnts = np.unique(tv_labels, return_counts=True)
    _, ho_cnts = np.unique(ho_labels, return_counts=True)
    print(
        f"  Trainval     : {len(trainval_idx)} videos  "
        f"({' / '.join(str(c) for c in tv_cnts)} per class)"
    )
    print(
        f"  Holdout test : {len(holdout_idx)} videos  "
        f"({' / '.join(str(c) for c in ho_cnts)} per class)  [LOCKED]\n"
    )

    if args.final:
        # ── Step 3: train final model on all 270 ─────────────────────────────
        run_final_training(args, train_ds, trainval_idx, labels_all, device)
    else:
        # ── Step 2: 5-fold CV on 270 ─────────────────────────────────────────
        run_kfold_cv(args, train_ds, val_ds, trainval_idx, labels_all, device)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Crowd Emotion Recognition — holdout + K-fold + final training"
    )

    # ── Data ──────────────────────────────────────────────────────────────────
    p.add_argument(
        "--root",
        type=str,
        default=None,
        help="Flat data root with Positive/, Negative/, Neutral/.",
    )
    p.add_argument(
        "--cached",
        action="store_true",
        help="Load from .pt cache (run preprocess.py first).",
    )
    p.add_argument("--cache_dir", type=str, default="cache")
    p.add_argument("--no_detectors", action="store_true")

    # ── Mode & phase ──────────────────────────────────────────────────────────
    p.add_argument(
        "--mode",
        type=str,
        default="fusion",
        choices=["fusion", "face_only", "body_only"],
    )
    p.add_argument(
        "--final",
        action="store_true",
        help="Run Step 3 (final training on 270 videos). "
        "Default (no flag): run Step 2 (K-fold CV).",
    )

    # ── Split ─────────────────────────────────────────────────────────────────
    p.add_argument(
        "--n_holdout",
        type=int,
        default=DEFAULTS["n_holdout"],
        help="Videos per class to hold out as locked test set (default=20).",
    )
    p.add_argument(
        "--kfold",
        type=int,
        default=DEFAULTS["kfold"],
        help="Number of CV folds (default=5).",
    )

    # ── Hyperparameters ───────────────────────────────────────────────────────
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--batch_size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override LR. Default: 1e-4 (face/body), 5e-5 (fusion).",
    )
    p.add_argument("--weight_decay", type=float, default=DEFAULTS["weight_decay"])
    p.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    p.add_argument(
        "--label_smoothing",
        type=float,
        default=DEFAULTS["label_smoothing"],
    )
    p.add_argument("--lambda_init", type=float, default=DEFAULTS["lambda_init"])
    p.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])

    # ── Architecture ──────────────────────────────────────────────────────────
    p.add_argument("--face_dim", type=int, default=512)
    p.add_argument("--body_dim", type=int, default=512)
    p.add_argument("--gru_hidden", type=int, default=256)
    p.add_argument("--emonet_weights", type=str, default=None,
                   help="Path to pretrained EmoNet weights from pretrain.py. "
                        "If pretrained on 3 classes, fc_cls also loads. "
                        "If pretrained on N≠3 classes, fc_cls is discarded.")
    p.add_argument("--freeze_emonet", action="store_true",
                   help="Freeze EmoNet backbone during video training. "
                        "Only NVPF + GRU + head are updated. "
                        "Strongly recommended when using --emonet_weights "
                        "on small datasets (prevents overfitting).")
    p.add_argument("--freeze_body", action="store_true",
                   help="Freeze ResNet-18 backbone in body path. "
                        "Only ContIn + fc_feat + GRU + head are updated. "
                        "Recommended with ImageNet pretrained weights "
                        "on small datasets (prevents overfitting).")

    # ── DataLoader ────────────────────────────────────────────────────────────
    p.add_argument("--fps", type=int, default=2)          # CHANGED: 4→2 (matches dataset.py FPS_SAMPLE=2)
    p.add_argument("--max_frames", type=int, default=16)  # CHANGED: 32→16 (matches dataset.py MAX_FRAMES=16)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--save_dir", type=str, default="checkpoints")

    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())