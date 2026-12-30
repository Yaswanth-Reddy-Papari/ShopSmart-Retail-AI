"""Step 2: Real supervised 12-class DistilBERT sequence-classification fine-tuning.

Trains two separate models (title_only and title_plus_description) using ONLY the fixed
training split (72 product families). An internal grouped development split (60 train / 12 dev
families) inside train.csv handles early stopping and checkpoint selection so neither the
external validation split nor the held-out test split is touched during training.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.config import (
    METRICS_DIR,
    MODELS_DIR,
    PRODUCTS_FILE,
    RANDOM_SEED,
    TEST_SPLIT_FILE,
    TRAIN_SPLIT_FILE,
    VAL_SPLIT_FILE,
)
from src.preprocessing import build_input_text

CHECKPOINT_ID = "distilbert-base-uncased"
MAX_LENGTH = 48
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2  # effective batch size = 32
EPOCHS = 5
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
PATIENCE = 2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ProductTextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer: Any, max_length: int) -> None:
        self.encodings = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    pm, rm, f1m, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0
    )
    pw, rw, f1w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), average="weighted", zero_division=0
    )
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(pm), 4),
        "macro_recall": round(float(rm), 4),
        "macro_f1": round(float(f1m), 4),
        "weighted_precision": round(float(pw), 4),
        "weighted_recall": round(float(rw), 4),
        "weighted_f1": round(float(f1w), 4),
    }


def _predict_texts(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_length: int = MAX_LENGTH,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
    probs_mat = np.vstack(all_probs)
    return probs_mat.argmax(axis=1), probs_mat


def _train_one_mode(
    mode: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    labels: list[str],
    label2id: dict[str, int],
    id2label: dict[int, str],
    device: torch.device,
    tokenizer: Any,
    dataset_sha256: str,
) -> dict[str, Any]:
    set_seed(RANDOM_SEED)
    print(f"\n=== SUPERVISED DISTILBERT FINE-TUNING: mode={mode} | device={device} ===", flush=True)

    # Deduplicate to unique titles inside train.csv (504 unique titles across 72 families)
    # so every product variant gets equal gradient weight and training is fast & clean.
    u_tr = train_df.drop_duplicates("title_norm").reset_index(drop=True)
    u_va = val_df.drop_duplicates("title_norm").reset_index(drop=True)
    u_te = test_df.drop_duplicates("title_norm").reset_index(drop=True)

    va_map = val_df["title_norm"].map(u_va.reset_index().set_index("title_norm")["index"]).to_numpy()
    te_map = test_df["title_norm"].map(u_te.reset_index().set_index("title_norm")["index"]).to_numpy()

    # Internal grouped dev split (60 train families / 12 internal dev families) for early stopping ONLY
    sgkf = StratifiedGroupKFold(n_splits=6)
    inner_tr_idx, inner_dev_idx = next(sgkf.split(u_tr, u_tr["category"], u_tr["family_id"]))
    in_tr = u_tr.iloc[inner_tr_idx].reset_index(drop=True)
    in_dev = u_tr.iloc[inner_dev_idx].reset_index(drop=True)
    print(
        f"  Internal train: {len(in_tr)} unique titles ({in_tr['family_id'].nunique()} families) | "
        f"Internal dev: {len(in_dev)} unique titles ({in_dev['family_id'].nunique()} families)",
        flush=True,
    )

    tr_texts = build_input_text(in_tr["product_title_clean"], in_tr["description_clean"], mode=mode)
    tr_y = [label2id[c] for c in in_tr["category"]]
    dev_texts = build_input_text(in_dev["product_title_clean"], in_dev["description_clean"], mode=mode)
    dev_y = np.array([label2id[c] for c in in_dev["category"]])

    # Compute balanced class weights for CrossEntropyLoss (handles Pet Supplies 380 vs 420 modestly)
    counts = np.bincount(tr_y, minlength=len(labels)).astype(np.float32)
    class_weights = len(tr_y) / (len(labels) * np.maximum(counts, 1.0))
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    ds_train = ProductTextDataset(tr_texts, tr_y, tokenizer, MAX_LENGTH)
    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT_ID,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = max(1, (len(dl_train) * EPOCHS) // GRAD_ACCUM_STEPS)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor)

    best_dev_loss = float("inf")
    best_dev_acc = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        for step, batch in enumerate(dl_train, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = criterion(logits, batch["labels"]) / GRAD_ACCUM_STEPS
            loss.backward()
            running_loss += float(loss.item()) * GRAD_ACCUM_STEPS
            if step % GRAD_ACCUM_STEPS == 0 or step == len(dl_train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        # Evaluate on internal dev split for early stopping
        model.eval()
        with torch.no_grad():
            enc_dev = tokenizer(dev_texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            enc_dev = {k: v.to(device) for k, v in enc_dev.items()}
            dev_logits = model(**enc_dev).logits
            dev_loss = float(criterion(dev_logits, torch.tensor(dev_y, dtype=torch.long, device=device)).item())
            dev_preds = dev_logits.argmax(dim=-1).cpu().numpy()
            dev_acc = float(accuracy_score(dev_y, dev_preds))

        avg_tr_loss = running_loss / max(1, len(dl_train))
        history.append({
            "epoch": epoch,
            "train_loss": round(avg_tr_loss, 4),
            "internal_dev_loss": round(dev_loss, 4),
            "internal_dev_acc": round(dev_acc, 4),
        })
        print(
            f"  Epoch {epoch}/{EPOCHS} | tr_loss={avg_tr_loss:.4f} | dev_loss={dev_loss:.4f} | dev_acc={dev_acc*100:.2f}%",
            flush=True,
        )

        # Select best checkpoint by internal dev accuracy (tie-break by lower loss)
        if (dev_acc > best_dev_acc) or (np.isclose(dev_acc, best_dev_acc) and dev_loss < best_dev_loss):
            best_dev_acc = dev_acc
            best_dev_loss = dev_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).", flush=True)
                break

    train_dur = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)

    # Save checkpoint reproducibly
    save_dir = MODELS_DIR / f"distilbert_supervised_{mode}"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    # Evaluate on full external validation split (row-level + family-level)
    va_texts = build_input_text(u_va["product_title_clean"], u_va["description_clean"], mode=mode)
    va_pred_u, va_proba_u = _predict_texts(model, tokenizer, va_texts, device)
    va_pred_full = va_pred_u[va_map]
    va_y_full = np.array([label2id[c] for c in val_df["category"]])
    val_m = _eval_metrics(va_y_full, va_pred_full, len(labels))

    val_tmp = val_df[["family_id", "category"]].copy()
    val_tmp["pred"] = [id2label[int(i)] for i in va_pred_full]
    val_fam_acc = float(
        val_tmp.groupby("family_id")
        .agg(t=("category", "first"), p=("pred", lambda s: s.mode().iloc[0]))
        .eval("t == p")
        .mean()
    )

    # Check inference once on the previously exposed test set ONLY for transparent logging
    # (NOT used for hyperparameter tuning or model selection!)
    te_texts = build_input_text(u_te["product_title_clean"], u_te["description_clean"], mode=mode)
    te_pred_u, _ = _predict_texts(model, tokenizer, te_texts, device)
    te_pred_full = te_pred_u[te_map]
    te_y_full = np.array([label2id[c] for c in test_df["category"]])
    test_m = _eval_metrics(te_y_full, te_pred_full, len(labels))

    # Latency measurement (single item CPU)
    sample_txt = ["Wireless Bluetooth Headphones. Over-ear noise cancelling."] if mode == "title_plus_description" else ["Wireless Bluetooth Headphones"]
    _ = _predict_texts(model, tokenizer, sample_txt, device)
    lats = []
    for _ in range(5):
        s0 = time.perf_counter()
        _ = _predict_texts(model, tokenizer, sample_txt, device)
        lats.append((time.perf_counter() - s0) * 1000.0)

    print(
        f"  DONE {mode}: best_ep={best_epoch}, val_acc={val_m['accuracy']*100:.2f}% "
        f"(fam={val_fam_acc*100:.2f}%), val_macro_F1={val_m['macro_f1']:.4f}, "
        f"prev_test_acc={test_m['accuracy']*100:.2f}%, train_time={train_dur:.1f}s",
        flush=True,
    )

    return {
        "experiment_id": f"EXP-DBERT-SUP-{'TD' if mode == 'title_plus_description' else 'TO'}",
        "mode": mode,
        "checkpoint": CHECKPOINT_ID,
        "dataset_sha256": dataset_sha256,
        "split_version": "group_family_60_20_20_seed42",
        "device": str(device),
        "hyperparameters": {
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "grad_accum_steps": GRAD_ACCUM_STEPS,
            "effective_batch_size": BATCH_SIZE * GRAD_ACCUM_STEPS,
            "epochs_max": EPOCHS,
            "best_epoch": best_epoch,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "patience": PATIENCE,
            "class_weighted_loss": True,
            "early_stopping_split": "internal_grouped_60_12_within_train_only",
        },
        "seed": RANDOM_SEED,
        "internal_dev_accuracy": round(best_dev_acc, 4),
        "internal_dev_loss": round(best_dev_loss, 4),
        "val_metrics": val_m,
        "val_family_accuracy": round(val_fam_acc, 4),
        "previously_exposed_test_metrics_log_only": test_m,
        "train_duration_seconds": round(train_dur, 2),
        "median_single_inference_ms": round(float(np.median(lats)), 2),
        "artifact_path": str(save_dir.relative_to(MODELS_DIR.parent)),
        "epoch_history": history,
        "val_predictions": [id2label[int(i)] for i in va_pred_full],
    }


def main() -> None:
    train_df = pd.read_csv(TRAIN_SPLIT_FILE)
    val_df = pd.read_csv(VAL_SPLIT_FILE)
    test_df = pd.read_csv(TEST_SPLIT_FILE)
    labels = sorted(train_df["category"].unique().tolist())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for i, l in enumerate(labels)}
    dataset_sha256 = hashlib.sha256(PRODUCTS_FILE.read_bytes()).hexdigest()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading tokenizer {CHECKPOINT_ID} (device={device}, cuda_available={torch.cuda.is_available()})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_ID)

    results = []
    for mode in ("title_only", "title_plus_description"):
        res = _train_one_mode(
            mode, train_df, val_df, test_df, labels, label2id, id2label, device, tokenizer, dataset_sha256
        )
        results.append(res)

    out_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_family": "DistilBERT Supervised Sequence Classification (12-class)",
        "checkpoint": CHECKPOINT_ID,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_used": str(device),
        "gpu_note": (
            "NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM) detected via nvidia-smi; "
            "isolated venv uses torch 2.5.1+cpu to avoid unnecessary 2.5 GB CUDA wheel download "
            "while cleanly fine-tuning 504 unique training texts on CPU."
        ),
        "experiments": results,
    }
    out_path = METRICS_DIR / "distilbert_supervised_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
