"""
train_classifier_v3.py — Universal Option A Fine-Tuning & Calibration Script for FNDS.

Supports:
  - Any HuggingFace sequence classifier (xlm-roberta-large 560M, roberta-large 355M, deberta-v3-large, etc.)
  - Native Apple Silicon MPS, NVIDIA CUDA (Google Colab T4/L4/A100), and CPU
  - LoRA (PEFT) fast memory-safe fine-tuning with automatic weight merging (zero runtime overhead)
  - Full fine-tuning mode for cloud GPUs (--full_ft)
  - Dynamic padding via DataCollatorWithPadding (3x-5x faster than fixed 512 padding)
  - Class-weighted CrossEntropyLoss + label smoothing + cosine LR + gradient clipping
  - Post-hoc LBFGS (strong_wolfe) Temperature Calibration + Macro-F1 Optimal Threshold Sweep
  - --calibrate_only mode to recalibrate an existing saved model without retraining weights

Usage:
  # 1) Recalibrate existing RoBERTa-Large (355M) on fresh val/test splits:
  python training_scripts_backup/train_classifier_v3.py --calibrate_only \
      --model_name models/roberta_fakenews --output_dir models/roberta_fakenews \
      --temp_path models/temperature.json --thresh_path models/optimal_threshold.json

  # 2) Train XLM-RoBERTa-Large (560M) via LoRA on Apple M5 MPS or Colab GPU:
  python training_scripts_backup/train_classifier_v3.py \
      --model_name FacebookAI/xlm-roberta-large \
      --output_dir models/xlm_roberta_fakenews \
      --use_lora --epochs 3 --max_len 256 --max_train_samples 12000
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "data" / "processed_v4"


def detect_device(override: str = "") -> torch.device:
    ov = (override or os.getenv("FNDS_DEVICE", "")).strip().lower()
    if ov == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if ov == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if ov == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DynamicNewsDataset(Dataset):
    """Tokenizes on the fly WITHOUT padding to max_len (dynamic padding happens per batch)."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 256):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding=False,
        )
        enc["labels"] = self.labels[idx]
        return enc


def compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro")),
        "f1_weighted": float(f1_score(labels, preds, average="weighted")),
        "precision": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
    }


class WeightedTrainer(Trainer):
    """Class-weighted CrossEntropyLoss with label smoothing."""

    def __init__(self, class_weights: torch.Tensor | None = None, **kwargs):
        super().__init__(**kwargs)
        self._class_weights = class_weights
        # Ensure Trainer divides micro-batch mean loss by gradient_accumulation_steps
        # cleanly across both transformers 4.x and 5.x (prevents 4x loss/grad inflation).
        self.model_accepts_loss_kwargs = False
        if hasattr(self, "loss_is_scaled_for_ga"):
            self.loss_is_scaled_for_ga = False

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        ls = float(getattr(self.args, "label_smoothing_factor", 0.0) or 0.0)
        weight = self._class_weights.to(logits.device) if self._class_weights is not None else None
        loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=ls)
        loss = loss_fn(logits.float(), labels)
        return (loss, outputs) if return_outputs else loss


def _has_native_bf16(device: torch.device) -> bool:
    """True only on Ampere+ (SM >= 8.0) GPUs with native BF16/TF32 (never Turing T4 emulation)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(0)
        if major < 8:
            return False
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


class TemperatureScaler(nn.Module):
    """Smooth bounded temperature scaling in (min_temp, max_temp) safe for LBFGS strong_wolfe."""

    def __init__(self, init_temp: float = 1.2, min_temp: float = 0.5, max_temp: float = 5.0):
        super().__init__()
        self.min_temp = float(min_temp)
        self.max_temp = float(max_temp)
        p = min(max((float(init_temp) - self.min_temp) / (self.max_temp - self.min_temp), 1e-4), 1.0 - 1e-4)
        init_raw = float(np.log(p / (1.0 - p)))
        self.raw_temp = nn.Parameter(torch.tensor([init_raw], dtype=torch.float32))

    @property
    def temperature(self) -> torch.Tensor:
        return self.min_temp + (self.max_temp - self.min_temp) * torch.sigmoid(self.raw_temp)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature


def _resolve_fake_index_for_eval(model) -> int:
    """Resolve Fake class index from model.config.id2label (defaults to canonical 1)."""
    id2label = getattr(getattr(model, "config", None), "id2label", None)
    if isinstance(id2label, dict):
        for k, v in id2label.items():
            if "fake" in str(v).lower():
                try:
                    return int(k)
                except (TypeError, ValueError):
                    pass
    return 1


def collect_logits(model, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits = []
    all_labels = []
    use_cuda_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if _has_native_bf16(device) else torch.float16
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels")
            inputs = {k: v.to(device) for k, v in batch.items()}
            if use_cuda_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(**inputs)
            else:
                out = model(**inputs)
            logits_fp32 = out.logits.float()
            if not torch.isfinite(logits_fp32).all():
                print("  ⚠️ Non-finite logits detected in collect_logits; retrying batch in float32...")
                model.float()
                use_cuda_amp = False
                out = model(**inputs)
                logits_fp32 = out.logits.float()
            all_logits.append(logits_fp32.cpu())
            all_labels.append(labels.cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def calibrate_and_find_threshold(
    model,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[float, dict]:
    """Run LBFGS strong_wolfe temperature scaling + Macro-F1 threshold sweep on val logits."""
    print("\n  Collecting validation logits for calibration & threshold sweep...")
    logits_cpu, labels_cpu = collect_logits(model, val_loader, device)

    # Fit smooth bounded temperature on CPU fp32 (deterministic & avoids MPS LBFGS quirks)
    scaler = TemperatureScaler(init_temp=1.2, min_temp=0.5, max_temp=5.0)
    optimizer = optim.LBFGS(
        [scaler.raw_temp],
        lr=0.25,
        max_iter=50,
        line_search_fn="strong_wolfe",
    )
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = criterion(scaler(logits_cpu), labels_cpu)
        loss.backward()
        return loss

    optimizer.step(closure)
    temp_val = float(scaler.temperature.detach().item())
    if not np.isfinite(temp_val) or temp_val <= 0:
        temp_val = 1.0
    print(f"  Calibrated Temperature: {temp_val:.4f}")

    # Sweep thresholds on calibrated Fake probabilities (respecting model.config.id2label)
    fake_idx = _resolve_fake_index_for_eval(model)
    with torch.no_grad():
        cal_probs = torch.softmax(logits_cpu / temp_val, dim=-1)[:, fake_idx].numpy()
    y_true = labels_cpu.numpy()

    std_preds = (cal_probs >= 0.50).astype(int)
    std_acc = float(accuracy_score(y_true, std_preds))
    std_f1 = float(f1_score(y_true, std_preds, average="macro"))

    # Find global best threshold in [0.40, 0.60], then adopt iff it beats 0.50 by >= +0.5%
    cand_thresh = 0.50
    cand_f1 = std_f1
    cand_acc = std_acc
    for t in np.arange(0.40, 0.61, 0.01):
        preds = (cal_probs >= t).astype(int)
        f1 = float(f1_score(y_true, preds, average="macro"))
        acc = float(accuracy_score(y_true, preds))
        if f1 > cand_f1 or (abs(f1 - cand_f1) < 1e-6 and acc > cand_acc):
            cand_f1 = f1
            cand_acc = acc
            cand_thresh = float(round(t, 2))

    if cand_f1 >= std_f1 + 0.005 or (abs(cand_f1 - std_f1) < 1e-5 and cand_acc >= std_acc + 0.005):
        best_thresh, best_f1, best_acc = cand_thresh, cand_f1, cand_acc
    else:
        best_thresh, best_f1, best_acc = 0.50, std_f1, std_acc

    thresh_info = {
        "optimal_threshold": best_thresh,
        "standard_accuracy": round(std_acc, 4),
        "standard_f1_macro": round(std_f1, 4),
        "optimal_accuracy": round(best_acc, 4),
        "optimal_f1_macro": round(best_f1, 4),
        "temperature": round(temp_val, 4),
    }
    print(
        f"  Optimal Threshold: {best_thresh:.2f} "
        f"(Macro-F1: {std_f1:.4f} -> {best_f1:.4f}, Acc: {std_acc:.4f} -> {best_acc:.4f})"
    )
    return temp_val, thresh_info


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10, threshold: float = 0.5) -> float:
    if len(labels) == 0:
        return 0.0
    preds = (probs >= threshold).astype(int)
    confs = np.where(preds == 1, probs, 1.0 - probs)
    accs = (preds == labels).astype(float)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += abs(accs[mask].mean() - confs[mask].mean()) * (mask.sum() / len(labels))
    return float(ece)


def evaluate_split(
    model,
    loader: DataLoader,
    device: torch.device,
    temperature: float,
    threshold: float,
) -> dict:
    logits_cpu, labels_cpu = collect_logits(model, loader, device)
    fake_idx = _resolve_fake_index_for_eval(model)
    with torch.no_grad():
        cal_probs = torch.softmax(logits_cpu / max(temperature, 1e-6), dim=-1)[:, fake_idx].numpy()
    y_true = labels_cpu.numpy()
    preds = (cal_probs >= threshold).astype(int)

    acc = float(accuracy_score(y_true, preds))
    f1_mac = float(f1_score(y_true, preds, average="macro"))
    f1_wt = float(f1_score(y_true, preds, average="weighted"))
    prec = float(precision_score(y_true, preds, average="macro", zero_division=0))
    rec = float(recall_score(y_true, preds, average="macro", zero_division=0))
    fake_rec = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    try:
        auc = float(roc_auc_score(y_true, cal_probs))
    except ValueError:
        auc = 0.0
    ece = compute_ece(cal_probs, y_true, threshold=threshold)
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()

    print("\n  Classification Report (Test):")
    print(classification_report(y_true, preds, target_names=["Real", "Fake"], zero_division=0))
    print(
        f"  Accuracy={acc:.4f} | Macro-F1={f1_mac:.4f} | Fake-Recall={fake_rec:.4f} | "
        f"ROC-AUC={auc:.4f} | ECE={ece:.4f}"
    )
    return {
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_mac, 4),
        "f1_weighted": round(f1_wt, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "fake_recall": round(fake_rec, 4),
        "roc_auc": round(auc, 4),
        "ece": round(ece, 4),
        "confusion_matrix": cm,
        "test_size": int(len(y_true)),
        "temperature": round(temperature, 4),
        "threshold": round(threshold, 4),
    }


def apply_lora_adapter(model, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    from peft import LoraConfig, TaskType, get_peft_model

    # Detect appropriate linear projection target modules across architectures
    linear_names = {
        name.split(".")[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear)
    }
    if {"query", "key", "value"}.issubset(linear_names):
        targets = ["query", "key", "value", "dense"]
    elif {"query_proj", "key_proj", "value_proj"}.issubset(linear_names):
        targets = ["query_proj", "key_proj", "value_proj", "dense"]
    elif {"q_proj", "v_proj"}.issubset(linear_names):
        targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    else:
        targets = ["query", "value"]

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        modules_to_save=["classifier"],
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.print_trainable_parameters()
    return peft_model


def _stratified_cap(df: pd.DataFrame, max_rows: int, seed: int = 42) -> pd.DataFrame:
    """Water-filling stratified cap preserving exact 50/50 Real/Fake balance per source without wasting unused quota."""
    if df.empty or max_rows <= 0 or len(df) <= max_rows:
        return df.reset_index(drop=True)
    if "source" in df.columns:
        group_caps = []
        for src, g in df.groupby("source"):
            cap_per_class = min(int((g["label"] == 0).sum()), int((g["label"] == 1).sum()))
            if cap_per_class > 0:
                group_caps.append((cap_per_class, src, g))
        if group_caps:
            # Sort ascending by available balanced pairs so small sources take what they can
            # and leftover budget redistributes evenly to larger sources.
            group_caps.sort(key=lambda item: (item[0], str(item[1])))
            remaining_pairs = max(1, max_rows // 2)
            parts = []
            for idx, (cap, _, g) in enumerate(group_caps):
                groups_left = len(group_caps) - idx
                fair_share = max(1, remaining_pairs // groups_left)
                take = min(cap, fair_share, remaining_pairs)
                if take > 0:
                    parts.append(g[g["label"] == 0].sample(take, random_state=seed))
                    parts.append(g[g["label"] == 1].sample(take, random_state=seed))
                    remaining_pairs -= take
                if remaining_pairs <= 0:
                    break
            if parts:
                return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    k = min(int((df["label"] == 0).sum()), int((df["label"] == 1).sum()), max_rows // 2)
    if k <= 0:
        return df.sample(min(len(df), max_rows), random_state=seed).reset_index(drop=True)
    parts = [
        df[df["label"] == 0].sample(k, random_state=seed),
        df[df["label"] == 1].sample(k, random_state=seed),
    ]
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="FNDS Universal Classifier Trainer (Option A / V3)")
    parser.add_argument("--model_name", type=str, default="FacebookAI/xlm-roberta-large")
    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output_dir", type=str, default=str(PROJECT_ROOT / "models" / "xlm_roberta_fakenews"))
    parser.add_argument("--temp_path", type=str, default="")
    parser.add_argument("--thresh_path", type=str, default="")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=0, help="0 = auto")
    parser.add_argument("--effective_batch", type=int, default=32)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=None, help="Auto: 2e-4 for LoRA, 1.5e-5 for full FT")
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA (PEFT) and merge weights on save")
    parser.add_argument("--full_ft", action="store_true", help="Explicitly select full fine-tuning (disables LoRA)")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--max_train_samples", type=int, default=0, help="Cap train rows (0 = all)")
    parser.add_argument("--max_val_samples", type=int, default=0, help="Cap val rows (0 = all)")
    parser.add_argument("--lang_filter", type=str, default="", help="Optional language filter (e.g. 'en')")
    parser.add_argument("--ckpt_dir", type=str, default="", help="Optional checkpoint dir (use local /content/ckpts on Colab)")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in ckpt_dir if present")
    parser.add_argument("--calibrate_only", action="store_true", help="Only recalibrate & sweep threshold on val/test")
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    if args.full_ft:
        args.use_lora = False
    if args.lr is None:
        args.lr = 2e-4 if args.use_lora else 1.5e-5

    device = detect_device(args.device)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    temp_path = Path(args.temp_path) if args.temp_path else (output_dir / "temperature.json")
    thresh_path = Path(args.thresh_path) if args.thresh_path else (output_dir / "optimal_threshold.json")

    print("=" * 68)
    print(f"  FNDS V3 CLASSIFIER PIPELINE — {'CALIBRATE ONLY' if args.calibrate_only else ('LoRA' if args.use_lora else 'FULL FT')}")
    print(f"  Base Model : {args.model_name}")
    print(f"  Output Dir : {output_dir}")
    print(f"  Device     : {device}")
    print("=" * 68)

    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"
    test_path = data_dir / "test.csv"
    if not val_path.exists():
        print(f"ERROR: Validation file not found at {val_path}. Run prepare_dataset_v4.py first.")
        sys.exit(1)

    val_df = pd.read_csv(val_path).dropna(subset=["text", "label"]).reset_index(drop=True)
    if args.lang_filter and "lang" in val_df.columns:
        val_df = val_df[val_df["lang"] == args.lang_filter].reset_index(drop=True)
    val_df = _stratified_cap(val_df, args.max_val_samples)
    if val_df.empty:
        print(f"ERROR: Validation split is empty after lang_filter='{args.lang_filter}'.")
        sys.exit(1)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    if args.calibrate_only:
        output_dir.mkdir(parents=True, exist_ok=True)
        model = AutoModelForSequenceClassification.from_pretrained(args.model_name)
        if device.type == "mps":
            model = model.to(dtype=torch.float16)
        model.to(device)
        val_ds = DynamicNewsDataset(val_df, tokenizer, args.max_len)
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collator)

        temp_val, thresh_info = calibrate_and_find_threshold(model, val_loader, device)

        # Preserve existing metadata if updating temperature.json
        existing_meta = {}
        if temp_path.exists():
            try:
                existing_meta = json.loads(temp_path.read_text(encoding="utf-8"))
            except Exception:
                existing_meta = {}
        existing_meta.update({
            "temperature": round(temp_val, 4),
            "num_labels": 2,
            "label_map": {"Real": 0, "Fake": 1},
            "max_len": args.max_len,
            "calibrated_on_val_size": int(len(val_df)),
            "calibration_method": "lbfgs_strong_wolfe_v3",
        })
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        thresh_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_text(json.dumps(existing_meta, indent=2), encoding="utf-8")
        thresh_path.write_text(json.dumps(thresh_info, indent=2), encoding="utf-8")
        print(f"  Saved calibrated temperature -> {temp_path}")
        print(f"  Saved optimal threshold      -> {thresh_path}")

        if test_path.exists():
            test_df = pd.read_csv(test_path).dropna(subset=["text", "label"]).reset_index(drop=True)
            if args.lang_filter and "lang" in test_df.columns:
                test_df = test_df[test_df["lang"] == args.lang_filter].reset_index(drop=True)
            test_df = _stratified_cap(test_df, args.max_val_samples)
            if not test_df.empty:
                test_ds = DynamicNewsDataset(test_df, tokenizer, args.max_len)
                test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collator)
                res = evaluate_split(model, test_loader, device, temp_val, thresh_info["optimal_threshold"])
                (output_dir / "test_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    # ── Full / LoRA Training Path ──
    if not train_path.exists():
        print(f"ERROR: Training file not found at {train_path}.")
        sys.exit(1)

    train_df = pd.read_csv(train_path).dropna(subset=["text", "label"]).reset_index(drop=True)
    if args.lang_filter and "lang" in train_df.columns:
        train_df = train_df[train_df["lang"] == args.lang_filter].reset_index(drop=True)
    train_df = _stratified_cap(train_df, args.max_train_samples)
    if train_df.empty:
        print(f"ERROR: Training split is empty after lang_filter='{args.lang_filter}'.")
        sys.exit(1)

    print(f"  Train samples: {len(train_df):,} | Val samples: {len(val_df):,}")

    label_counts = train_df["label"].value_counts().sort_index()
    total = len(train_df)
    if set(label_counts.index) == {0, 1}:
        class_weights = torch.tensor(
            [total / (2.0 * float(label_counts[0])), total / (2.0 * float(label_counts[1]))],
            dtype=torch.float32,
        )
    else:
        class_weights = torch.tensor([1.0, 1.0], dtype=torch.float32)
    print(f"  Class weights: Real(0)={class_weights[0]:.3f}, Fake(1)={class_weights[1]:.3f}")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        problem_type="single_label_classification",
        id2label={0: "Real", 1: "Fake"},
        label2id={"Real": 0, "Fake": 1},
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Base architecture parameters: {total_params / 1e6:.2f}M ({total_params:,})")

    if args.use_lora:
        model = apply_lora_adapter(model, r=args.lora_r, alpha=args.lora_r * 2)

    batch_size = args.batch_size
    if batch_size <= 0:
        if device.type == "cuda":
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            # Keep peak activation VRAM safely under L4 (22.5 GB) & T4 (15 GB) for 560M XLM-RoBERTa-Large
            batch_size = 32 if vram >= 60 else (16 if vram >= 35 else 8)
        elif device.type == "mps":
            batch_size = 8 if args.use_lora else 4
        else:
            batch_size = 4
    grad_accum = max(1, args.effective_batch // batch_size)
    num_workers = 0 if (platform.system() == "Darwin" or device.type == "mps") else 2

    train_ds = DynamicNewsDataset(train_df, tokenizer, args.max_len)
    val_ds = DynamicNewsDataset(val_df, tokenizer, args.max_len)

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (SCRIPT_DIR / "checkpoints" / output_dir.name)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Only enable BF16/TF32 on Ampere+ (SM >= 8.0); use FP16 on Turing T4 (SM 7.5).
    # On Apple MPS keep fp32 optimizer weights with LoRA for stability.
    use_bf16 = _has_native_bf16(device)
    use_fp16 = device.type == "cuda" and not use_bf16
    if use_bf16:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ckpt_kwarg = (
        {"activation_checkpointing": not args.use_lora}
        if "activation_checkpointing" in ta_params
        else {"gradient_checkpointing": not args.use_lora}
    )
    eval_kwarg = (
        {"eval_strategy": "epoch"}
        if "eval_strategy" in ta_params
        else {"evaluation_strategy": "epoch"}
    )
    cpu_kwarg = {}
    if device.type == "cpu":
        if "use_cpu" in ta_params:
            cpu_kwarg = {"use_cpu": True}
        elif "no_cuda" in ta_params:
            cpu_kwarg = {"no_cuda": True}

    steps_per_epoch = max(1, (len(train_ds) + max(1, batch_size * grad_accum) - 1) // max(1, batch_size * grad_accum))
    total_steps = max(1, steps_per_epoch * max(1, args.epochs))
    warmup_steps = min(max(1, int(0.06 * total_steps)), max(1, total_steps // 2))

    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=min(16, batch_size * 2),
        gradient_accumulation_steps=grad_accum,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        label_smoothing_factor=0.1,
        max_grad_norm=1.0,
        **eval_kwarg,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        fp16=use_fp16,
        bf16=use_bf16,
        tf32=use_bf16,
        optim="adamw_torch_fused" if device.type == "cuda" else "adamw_torch",
        dataloader_pin_memory=(device.type == "cuda"),
        **ckpt_kwarg,
        **cpu_kwarg,
        logging_steps=25,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=num_workers,
        remove_unused_columns=False,
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    resume_ckpt = None
    if args.resume:
        try:
            from transformers.trainer_utils import get_last_checkpoint
            resume_ckpt = get_last_checkpoint(str(ckpt_dir))
            if resume_ckpt:
                print(f"  Resuming from checkpoint: {resume_ckpt}")
        except Exception:
            resume_ckpt = None

    t0 = time.time()
    print(f"\n  Starting training ({args.epochs} epochs, bs={batch_size}, grad_accum={grad_accum}, lr={args.lr:.2e})...")
    trainer.train(resume_from_checkpoint=resume_ckpt)
    elapsed_min = (time.time() - t0) / 60.0
    print(f"  Training finished in {elapsed_min:.1f} min")

    # Merge LoRA adapter back into standalone base weights for zero-overhead inference
    final_model = trainer.model
    if args.use_lora:
        print("  Merging LoRA adapters into standalone model weights...")
        final_model = final_model.merge_and_unload()

    final_model.to(device)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collator)
    temp_val, thresh_info = calibrate_and_find_threshold(final_model, val_loader, device)

    # Save standalone fp16-safe safetensors + tokenizer + configs
    final_model.cpu()
    final_model.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))

    # Ensure explicit label mappings in config.json
    cfg_path = output_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["num_labels"] = 2
    cfg["id2label"] = {"0": "Real", "1": "Fake"}
    cfg["label2id"] = {"Real": 0, "Fake": 1}
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    temp_meta = {
        "temperature": round(temp_val, 4),
        "num_labels": 2,
        "label_map": {"Real": 0, "Fake": 1},
        "model_name": args.model_name,
        "max_len": args.max_len,
        "train_size": int(len(train_df)),
        "val_size": int(len(val_df)),
        "lora": bool(args.use_lora),
        "train_minutes": round(elapsed_min, 2),
        "version": "v3_option_a",
    }
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    thresh_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path.write_text(json.dumps(temp_meta, indent=2), encoding="utf-8")
    thresh_path.write_text(json.dumps(thresh_info, indent=2), encoding="utf-8")

    if test_path.exists():
        test_df = pd.read_csv(test_path)
        if args.lang_filter and "lang" in test_df.columns:
            test_df = test_df[test_df["lang"] == args.lang_filter].reset_index(drop=True)
        test_df = _stratified_cap(test_df, args.max_val_samples)
        if not test_df.empty:
            final_model.to(device)
            test_ds = DynamicNewsDataset(test_df, tokenizer, args.max_len)
            test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collator)
            test_res = evaluate_split(final_model, test_loader, device, temp_val, thresh_info["optimal_threshold"])
            (output_dir / "test_results.json").write_text(json.dumps(test_res, indent=2), encoding="utf-8")

    print(f"\n  Saved complete model + calibration to: {output_dir}")


if __name__ == "__main__":
    main()
