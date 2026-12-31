"""
eval.py — Reproducible Empirical Benchmark for the Active FNDS ML Engine.

Evaluates the currently active ml_engine configuration (Option A ~915.25M ensemble
or single RoBERTa-Large when FNDS_DISABLE_ENSEMBLE=1) on an unseen holdout set
(models/holdout_eval.jsonl or training_scripts_backup/data/processed_v4/test.csv).

Measures:
  - Parameter count & device telemetry
  - Accuracy, Macro-F1, Precision, Recall, Fake Recall, ROC-AUC
  - Expected Calibration Error (ECE) & Brier Score
  - 2x2 Confusion Matrix & Failed Inference Count
  - Average Inference Latency (ms/sample)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import ml_engine

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_HOLDOUT = PROJECT_ROOT / "models" / "holdout_eval.jsonl"
DEFAULT_TEST_CSV = PROJECT_ROOT / "training_scripts_backup" / "data" / "processed_v4" / "test.csv"


def _parse_label(val) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val) if int(val) in (0, 1) else None
    s = str(val).strip().upper()
    if s in ("0", "REAL"):
        return 0
    if s in ("1", "FAKE"):
        return 1
    try:
        fv = float(s)
        return int(fv) if fv in (0.0, 1.0) else None
    except (ValueError, OverflowError):
        return None


def load_eval_samples(path: Path, max_samples: int = 500) -> list[dict]:
    samples: list[dict] = []
    if path.suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                txt = str(row.get("text") or "").strip()
                lbl = _parse_label(row.get("label"))
                if txt and lbl is not None:
                    samples.append({"text": txt, "label": lbl})
    else:
        import pandas as pd
        df = pd.read_csv(path).dropna(subset=["text", "label"])
        for _, r in df.iterrows():
            txt = str(r["text"]).strip()
            lbl = _parse_label(r["label"])
            if txt and lbl is not None:
                samples.append({"text": txt, "label": lbl})

    if max_samples > 0 and len(samples) > max_samples:
        # Balanced stratified slice with remainder fill for odd/imbalanced sets
        reals = [s for s in samples if s["label"] == 0]
        fakes = [s for s in samples if s["label"] == 1]
        half = max_samples // 2
        picked_r = reals[:half]
        picked_f = fakes[:half]
        rem_r = reals[half:]
        rem_f = fakes[half:]
        combined = picked_r + picked_f
        needed = max_samples - len(combined)
        if needed > 0:
            leftovers = rem_r + rem_f
            combined.extend(leftovers[:needed])
        samples = combined
    return samples


def compute_ece(
    probs_fake: np.ndarray,
    y_true: np.ndarray,
    preds: np.ndarray | None = None,
    n_bins: int = 10,
) -> float:
    if len(y_true) == 0:
        return 0.0
    if preds is None:
        preds = (probs_fake >= 0.5).astype(int)
    confs = np.where(preds == 1, probs_fake, 1.0 - probs_fake)
    accs = (preds == y_true).astype(float)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += abs(accs[mask].mean() - confs[mask].mean()) * (mask.sum() / len(y_true))
    return float(ece)


def score_predictions(
    y_true: np.ndarray,
    probs_fake: np.ndarray,
    preds: np.ndarray,
    elapsed_s: float,
    failed_samples: int = 0,
) -> dict:
    if len(y_true) == 0:
        return {
            "samples": 0,
            "failed_samples": int(failed_samples),
            "accuracy": 0.0,
            "f1_macro": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "fake_recall": 0.0,
            "roc_auc": 0.0,
            "ece": 0.0,
            "brier_score": 0.0,
            "confusion_matrix": [[0, 0], [0, 0]],
            "latency_ms_per_claim": 0.0,
        }
    acc = float(accuracy_score(y_true, preds))
    f1_mac = float(f1_score(y_true, preds, average="macro", zero_division=0))
    prec = float(precision_score(y_true, preds, average="macro", zero_division=0))
    rec = float(recall_score(y_true, preds, average="macro", zero_division=0))
    fake_rec = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    auc: float | None = None
    if len(np.unique(y_true)) >= 2:
        try:
            raw_auc = float(roc_auc_score(y_true, probs_fake))
            if np.isfinite(raw_auc):
                auc = raw_auc
        except ValueError:
            auc = None
    ece = compute_ece(probs_fake, y_true, preds=preds)
    brier = float(brier_score_loss(y_true, probs_fake))
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()
    ms_per_sample = (elapsed_s * 1000.0) / max(1, len(y_true) + int(failed_samples))
    return {
        "samples": int(len(y_true)),
        "failed_samples": int(failed_samples),
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_mac, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "fake_recall": round(fake_rec, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "confusion_matrix": cm,
        "latency_ms_per_claim": round(ms_per_sample, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="FNDS Reproducible Model & Ensemble Benchmark")
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--max_samples", type=int, default=400)
    parser.add_argument("--out", type=str, default=str(PROJECT_ROOT / "models" / "eval_report.json"))
    args = parser.parse_args()

    data_path = Path(args.data) if args.data else DEFAULT_HOLDOUT
    if not data_path.exists():
        print(f"ERROR: Evaluation dataset not found at {data_path}. Pass --data <path> explicitly.")
        sys.exit(1)

    samples = load_eval_samples(data_path, max_samples=args.max_samples)
    if not samples:
        print(f"ERROR: Zero valid labeled samples loaded from {data_path}.")
        sys.exit(1)
    print(f"Loaded {len(samples)} evaluation samples from {data_path}")

    if not ml_engine.load_model():
        print(f"ERROR: ml_engine failed to load: {ml_engine.get_load_error()}")
        sys.exit(1)

    info = ml_engine.get_model_info()
    print(f"Active ML Engine: {json.dumps(info, indent=2)}")

    # Warmup 3 samples so MPS kernels compile before timing
    for s in samples[:3]:
        ml_engine.classify(s["text"])

    eval_y_true = []
    probs_fake = []
    preds = []
    failed_samples = 0
    t0 = time.perf_counter()
    for s in samples:
        res = ml_engine.classify(s["text"])
        if res is None:
            failed_samples += 1
            continue
        p_fake = res.get("fake_probability")
        if p_fake is None:
            p_fake = res["confidence"] if res["label"] == "Fake" else (1.0 - res["confidence"])
        eval_y_true.append(s["label"])
        probs_fake.append(float(p_fake))
        preds.append(1 if res["label"] == "Fake" else 0)
    elapsed = time.perf_counter() - t0

    if failed_samples:
        print(f"WARNING: {failed_samples}/{len(samples)} samples failed classification and were excluded from metrics.")

    metrics = score_predictions(
        np.array(eval_y_true, dtype=int),
        np.array(probs_fake, dtype=float),
        np.array(preds, dtype=int),
        elapsed,
        failed_samples=failed_samples,
    )
    # Refresh telemetry after inference loop so any FP16->FP32 fallback is accurately recorded
    info = ml_engine.get_model_info()
    report = {
        "dataset": str(data_path),
        "model_info": info,
        "metrics": metrics,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 64)
    print("  FNDS BENCHMARK REPORT")
    print("=" * 64)
    print(json.dumps(report, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
