"""
retrain.py — Background Retraining Module for the Hybrid Fake News Detection System.

Responsibilities:
  - Collect genuine user feedback from database (genuineness-filtered)
  - Fine-tune the RoBERTa classification head using feedback data
  - Validate retrained model against current model (accuracy gate)
  - Swap models with backup, re-calibrate temperature, invalidate cache
  - Automatic trigger: runs after every 50 genuine feedback entries

Architecture:
  - Only the classification head is fine-tuned (transformer backbone frozen)
  - Validation gate: new model must match or beat old model accuracy
  - Model swap: current → backup/, new → current, reload ml_engine singleton
  - Thread-safe: runs in background thread via asyncio.to_thread()
"""

import gc
import json
import logging
import math
import os
import random
import shutil
import time
from typing import Optional

try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError:
    torch = None
    F = None
    DataLoader = None
    class Dataset:  # type: ignore[no-redef]
        """Placeholder when PyTorch is absent. run_retrain() exits before use."""
        def __getitem__(self, idx):
            raise NotImplementedError("PyTorch is not installed")
        def __len__(self):
            return 0

logger = logging.getLogger("fnds")

# ── Paths ─────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "roberta_fakenews")
SECONDARY_MODEL_DIR = os.path.join(BASE_DIR, "models", "xlm_roberta_fakenews")
BACKUP_DIR = os.path.join(BASE_DIR, "models", "backup")
TEMPERATURE_PATH = os.path.join(BASE_DIR, "models", "temperature.json")
SECONDARY_TEMPERATURE_PATH = os.path.join(SECONDARY_MODEL_DIR, "temperature.json")

# ── Hyperparameters ───────────────────────────────────────────────────────────

LEARNING_RATE = 2e-6         # Very small LR to avoid catastrophic forgetting
NUM_EPOCHS = 2               # Short fine-tuning
BATCH_SIZE = 4               # Small batch for CPU
VALIDATION_SPLIT = 0.2       # Hold out 20% of feedback for validation gate
MAX_LEN = 512                # Must match training config


# ══════════════════════════════════════════════════════════════════════════════
# FEEDBACK DATASET
# ══════════════════════════════════════════════════════════════════════════════


class FeedbackDataset(Dataset):
    """
    Convert user feedback entries into a PyTorch dataset for fine-tuning.

    Each feedback entry has:
      - content_text: the original claim/article text
      - corrected_verdict: user's correction (for disagrees) or None
      - original_verdict: the system's original verdict
      - feedback_type: "agree" or "disagree"

    Label logic:
      - If "disagree" + corrected_verdict → use corrected_verdict
      - If "agree" → use original_verdict
      - Map: "REAL" → 0, "FAKE" → 1
    """

    LABEL_MAP = {"REAL": 0, "FAKE": 1}
    _AGREE_TYPES = {"agree", "positive"}
    _DISAGREE_TYPES = {"disagree", "negative"}

    def __init__(self, feedback_entries: list[dict], tokenizer, max_len: Optional[int] = None):
        self.tokenizer = tokenizer
        self.max_len = int(max_len) if max_len else MAX_LEN
        self.texts = []
        self.labels = []

        for entry in feedback_entries:
            text = entry.get("content_text", "")
            if not text or not text.strip():
                continue

            # Determine the target label (skip unknown/corrupt feedback types)
            fb_type = entry.get("feedback_type")
            if fb_type in self._DISAGREE_TYPES:
                if not entry.get("corrected_verdict"):
                    continue  # Discard negative feedback without a valid correction
                verdict = str(entry["corrected_verdict"]).upper()
            elif fb_type in self._AGREE_TYPES:
                verdict = str(entry.get("original_verdict") or "").upper()
            else:
                continue

            if verdict not in self.LABEL_MAP:
                continue  # Skip UNVERIFIED/MIXED — can't train on these

            self.texts.append(text.strip())
            self.labels.append(self.LABEL_MAP[verdict])

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        if torch is None:
            raise RuntimeError("PyTorch is not installed")
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ══════════════════════════════════════════════════════════════════════════════
# MULTILINGUAL ROUTING & MODEL-SPECIFIC RETRAIN ENGINE
# ══════════════════════════════════════════════════════════════════════════════


def _is_multilingual_entry(entry: dict) -> bool:
    """Detect whether a feedback entry contains Hindi/Hinglish/Indic or non-ASCII text."""
    import ml_engine
    text = (entry.get("content_text") or "").strip()
    return bool(text and ml_engine._is_multilingual_or_hinglish(text))


def partition_feedback_by_language(feedback_entries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split feedback into (english_entries, multilingual_entries)."""
    english_entries: list[dict] = []
    multilingual_entries: list[dict] = []
    for entry in feedback_entries:
        if _is_multilingual_entry(entry):
            multilingual_entries.append(entry)
        else:
            english_entries.append(entry)
    return english_entries, multilingual_entries


def _extract_valid_labels_and_unprocessable(feedback_entries: list[dict]) -> tuple[list[int], list]:
    """Return (valid_labels, unprocessable_ids) without requiring tokenizer invocation."""
    valid_labels: list[int] = []
    unprocessable_ids = []
    for entry in feedback_entries:
        entry_id = entry.get("id")
        txt = (entry.get("content_text") or "").strip()
        fb_type = entry.get("feedback_type", "")
        if fb_type in FeedbackDataset._DISAGREE_TYPES:
            target_label = str(entry.get("corrected_verdict") or "").upper()
        elif fb_type in FeedbackDataset._AGREE_TYPES:
            target_label = str(entry.get("original_verdict") or "").upper()
        else:
            target_label = ""
        if txt and target_label in FeedbackDataset.LABEL_MAP:
            valid_labels.append(FeedbackDataset.LABEL_MAP[target_label])
        elif entry_id is not None:
            unprocessable_ids.append(entry_id)
    return valid_labels, unprocessable_ids


def _read_model_max_len(temperature_path: str) -> int:
    """Read trained max_len from a model's temperature.json if valid, else fallback to MAX_LEN."""
    if os.path.isfile(temperature_path):
        try:
            with open(temperature_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            ml = int(cfg.get("max_len", MAX_LEN))
            if 64 <= ml <= 512:
                return ml
        except Exception:
            pass
    return MAX_LEN


def _freeze_backbone_unfreeze_head(model) -> tuple[int, int]:
    """Freeze transformer encoder backbone (RoBERTa or XLM-RoBERTa) and unfreeze classification head."""
    # Freeze all parameters first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze classification head (supports RobertaClassificationHead / XLMRobertaClassificationHead / score)
    head = getattr(model, "classifier", None) or getattr(model, "score", None)
    if head is not None:
        for param in head.parameters():
            param.requires_grad = True
    else:
        # Fallback: unfreeze parameters not inside base_model_prefix
        prefix = getattr(model, "base_model_prefix", "roberta")
        for name, param in model.named_parameters():
            if not name.startswith(prefix):
                param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _stratified_train_val_indices(labels: list[int], val_ratio: float = VALIDATION_SPLIT, seed: int = 42) -> tuple[list[int], list[int]]:
    """Deterministic stratified train/val index split keeping every class represented in train."""
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        by_class.setdefault(int(lbl), []).append(idx)

    train_by_class: dict[int, list[int]] = {}
    val_idx: list[int] = []
    for cls_lbl, idxs in sorted(by_class.items()):
        shuffled = list(idxs)
        rng.shuffle(shuffled)
        if len(shuffled) <= 1:
            train_by_class[cls_lbl] = shuffled
        else:
            n_val = max(1, int(round(len(shuffled) * val_ratio)))
            n_val = min(n_val, len(shuffled) - 1)
            val_idx.extend(shuffled[:n_val])
            train_by_class[cls_lbl] = shuffled[n_val:]

    # Guarantee at least 2 val samples only by drawing from a class that retains > 1 train sample
    while len(val_idx) < 2:
        donor_cls = max(
            (c for c, idxs in train_by_class.items() if len(idxs) > 1),
            key=lambda c: len(train_by_class[c]),
            default=None,
        )
        if donor_cls is None:
            break
        val_idx.append(train_by_class[donor_cls].pop())

    train_idx: list[int] = []
    for _cls, idxs in sorted(train_by_class.items()):
        train_idx.extend(idxs)
    return train_idx, val_idx


def _get_retrain_device():
    """Choose retraining device safely (defaults to CPU on MPS to prevent live-inference Metal contention)."""
    import ml_engine
    override = os.getenv("FNDS_RETRAIN_DEVICE", "").strip().lower()
    if override == "cpu":
        return torch.device("cpu")
    if override == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if override == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    dev = ml_engine.get_device() or torch.device("cpu")
    if dev.type == "mps":
        # Running FP32 backward passes on MPS concurrently with live FP16 inference risks Metal races
        return torch.device("cpu")
    return dev


def _retrain_single_model(
    feedback_entries: list[dict],
    model_dir: str,
    temperature_path: str,
    role: str = "primary",
    include_multilingual_anchors: bool = False,
) -> dict:
    """Fine-tune and validate a single model directory (primary RoBERTa or secondary XLM-RoBERTa)."""
    start_time = time.time()
    model_max_len = _read_model_max_len(temperature_path)

    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=False,
        )
    except Exception as e:
        return {"status": "error", "role": role, "reason": f"Failed to load tokenizer ({role}): {e}"}

    dataset = FeedbackDataset(feedback_entries, tokenizer, max_len=model_max_len)
    _, unprocessable_ids = _extract_valid_labels_and_unprocessable(feedback_entries)

    if len(dataset) < 5:
        return {
            "status": "skipped",
            "role": role,
            "reason": f"Too few valid training samples ({len(dataset)}). "
                      f"Need at least 5 REAL/FAKE labeled entries.",
            "unprocessable_ids": unprocessable_ids,
        }

    if len(set(dataset.labels)) < 2:
        return {
            "status": "skipped",
            "role": role,
            "reason": "Feedback batch contains only a single class; need both REAL and FAKE samples to prevent class collapse.",
            "unprocessable_ids": unprocessable_ids,
        }

    train_indices, val_indices = _stratified_train_val_indices(dataset.labels, VALIDATION_SPLIT, seed=42)
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    train_size = len(train_dataset)
    val_size = len(val_dataset)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    logger.info(
        f"📊 Retrain [{role}] data: {train_size} train, {val_size} val "
        f"(from {len(feedback_entries)} entries, max_len={model_max_len})"
    )

    model = None
    device = torch.device("cpu")
    try:
        from transformers import AutoModelForSequenceClassification
        import ml_engine

        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        )
        device = _get_retrain_device()
        model.to(device)

        trainable, total = _freeze_backbone_unfreeze_head(model)
        logger.info(
            f"🔧 [{role}] Model loaded on {device}: {trainable:,} trainable params out of {total:,} total "
            f"({trainable / max(total, 1):.2%} unfrozen)"
        )
    except Exception as e:
        return {"status": "error", "role": role, "reason": f"Failed to load model ({role}) for retraining: {e}"}

    try:
        # Baseline evaluation on val + anchors
        model.eval()
        old_accuracy = _evaluate(model, val_loader, device)
        anchor_loader = _build_anchor_loader(
            tokenizer,
            max_len=model_max_len,
            include_multilingual=include_multilingual_anchors,
        )
        old_anchor_acc, _ = _evaluate_with_diversity(model, anchor_loader, device)
        logger.info(
            f"📏 [{role}] Current val accuracy: {old_accuracy:.2%}, "
            f"base anchor accuracy: {old_anchor_acc:.2%}"
        )

        # Fine-tune classification head
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LEARNING_RATE,
        )

        model.train()
        for epoch in range(NUM_EPOCHS):
            total_loss = 0.0
            num_batches = 0

            for batch in train_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)

                optimizer.zero_grad()
                if device.type in ("mps", "cuda"):
                    with ml_engine._infer_lock:
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                        )
                        loss = outputs.loss
                        loss.backward()
                else:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = outputs.loss
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / max(num_batches, 1)
            logger.info(f"  [{role}] Epoch {epoch + 1}/{NUM_EPOCHS}: avg_loss={avg_loss:.4f}")

        # Validation gate — scale anchor tolerance to holdout size (tighter for larger holdouts)
        new_accuracy = _evaluate(model, val_loader, device)
        new_anchor_acc, anchor_classes_predicted = _evaluate_with_diversity(model, anchor_loader, device)
        anchor_n = max(1, len(anchor_loader.dataset))
        max_anchor_drop = min(0.125, max(0.01, 1.0 / anchor_n))
        logger.info(
            f"📏 [{role}] New val accuracy: {new_accuracy:.2%} (was {old_accuracy:.2%}), "
            f"base anchor accuracy: {new_anchor_acc:.2%} (was {old_anchor_acc:.2%}, tol={max_anchor_drop:.3f})"
        )

        if new_accuracy < old_accuracy or new_anchor_acc < (old_anchor_acc - max_anchor_drop) or anchor_classes_predicted < 2:
            elapsed = time.time() - start_time
            reason = (
                f"Validation gate failed ({role}): val {new_accuracy:.2%} vs {old_accuracy:.2%}, "
                f"anchor {new_anchor_acc:.2%} vs {old_anchor_acc:.2%}, "
                f"distinct classes predicted={anchor_classes_predicted}"
            )
            logger.warning(f"⚠️ {reason}. Rejecting retrained model.")
            return {
                "status": "rejected",
                "role": role,
                "reason": reason,
                "old_accuracy": round(old_accuracy, 4),
                "new_accuracy": round(new_accuracy, 4),
                "old_anchor_accuracy": round(old_anchor_acc, 4),
                "new_anchor_accuracy": round(new_anchor_acc, 4),
                "feedback_count": len(feedback_entries),
                "train_samples": train_size,
                "val_samples": val_size,
                "elapsed_seconds": round(elapsed, 1),
            }

        # Re-calibrate temperature ONLY on feedback val split when large enough (never fit on unseen holdout_eval.jsonl)
        new_temperature: Optional[float] = None
        if len(val_loader.dataset) >= 32:
            try:
                new_temperature = _calibrate_temperature(model, val_loader, device)
                logger.info(f"🌡️ [{role}] Temperature re-calibrated pre-swap: {new_temperature:.4f} (n={len(val_loader.dataset)})")
            except Exception as e:
                logger.warning(f"⚠️ [{role}] Temperature re-calibration failed: {e}. Preserving existing T.")
        else:
            logger.info(f"🌡️ [{role}] Keeping existing calibrated temperature (feedback val set {len(val_loader.dataset)} < 32).")

        # Atomic swap with backup (preserves sidecar JSONs like optimal_threshold.json & temperature.json metadata)
        try:
            _swap_model(
                model,
                tokenizer,
                model_dir=model_dir,
                temperature_path=temperature_path,
                new_temperature=new_temperature,
                dataset_size=len(dataset),
            )
        except Exception as e:
            return {"status": "error", "role": role, "reason": f"Model swap failed ({role}): {e}"}

        elapsed = time.time() - start_time
        return {
            "status": "success",
            "role": role,
            "old_accuracy": round(old_accuracy, 4),
            "new_accuracy": round(new_accuracy, 4),
            "feedback_count": len(feedback_entries),
            "used_feedback_ids": [e["id"] for e in feedback_entries if e.get("id") is not None],
            "train_samples": train_size,
            "val_samples": val_size,
            "epochs": NUM_EPOCHS,
            "elapsed_seconds": round(elapsed, 1),
        }
    finally:
        if model is not None:
            del model
        gc.collect()
        if hasattr(ml_engine, "_empty_accelerator_cache"):
            ml_engine._empty_accelerator_cache()


def run_retrain(feedback_entries: list[dict], target: str = "auto") -> dict:
    """
    Fine-tune the Option A classifier head(s) using genuine user feedback.

    Language-aware routing (`target="auto"`):
      - English feedback retrains primary RoBERTa-Large (`models/roberta_fakenews`).
      - Hindi/Hinglish/multilingual feedback (plus cross-lingual replay) retrains
        secondary XLM-RoBERTa-Large (`models/xlm_roberta_fakenews`) whenever installed.
      - Explicit targets supported: `"auto"`, `"primary"`, `"multilingual"`, `"both"`.

    Returns a summary dict with status, metrics, and per-model breakdown.
    """
    start_time = time.time()

    if torch is None or F is None or DataLoader is None:
        return {"status": "unavailable", "reason": "PyTorch is not installed; retraining is unavailable"}

    if not feedback_entries:
        return {"status": "skipped", "reason": "No feedback entries provided"}

    valid_labels, unprocessable_ids = _extract_valid_labels_and_unprocessable(feedback_entries)
    if len(valid_labels) < 5:
        return {
            "status": "skipped",
            "reason": f"Too few valid training samples ({len(valid_labels)}). "
                      f"Need at least 5 REAL/FAKE labeled entries.",
            "unprocessable_ids": unprocessable_ids,
        }

    if len(set(valid_labels)) < 2:
        return {
            "status": "skipped",
            "reason": "Feedback batch contains only a single class; need both REAL and FAKE samples to prevent class collapse.",
            "unprocessable_ids": unprocessable_ids,
        }

    import ml_engine

    disable_ensemble = os.getenv("FNDS_DISABLE_ENSEMBLE", "").strip().lower() in ("1", "true", "yes")
    has_secondary = (not disable_ensemble) and ml_engine._has_model_weights(SECONDARY_MODEL_DIR)
    en_entries, multi_entries = partition_feedback_by_language(feedback_entries)

    plan: list[tuple[str, str, str, list[dict], bool]] = []
    # Tuple: (role, model_dir, temp_path, entries, include_multilingual_anchors)
    if target == "primary":
        plan.append(("primary", MODEL_DIR, TEMPERATURE_PATH, feedback_entries, False))
    elif target == "multilingual":
        if not has_secondary:
            return {"status": "skipped", "reason": f"Multilingual model not found at {SECONDARY_MODEL_DIR}"}
        plan.append(("multilingual", SECONDARY_MODEL_DIR, SECONDARY_TEMPERATURE_PATH, feedback_entries, True))
    elif target == "both":
        en_valid, _ = _extract_valid_labels_and_unprocessable(en_entries)
        primary_batch = en_entries if (len(en_valid) >= 5 and len(set(en_valid)) >= 2) else feedback_entries
        plan.append(("primary", MODEL_DIR, TEMPERATURE_PATH, primary_batch, False))
        if has_secondary:
            plan.append(("multilingual", SECONDARY_MODEL_DIR, SECONDARY_TEMPERATURE_PATH, feedback_entries, True))
    else:
        # "auto": language-aware dispatch
        en_valid, _ = _extract_valid_labels_and_unprocessable(en_entries)
        multi_valid, _ = _extract_valid_labels_and_unprocessable(multi_entries)

        if len(en_valid) >= 5 and len(set(en_valid)) >= 2:
            plan.append(("primary", MODEL_DIR, TEMPERATURE_PATH, en_entries, False))
        elif not multi_entries or not has_secondary:
            # Fallback to primary when no secondary multilingual model is installed
            plan.append(("primary", MODEL_DIR, TEMPERATURE_PATH, feedback_entries, False))

        if has_secondary and len(multi_valid) >= 1:
            # Train XLM-RoBERTa on multilingual feedback + English replay for stability
            xlm_batch = multi_entries if (len(multi_valid) >= 5 and len(set(multi_valid)) >= 2) else feedback_entries
            plan.append(("multilingual", SECONDARY_MODEL_DIR, SECONDARY_TEMPERATURE_PATH, xlm_batch, True))

    per_model_results: dict[str, dict] = {}
    for role, m_dir, t_path, batch_entries, use_multi_anchors in plan:
        per_model_results[role] = _retrain_single_model(
            batch_entries,
            model_dir=m_dir,
            temperature_path=t_path,
            role=role,
            include_multilingual_anchors=use_multi_anchors,
        )

    succeeded = [r for r in per_model_results.values() if r.get("status") == "success"]
    reload_ok = True
    reload_error: Optional[str] = None
    if succeeded:
        # Reload ml_engine singleton (primary + secondary) and verify boolean result
        try:
            reload_ok = bool(ml_engine.reload_models())
            if reload_ok:
                logger.info("✅ ml_engine reloaded with retrained Option A model(s)")
            else:
                reload_error = ml_engine.get_load_error() or "reload_models returned False"
                logger.error(f"❌ ml_engine reload failed after swap: {reload_error}")
        except Exception as e:
            reload_ok = False
            reload_error = str(e)
            logger.error(f"❌ ml_engine reload raised exception: {e}")

        # Invalidate cache
        try:
            import cache
            cache.clear_all()
            logger.info("🗑️ Cache invalidated")
        except Exception as e:
            logger.warning(f"⚠️ Cache invalidation failed: {e}")

    elapsed = round(time.time() - start_time, 1)
    # Choose representative result for backward-compatible top-level summary fields
    rep = succeeded[0] if succeeded else next(iter(per_model_results.values()))
    overall_status = "success" if (succeeded and reload_ok) else ("error" if succeeded and not reload_ok else rep.get("status", "skipped"))

    used_ids_set = set()
    primary_scheduled = any(role == "primary" for role, *_ in plan)
    primary_succeeded = per_model_results.get("primary", {}).get("status") == "success"
    en_id_set = {e["id"] for e in en_entries if e.get("id") is not None}

    for role, m_dir, t_path, batch_entries, _ in plan:
        res = per_model_results.get(role, {})
        if res.get("status") == "success":
            if res.get("used_feedback_ids") is not None:
                role_ids = set(res["used_feedback_ids"])
            else:
                role_ids = {e["id"] for e in batch_entries if e.get("id") is not None}
            # In auto mode, if primary was scheduled and rejected/failed, do NOT mark
            # English entries as consumed merely because multilingual replayed them.
            if (
                target not in ("primary", "multilingual", "both")
                and role == "multilingual"
                and primary_scheduled
                and not primary_succeeded
            ):
                role_ids -= en_id_set
            used_ids_set.update(role_ids)

    summary = {
        "status": overall_status,
        "old_accuracy": rep.get("old_accuracy"),
        "new_accuracy": rep.get("new_accuracy"),
        "feedback_count": len(feedback_entries),
        "train_samples": rep.get("train_samples", 0),
        "val_samples": rep.get("val_samples", 0),
        "epochs": NUM_EPOCHS,
        "elapsed_seconds": elapsed,
        "models_retrained": [r["role"] for r in succeeded],
        "used_feedback_ids": sorted(used_ids_set),
        "per_model_results": per_model_results,
    }
    if overall_status != "success":
        summary["reason"] = reload_error if (succeeded and not reload_ok) else rep.get("reason", overall_status)
    if unprocessable_ids:
        summary["unprocessable_ids"] = unprocessable_ids
    return summary


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════


# Built-in base holdout sanity anchors to guard against catastrophic forgetting / class collapse
_SANITY_ANCHORS = [
    ("Reuters reports the Federal Reserve held benchmark interest rates steady following its quarterly policy meeting.", 0),
    ("NASA announced the James Webb Space Telescope captured infrared spectra of a distant exoplanet atmosphere.", 0),
    ("The World Health Organization published its annual global immunization coverage report in Geneva.", 0),
    ("European Union finance ministers approved the fiscal budget framework during talks in Brussels.", 0),
    ("SHOCKING BOMBSHELL!!! Secret alien base discovered under Antarctica and mainstream media is HIDING IT!!", 1),
    ("URGENT SHARE BEFORE DELETED: Drinking bleach cures all diseases overnight, doctors furious!!", 1),
    ("EXPOSED: Bill Gates implanted 5G microchips into tap water to control every human brain!!", 1),
    ("UNBELIEVABLE MIRACLE: Scientists confirm Earth will go completely dark for 15 days next Tuesday!!", 1),
]


_MULTILINGUAL_SANITY_ANCHORS = [
    ("भारतीय अंतरिक्ष अनुसंधान संगठन ने नए संचार उपग्रह का सफल प्रक्षेपण किया है।", 0),
    ("रिजर्व बैंक ऑफ इंडिया ने तिमाही मौद्रिक नीति समीक्षा में रेपो दर स्थिर रखी।", 0),
    ("चौंकाने वाला खुलासा!! नींबू और नमक का पानी पीने से एक रात में कैंसर ठीक हो जाता है, तुरंत शेयर करें!!", 1),
    ("VIRAL KHABAR: Kal se sabhi bank account band hone wale hain, jaldi share karo warna delete ho jayega!!", 1),
]


def _build_anchor_loader(tokenizer, max_len: Optional[int] = None, include_multilingual: bool = False) -> DataLoader:
    """Build a balanced holdout DataLoader from models/holdout_eval.jsonl (if present) or built-in anchors."""
    holdout_path = os.path.join(BASE_DIR, "models", "holdout_eval.jsonl")
    real_entries: list[dict] = []
    fake_entries: list[dict] = []
    if os.path.isfile(holdout_path):
        try:
            with open(holdout_path, "r", encoding="utf-8") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    raw_lbl = row.get("label")
                    if row.get("text") and not isinstance(raw_lbl, bool) and raw_lbl in ("REAL", "FAKE", 0, 1):
                        if not include_multilingual and row.get("lang", "en") != "en":
                            continue
                        verdict = "REAL" if row["label"] in ("REAL", 0) else "FAKE"
                        item = {
                            "content_text": str(row["text"]),
                            "feedback_type": "positive",
                            "original_verdict": verdict,
                        }
                        if verdict == "REAL":
                            real_entries.append(item)
                        else:
                            fake_entries.append(item)
        except Exception as e:
            logger.warning(f"⚠️ Failed to read holdout_eval.jsonl: {e}; using built-in anchors")
            real_entries, fake_entries = [], []

    anchor_entries: list[dict] = []
    if len(real_entries) >= 2 and len(fake_entries) >= 2:
        # Randomized balanced holdout slice (up to 128 total: 64 Real + 64 Fake) to defeat static-anchor poisoning
        rng = random.SystemRandom()
        per_cls = min(64, len(real_entries), len(fake_entries))
        anchor_entries = rng.sample(real_entries, per_cls) + rng.sample(fake_entries, per_cls)
        if include_multilingual:
            anchor_entries.extend(
                {
                    "content_text": txt,
                    "feedback_type": "positive",
                    "original_verdict": "REAL" if lbl == 0 else "FAKE",
                }
                for txt, lbl in _MULTILINGUAL_SANITY_ANCHORS
            )
    else:
        anchors = list(_SANITY_ANCHORS)
        if include_multilingual:
            anchors.extend(_MULTILINGUAL_SANITY_ANCHORS)
        anchor_entries = [
            {
                "content_text": txt,
                "feedback_type": "positive",
                "original_verdict": "REAL" if lbl == 0 else "FAKE",
            }
            for txt, lbl in anchors
        ]

    anchor_ds = FeedbackDataset(anchor_entries, tokenizer, max_len=max_len)
    return DataLoader(anchor_ds, batch_size=BATCH_SIZE, shuffle=False)


def _evaluate_with_diversity(model, val_loader, device) -> tuple[float, int]:
    """Return (accuracy, number_of_distinct_predicted_classes) on a DataLoader."""
    if torch is None:
        return 0.0, 0
    model.eval()
    correct = 0
    total = 0
    predicted_classes: set[int] = set()

    import ml_engine
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            if device.type in ("mps", "cuda"):
                with ml_engine._infer_lock:
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            predicted_classes.update(predictions.cpu().tolist())

    model.train()
    return (correct / total if total > 0 else 0.0), len(predicted_classes)


def _evaluate(model, val_loader, device) -> float:
    """Evaluate model accuracy on a validation DataLoader."""
    acc, _ = _evaluate_with_diversity(model, val_loader, device)
    return acc


def _swap_model(
    model,
    tokenizer,
    model_dir: Optional[str] = None,
    temperature_path: Optional[str] = None,
    new_temperature: Optional[float] = None,
    dataset_size: int = 0,
) -> None:
    """
    Atomically swap retrained weights into the target model directory:
      1. Save new weights + tokenizer into staging directory (target.tmp)
         and preserve sidecar calibration JSONs (temperature.json, optimal_threshold.json).
      2. Hold ml_engine._load_lock across the entire swap so live inference
         never reads half-written weights or stale calibration files.
      3. Back up old directory safely (retaining previous backup until swap commits)
         and roll back cleanly on any failure.
    """
    import ml_engine

    target_dir = model_dir or MODEL_DIR
    temp_path = temperature_path or TEMPERATURE_PATH
    model_folder_name = os.path.basename(os.path.normpath(target_dir))
    temp_is_inside_target = os.path.realpath(os.path.dirname(os.path.abspath(temp_path))) == os.path.realpath(os.path.abspath(target_dir))

    import tempfile
    parent_dir = os.path.dirname(os.path.abspath(target_dir))
    os.makedirs(parent_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix=f"{model_folder_name}.tmp.", dir=parent_dir)

    # Save weights (safetensors only) + preserve sidecar calibration JSONs inside staging dir outside the lock
    try:
        model.save_pretrained(tmp_dir, safe_serialization=True)
        tokenizer.save_pretrained(tmp_dir)
        for sidecar in ("temperature.json", "optimal_threshold.json", "test_results.json"):
            src_sidecar = os.path.join(target_dir, sidecar)
            if os.path.isfile(src_sidecar):
                shutil.copy2(src_sidecar, os.path.join(tmp_dir, sidecar))
        if new_temperature is not None and temp_is_inside_target:
            _save_temperature(
                new_temperature,
                dataset_size,
                temperature_path=os.path.join(tmp_dir, os.path.basename(temp_path)),
            )
    except Exception:
        if os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    backup_model_dir = os.path.join(BACKUP_DIR, model_folder_name)
    prev_backup_dir = f"{backup_model_dir}.prev"
    os.makedirs(BACKUP_DIR, exist_ok=True)

    # Hold _load_lock AND _infer_lock (matching ml_engine.reload_models lock ordering)
    # so live accelerator forward passes never race with model teardown or cache clear.
    infer_lock = getattr(ml_engine, "_infer_lock", None)
    with ml_engine._load_lock:
        if infer_lock is not None:
            infer_lock.acquire()
        try:
            ml_engine._loaded = False
            ml_engine._secondary_loaded = False
            ml_engine._model = None
            ml_engine._tokenizer = None
            ml_engine._secondary_model = None
            ml_engine._secondary_tokenizer = None
            gc.collect()
            if hasattr(ml_engine, "_empty_accelerator_cache"):
                ml_engine._empty_accelerator_cache()

            moved_old_to_backup = False
            moved_prev_backup = False
            swapped_new_in = False
            temp_backup_path = os.path.join(BACKUP_DIR, f"{model_folder_name}_temperature.json")
            backed_up_temp = False
            try:
                # Back up temperature.json BEFORE moving target_dir (fixes inside-dir temp_path bug)
                if os.path.isfile(temp_path):
                    shutil.copy2(temp_path, temp_backup_path)
                    backed_up_temp = True

                if os.path.isdir(target_dir):
                    if os.path.isdir(prev_backup_dir):
                        shutil.rmtree(prev_backup_dir)
                    if os.path.isdir(backup_model_dir):
                        shutil.move(backup_model_dir, prev_backup_dir)
                        moved_prev_backup = True
                    shutil.move(target_dir, backup_model_dir)
                    moved_old_to_backup = True
                    logger.info(f"📦 Current model backed up to models/backup/{model_folder_name}")

                os.replace(tmp_dir, target_dir)
                swapped_new_in = True
                if new_temperature is not None and not temp_is_inside_target:
                    _save_temperature(new_temperature, dataset_size, temperature_path=temp_path)
                if moved_prev_backup and os.path.isdir(prev_backup_dir):
                    shutil.rmtree(prev_backup_dir, ignore_errors=True)
                logger.info(f"💾 New model atomically swapped into {target_dir}")
            except Exception:
                # Rollback completely even if failure occurred after os.replace(tmp_dir, target_dir)
                if swapped_new_in and os.path.isdir(target_dir):
                    shutil.rmtree(target_dir, ignore_errors=True)
                if moved_old_to_backup and not os.path.isdir(target_dir) and os.path.isdir(backup_model_dir):
                    shutil.move(backup_model_dir, target_dir)
                if backed_up_temp and not temp_is_inside_target and os.path.isfile(temp_backup_path):
                    try:
                        shutil.copy2(temp_backup_path, temp_path)
                    except OSError:
                        pass
                if moved_prev_backup and not os.path.isdir(backup_model_dir) and os.path.isdir(prev_backup_dir):
                    shutil.move(prev_backup_dir, backup_model_dir)
                if os.path.isdir(tmp_dir):
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                raise
        finally:
            if infer_lock is not None:
                infer_lock.release()


def _calibrate_temperature(model, val_loader, device) -> float:
    """
    Find the optimal temperature T by minimizing NLL on validation/holdout set.
    Uses simple grid search over T in [0.5, 3.0] with step 0.05.
    """
    if torch is None or F is None:
        return 1.0
    model.eval()

    # Collect all logits and labels
    all_logits = []
    all_labels = []

    import ml_engine
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            if device.type in ("mps", "cuda"):
                with ml_engine._infer_lock:
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            all_logits.append(outputs.logits.float().cpu())
            all_labels.append(labels.cpu())

    if not all_logits:
        return 1.0

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    if not torch.isfinite(logits).all():
        return 1.0

    # Grid search for best temperature
    best_t = 1.0
    best_nll = float("inf")

    for t_candidate in [t / 20.0 for t in range(10, 61)]:  # 0.5 to 3.0, step 0.05
        scaled = logits / t_candidate
        nll = F.cross_entropy(scaled, labels).item()
        if math.isfinite(nll) and nll < best_nll:
            best_nll = nll
            best_t = t_candidate

    return best_t


def _save_temperature(temperature: float, dataset_size: int, temperature_path: Optional[str] = None) -> None:
    """Save the re-calibrated temperature to the target temperature.json."""
    target_path = temperature_path or TEMPERATURE_PATH
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    # Read existing config safely to preserve metadata
    config = {}
    if os.path.isfile(target_path):
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                loaded_cfg = json.load(f)
                if isinstance(loaded_cfg, dict):
                    config = loaded_cfg
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"⚠️ Existing {target_path} unreadable/corrupt ({e}); rebuilding metadata")
            config = {}

    config["temperature"] = temperature
    config["retrain_dataset_size"] = dataset_size
    config["retrained"] = True

    tmp_temp_path = f"{target_path}.tmp"
    with open(tmp_temp_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    os.replace(tmp_temp_path, target_path)
