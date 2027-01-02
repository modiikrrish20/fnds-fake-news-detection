"""
ml_engine.py — Unified ML Engine for the Hybrid Fake News Detection System.

Responsibilities:
  - Load fine-tuned RoBERTa-Large classifier from local model files
  - Classify text as Real/Fake with temperature-calibrated confidence
  - Regex-based style analysis (CAPS ratio, exclamation count, clickbait score)
  - Sensationalist word highlighting for frontend display

Architecture:
  - Lazy singleton: model loads on first classify() call, not at import time
  - Graceful degradation: if model files are missing or corrupt, classify() returns None
  - CPU/GPU auto-detection with CPU fallback
  - Temperature scaling applied post-softmax for calibrated confidence outputs
"""

import gc
import json
import logging
import math
import os
import re
import threading
import unicodedata
from typing import Optional

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

logger = logging.getLogger("fnds")

# ── Paths ─────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "roberta_fakenews")
SECONDARY_MODEL_DIR = os.path.join(BASE_DIR, "models", "xlm_roberta_fakenews")
TEMPERATURE_PATH = os.path.join(BASE_DIR, "models", "temperature.json")
SECONDARY_TEMPERATURE_PATH = os.path.join(SECONDARY_MODEL_DIR, "temperature.json")
OPTIMAL_THRESHOLD_PATHS = (
    os.path.join(BASE_DIR, "models", "optimal_threshold.json"),
    os.path.join(MODEL_DIR, "optimal_threshold.json"),
)
SECONDARY_THRESHOLD_PATH = os.path.join(SECONDARY_MODEL_DIR, "optimal_threshold.json")
ENSEMBLE_CONFIG_PATH = os.path.join(BASE_DIR, "models", "ensemble_config.json")

# ── Singleton State ───────────────────────────────────────────────────────────

_model = None
_tokenizer = None
_secondary_model = None
_secondary_tokenizer = None
_device = None
_use_fp16: bool = False
_temperature: float = 1.0
_secondary_temperature: float = 1.0
_optimal_threshold: float = 0.5
_secondary_optimal_threshold: float = 0.5
_primary_params: int = 0
_secondary_params: int = 0
_label_map: dict[int, str] = {0: "Real", 1: "Fake"}
_fake_idx: int = 1
_secondary_flip_probs: bool = False
_ensemble_config: Optional[dict] = None
_max_len: int = 512
_secondary_max_len: int = 256
_loaded: bool = False
_secondary_loaded: bool = False
_load_error: Optional[str] = None
# [Fix #10] Thread-safe singleton loading
_load_lock = threading.Lock()
_infer_lock = threading.Lock()

# Lightweight Romanized Hindi / Hinglish cues for multilingual weighting
# Tier 1: Unambiguous Romanized Hindi/Hinglish words (case-insensitive, non-English)
_HINGLISH_CUES_RE = re.compile(
    r"\b(?:hai|hain|nahi|nahin|kya|kyun|kyunki|kaise|kaisa|kaisi|aur|mein|"
    r"karne|karna|karta|karti|karte|kiya|karaya|karwaya|diya|liya|gaya|gayi|gaye|"
    r"sarkar|sarkari|bharat|desh|sach|jhoot|jhooth|jhoota|farzi|nakli|asli|afwah|"
    r"khabar|aaj|kal|liye|hoga|hogi|honge|hota|hoti|hote|"
    r"raha|rahi|rahe|wala|wale|wali|bhi|tha|thi|sakta|sakti|sakte|chahiye|"
    r"saath|baad|pehle|abhi|phir|bahut|bhot|bohot|zyada|sirf|bilkul|"
    r"puri|poori|tarah|apna|apni|apne|unka|unki|unke|iska|iski|iske|"
    r"humne|tumne|usne|inhone|unhone|bataya|bola|bolte|kaha|kahte|"
    r"galat|dosto|karo|sabhi|naya|nayi|naye|"
    r"milakar|peene|khane|bhejne|jayega|jaayega|jayenge|ailan|ghoshna|"
    r"rupaye|paise|dawa|ilaj|bimari|insaan|duniya|khatra|khatam|hamesha|"
    r"subah|raat|paani|pani|haldi|garam|chhupayi|chhupaya|pradhanmantri|mantri|jari|jaari)\b",
    re.IGNORECASE,
)

# Tier 2: Strictly lowercase short Romanized Hindi postpositions/pronouns
# (case-sensitive so English acronyms like NE/SE/PE/KO/PaaS never false-trigger)
_HINGLISH_PARTICLES_RE = re.compile(
    r"\b(?:ne|ko|ke|ki|ka|se|pe|paas|yeh|woh)\b"
)


_MAX_ML_INPUT_CHARS = 40_000


def _bound_ml_text(text: str) -> str:
    """Cap huge texts (head + tail) before tokenization/regex scans to prevent OOM."""
    if not isinstance(text, str):
        return ""
    if len(text) <= _MAX_ML_INPUT_CHARS:
        return text
    half = _MAX_ML_INPUT_CHARS // 2
    return text[:half] + "\n" + text[-half:]


def _is_non_latin_script_char(c: str) -> bool:
    """Return True for non-Latin scripts (Devanagari/Indic/Arabic/Cyrillic/CJK), ignoring Latin diacritics like é/ü."""
    cp = ord(c)
    if cp <= 0x024F or (0x1E00 <= cp <= 0x1EFF):
        return False
    # Combining diacritical marks for Latin (U+0300..U+036F) are not non-Latin scripts
    if 0x0300 <= cp <= 0x036F:
        return False
    return True


def _is_multilingual_or_hinglish(text: str) -> bool:
    """Detect Devanagari / non-Latin alphabetic scripts or strong Hinglish cues to route to XLM-RoBERTa."""
    if not text or not isinstance(text, str):
        return False
    bounded = _bound_ml_text(text)
    # Include Indic vowel signs (Mn/Mc) so Devanagari/Telugu/Gujarati matras are not undercounted
    script_chars = [c for c in bounded if c.isalpha() or unicodedata.category(c) in ("Mn", "Mc")]
    if script_chars:
        non_latin_script = sum(1 for c in script_chars if _is_non_latin_script_char(c))
        if (non_latin_script / len(script_chars)) >= 0.12:
            return True
    cue_hits = len(_HINGLISH_CUES_RE.findall(bounded))
    if cue_hits >= 2:
        return True
    particle_hits = len(_HINGLISH_PARTICLES_RE.findall(bounded))
    if (cue_hits >= 1 and particle_hits >= 2) or particle_hits >= 4:
        return True
    return False


def _sanitize_temperature(raw_val, default: float = 1.0) -> float:
    try:
        t = float(raw_val)
        if math.isfinite(t) and t > 0.0:
            return max(0.05, min(100.0, t))
    except (TypeError, ValueError):
        pass
    return default


def _resolve_fake_index(model_obj, fallback_label_map: dict[int, str]) -> int:
    """Resolve class index corresponding to 'Fake' from model.config.id2label or label_map."""
    cfg = getattr(model_obj, "config", None)
    id2label = getattr(cfg, "id2label", None) if cfg is not None else None
    if isinstance(id2label, dict):
        for k, v in id2label.items():
            if str(v).strip().lower() == "fake":
                try:
                    return int(k)
                except (TypeError, ValueError):
                    pass
    for k, v in fallback_label_map.items():
        if str(v).strip().lower() == "fake":
            return int(k)
    return 1


def _empty_accelerator_cache() -> None:
    if torch is None or _device is None:
        return
    try:
        dev_type = getattr(_device, "type", None)
        if dev_type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif (
            dev_type == "mps"
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and hasattr(torch, "mps")
            and hasattr(torch.mps, "empty_cache")
        ):
            torch.mps.empty_cache()
    except Exception:
        pass


def _load_json_safe(path: str) -> dict:
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception as e:
            logger.warning(f"⚠️  Failed to load {path}: {e}")
    return {}


def _has_model_weights(model_dir: str) -> bool:
    if not os.path.isdir(model_dir):
        return False
    has_cfg = os.path.isfile(os.path.join(model_dir, "config.json"))
    # Strictly require safetensors (blocks pickle-based pytorch_model.bin deserialization risks)
    has_weights = os.path.isfile(os.path.join(model_dir, "model.safetensors"))
    return has_cfg and has_weights


def get_device():
    """
    Auto-detect the best available PyTorch compute device:
      1. Optional FNDS_DEVICE env override ("cpu", "cuda", "mps")
      2. CUDA GPU (NVIDIA)
      3. Apple Silicon Metal Performance Shaders (MPS)
      4. CPU fallback
    """
    if torch is None:
        return None

    override = os.getenv("FNDS_DEVICE", "").strip().lower()
    if override in ("cpu", "cuda", "mps"):
        if override == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if override == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════


def _load_model_unlocked() -> bool:
    """Internal loader; caller MUST hold _load_lock."""
    global _model, _tokenizer, _secondary_model, _secondary_tokenizer
    global _device, _use_fp16, _temperature, _secondary_temperature
    global _optimal_threshold, _secondary_optimal_threshold
    global _primary_params, _secondary_params
    global _label_map, _fake_idx, _secondary_flip_probs, _ensemble_config
    global _max_len, _secondary_max_len
    global _loaded, _secondary_loaded, _load_error

    if torch is None:
        _load_error = "PyTorch is not installed; ML classification is unavailable"
        logger.warning("⚠️  %s", _load_error)
        return False

    if not os.path.isdir(MODEL_DIR):
        _load_error = f"Model directory not found: {MODEL_DIR}"
        logger.warning(f"⚠️  {_load_error}")
        return False

    # ── Load primary temperature config (guarded & clamped to [16, 512]) ──
    temp_config = _load_json_safe(TEMPERATURE_PATH)
    _temperature = 1.0
    _max_len = 512
    _label_map = {0: "Real", 1: "Fake"}
    if isinstance(temp_config, dict) and temp_config:
        _temperature = _sanitize_temperature(temp_config.get("temperature", 1.0))
        try:
            raw_ml = int(temp_config.get("max_len", 512))
            _max_len = max(16, min(512, raw_ml))
        except (TypeError, ValueError):
            _max_len = 512
        raw_label_map = temp_config.get("label_map")
        if isinstance(raw_label_map, dict) and raw_label_map:
            try:
                _label_map = {int(v): str(k) for k, v in raw_label_map.items()}
            except (TypeError, ValueError):
                _label_map = {0: "Real", 1: "Fake"}
        logger.info(f"✅ Temperature config loaded: T={_temperature:.4f}, max_len={_max_len}")
    else:
        logger.warning("⚠️  temperature.json not found. Using T=1.0 (uncalibrated).")

    # ── Load optional primary optimal threshold config ──
    _optimal_threshold = 0.5
    for thresh_path in OPTIMAL_THRESHOLD_PATHS:
        thresh_cfg = _load_json_safe(thresh_path)
        if thresh_cfg:
            try:
                parsed_t = float(thresh_cfg.get("optimal_threshold", thresh_cfg.get("threshold", 0.5)))
                if math.isfinite(parsed_t) and 0.0 < parsed_t < 1.0:
                    _optimal_threshold = parsed_t
                    logger.info(f"✅ Optimal threshold loaded: {_optimal_threshold:.4f} ({thresh_path})")
            except Exception as e:
                logger.warning(f"⚠️  Invalid optimal_threshold in {thresh_path}: {e}")
            break

    # Cache ensemble config at load time instead of re-reading from disk per claim
    _ensemble_config = _load_json_safe(ENSEMBLE_CONFIG_PATH)

    # ── Detect device (CUDA → Apple MPS → CPU) ──
    _device = get_device()
    force_fp32 = os.getenv("FNDS_FP32", "").strip().lower() in ("1", "true", "yes")
    _use_fp16 = (_device.type in ("cuda", "mps")) and not force_fp32
    dtype_label = "fp16" if _use_fp16 else "fp32"

    if _device.type == "cuda":
        logger.info(f"🖥️  Using CUDA GPU ({dtype_label}): {torch.cuda.get_device_name(0)}")
    elif _device.type == "mps":
        logger.info(f"🖥️  Using Apple Silicon MPS GPU ({dtype_label}) for fast inference")
    else:
        logger.info("🖥️  Using CPU (fp32) for inference")

    # ── Load primary model & tokenizer (Auto* supports RoBERTa & any HF classifier) ──
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(
            MODEL_DIR,
            use_fast=True,
            local_files_only=True,
            trust_remote_code=False,
        )
        _model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_DIR,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        )
        if _use_fp16:
            _model = _model.half()
        _model.to(_device)
        _model.eval()

        _primary_params = sum(p.numel() for p in _model.parameters())
        # Clamp max_len to model position embeddings ceiling
        max_pos = getattr(getattr(_model, "config", None), "max_position_embeddings", 514)
        if isinstance(max_pos, int) and max_pos > 18:
            _max_len = max(16, min(_max_len, max_pos - 2))
        _fake_idx = _resolve_fake_index(_model, _label_map)
        # Keep _label_map synchronized with resolved fake_idx so binary labels can never invert
        num_lbls = getattr(getattr(_model, "config", None), "num_labels", 2)
        if num_lbls == 2:
            _label_map = {1 - _fake_idx: "Real", _fake_idx: "Fake"}
        logger.info(
            f"✅ Primary classifier loaded: {_primary_params / 1e6:.2f}M params ({dtype_label}), "
            f"labels={_label_map}, fake_idx={_fake_idx}, device={_device}"
        )

        # ── Load optional Option A secondary multilingual model (XLM-RoBERTa-Large ~560M) ──
        _secondary_loaded = False
        _secondary_model = None
        _secondary_tokenizer = None
        _secondary_params = 0
        _secondary_flip_probs = False

        disable_ensemble = os.getenv("FNDS_DISABLE_ENSEMBLE", "").strip().lower() in ("1", "true", "yes")
        if not disable_ensemble and _has_model_weights(SECONDARY_MODEL_DIR):
            try:
                sec_temp_cfg = _load_json_safe(SECONDARY_TEMPERATURE_PATH)
                _secondary_temperature = _sanitize_temperature(
                    sec_temp_cfg.get("temperature", 1.0) if sec_temp_cfg else 1.0
                )
                try:
                    raw_sec_ml = int(sec_temp_cfg.get("max_len", 256)) if isinstance(sec_temp_cfg, dict) else 256
                    _secondary_max_len = max(16, min(512, raw_sec_ml))
                except (TypeError, ValueError):
                    _secondary_max_len = 256

                sec_thresh_cfg = _load_json_safe(SECONDARY_THRESHOLD_PATH)
                _secondary_optimal_threshold = 0.5
                if sec_thresh_cfg:
                    try:
                        raw_st = sec_thresh_cfg.get("optimal_threshold", sec_thresh_cfg.get("threshold", 0.5))
                        parsed_st = float(raw_st)
                        if math.isfinite(parsed_st) and 0.0 < parsed_st < 1.0:
                            _secondary_optimal_threshold = parsed_st
                    except (TypeError, ValueError):
                        pass

                _secondary_tokenizer = AutoTokenizer.from_pretrained(
                    SECONDARY_MODEL_DIR,
                    use_fast=True,
                    local_files_only=True,
                    trust_remote_code=False,
                )
                _secondary_model = AutoModelForSequenceClassification.from_pretrained(
                    SECONDARY_MODEL_DIR,
                    local_files_only=True,
                    use_safetensors=True,
                    trust_remote_code=False,
                )
                if _use_fp16:
                    _secondary_model = _secondary_model.half()
                _secondary_model.to(_device)
                _secondary_model.eval()

                sec_max_pos = getattr(getattr(_secondary_model, "config", None), "max_position_embeddings", 514)
                if isinstance(sec_max_pos, int) and sec_max_pos > 18:
                    _secondary_max_len = max(16, min(_secondary_max_len, sec_max_pos - 2))

                sec_fallback_map = _label_map
                if isinstance(sec_temp_cfg, dict) and isinstance(sec_temp_cfg.get("label_map"), dict):
                    try:
                        sec_fallback_map = {int(v): str(k) for k, v in sec_temp_cfg["label_map"].items()}
                    except (TypeError, ValueError):
                        sec_fallback_map = _label_map
                sec_fake_idx = _resolve_fake_index(_secondary_model, sec_fallback_map)
                _secondary_flip_probs = sec_fake_idx != _fake_idx

                _secondary_params = sum(p.numel() for p in _secondary_model.parameters())
                _secondary_loaded = True
                total_m = (_primary_params + _secondary_params) / 1e6
                logger.info(
                    f"✅ Option A Secondary classifier loaded: {_secondary_params / 1e6:.2f}M params "
                    f"(T={_secondary_temperature:.3f}, thresh={_secondary_optimal_threshold:.2f}) | "
                    f"Combined Ensemble = {total_m:.2f}M params!"
                )
            except Exception as sec_err:
                logger.warning(f"⚠️  Secondary Option A model failed to load (falling back to primary): {sec_err}")
                _secondary_model = None
                _secondary_tokenizer = None
                _secondary_loaded = False
                _secondary_params = 0
                _secondary_flip_probs = False

        _loaded = True
        _load_error = None
        return True

    except Exception as e:
        _model = None
        _tokenizer = None
        _secondary_model = None
        _secondary_tokenizer = None
        _primary_params = 0
        _secondary_params = 0
        _loaded = False
        _secondary_loaded = False
        _load_error = f"Failed to load model: {e}"
        logger.error(f"❌ {_load_error}", exc_info=True)
        return False


def load_model() -> bool:
    """
    Load the primary RoBERTa-Large classifier (355.36M) and, when present,
    the secondary XLM-RoBERTa-Large multilingual classifier (559.89M) for the
    Option A calibrated ~915M ensemble (~1.10B with Tier-5 DeBERTa NLI).

    Uses fp16 on Apple Silicon MPS / CUDA for 2x-3x faster inference & 50% lower RAM.
    """
    if _loaded:
        return True

    with _load_lock:
        if _loaded:
            return True
        return _load_model_unlocked()


def reload_models() -> bool:
    """Atomically release old models and force-reload primary + secondary models from disk."""
    global _model, _tokenizer, _secondary_model, _secondary_tokenizer
    global _primary_params, _secondary_params, _loaded, _secondary_loaded
    # Preserve strict _load_lock -> _infer_lock ordering across unload AND reload so no old GPU forward races with reload
    with _load_lock:
        with _infer_lock:
            _loaded = False
            _secondary_loaded = False
            _model = None
            _tokenizer = None
            _secondary_model = None
            _secondary_tokenizer = None
            _primary_params = 0
            _secondary_params = 0
            gc.collect()
            _empty_accelerator_cache()
            return _load_model_unlocked()


def is_model_loaded() -> bool:
    """Check if the model has been successfully loaded."""
    return _loaded


def get_load_error() -> Optional[str]:
    """Return the error message from the last load attempt, or None."""
    return _load_error


def get_model_info() -> dict:
    """Return active model architecture, parameter counts, calibration, and device telemetry."""
    with _load_lock:
        models = []
        if _loaded and _model is not None:
            models.append({
                "role": "primary",
                "model_name": os.path.basename(os.path.normpath(MODEL_DIR)),
                "params_m": round(_primary_params / 1e6, 2),
                "temperature": round(_temperature, 4),
                "threshold": round(_optimal_threshold, 4),
            })
        if _secondary_loaded and _secondary_model is not None:
            models.append({
                "role": "secondary_multilingual",
                "model_name": os.path.basename(os.path.normpath(SECONDARY_MODEL_DIR)),
                "params_m": round(_secondary_params / 1e6, 2),
                "temperature": round(_secondary_temperature, 4),
                "threshold": round(_secondary_optimal_threshold, 4),
            })
        return {
            "loaded": _loaded,
            "ensemble_active": bool(_loaded and _secondary_loaded),
            "models": models,
            "classifier_params_m": round(sum(m["params_m"] for m in models), 2),
            "device": str(_device) if _device is not None else "uninitialized",
            "dtype": "fp16" if _use_fp16 else "fp32",
        }


# ══════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION (with Sliding-Window Long-Article Scoring)
# ══════════════════════════════════════════════════════════════════════════════

SLIDING_WINDOW_MAX_CHUNKS = 6


def _select_window_indices(total_windows: int, max_chunks: int = SLIDING_WINDOW_MAX_CHUNKS) -> list[int]:
    """Select up to max_chunks evenly spaced windows, always keeping first (headline/lead) & last."""
    if total_windows <= max_chunks:
        return list(range(total_windows))
    if max_chunks <= 1:
        return [0]
    step = (total_windows - 1) / (max_chunks - 1)
    indices = sorted({int(round(i * step)) for i in range(max_chunks)})
    return indices[:max_chunks]


def _pool_window_probabilities(
    probs_cal_windows: "torch.Tensor",
    probs_raw_windows: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """
    Aggregate (W, C) window probability distributions into (1, C) using
    confidence-margin weighting + mild lead-window emphasis so strong
    misinformation signals inside a long article are not diluted by neutral filler.
    """
    n_win = probs_cal_windows.shape[0]
    if n_win <= 1:
        return probs_cal_windows[:1], probs_raw_windows[:1]

    # Margin from uniform 0.5 (higher confidence windows carry more weight)
    max_conf = probs_cal_windows.max(dim=-1).values
    margins = torch.clamp(max_conf - 0.5, min=0.0)
    weights = 1.0 + 2.5 * margins
    # Mild lead-paragraph emphasis (window 0 usually holds headline + lede)
    weights[0] = weights[0] * 1.25
    weights = weights / weights.sum().clamp(min=1e-6)
    weights = weights.unsqueeze(-1)  # (W, 1)

    pooled_cal = (probs_cal_windows * weights).sum(dim=0, keepdim=True)
    pooled_raw = (probs_raw_windows * weights).sum(dim=0, keepdim=True)
    # Normalize for strict simplex numerical hygiene
    pooled_cal = pooled_cal / pooled_cal.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    pooled_raw = pooled_raw / pooled_raw.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return pooled_cal, pooled_raw


def _infer_single_probs(
    model,
    tokenizer,
    text: str,
    max_len: int,
    temperature: float,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """
    Fast dynamic-length forward pass for short claims, automatically upgrading
    to batched overlapping sliding-window inference for long articles (> max_len tokens).
    Returns (probs_calibrated, probs_raw) as CPU float32 tensors of shape (1, num_labels).
    """
    text = _bound_ml_text(text or "")
    # Non-Latin scripts (Devanagari/Indic) expand to 2-3x more BPE tokens per character
    char_threshold = max(64, max_len) if _is_multilingual_or_hinglish(text) else max(64, max_len * 2)
    use_sliding = len(text) > char_threshold

    inputs = None
    if use_sliding:
        stride = max(16, max_len // 2)
        try:
            win_inputs = tokenizer(
                text,
                truncation=True,
                max_length=max_len,
                stride=stride,
                return_overflowing_tokens=True,
                padding=True,
                return_tensors="pt",
            )
            # Strip tokenizer metadata key not accepted by model.forward()
            win_inputs.pop("overflow_to_sample_mapping", None)
            num_windows = win_inputs["input_ids"].shape[0]
            if num_windows > 1:
                keep_idx = _select_window_indices(num_windows, SLIDING_WINDOW_MAX_CHUNKS)
                if len(keep_idx) < num_windows:
                    idx_t = torch.tensor(keep_idx, dtype=torch.long)
                    win_inputs = {k: v.index_select(0, idx_t) for k, v in win_inputs.items()}
                inputs = win_inputs
            else:
                inputs = win_inputs
        except (TypeError, ValueError, NotImplementedError):
            inputs = None

    if inputs is None:
        inputs = tokenizer(
            text,
            truncation=True,
            max_length=max_len,
            padding=False,
            return_tensors="pt",
        )

    target_device = _device
    try:
        first_param = next(model.parameters(), None)
        param_dev = getattr(first_param, "device", None) if first_param is not None else None
        if isinstance(param_dev, torch.device):
            target_device = param_dev
    except Exception:
        pass
    if target_device is not None:
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

    fallback_to_fp32 = False
    with _infer_lock, torch.inference_mode():
        outputs = model(**inputs)
        logits = outputs.logits.float().cpu()
        del outputs

        # Guard against FP16 overflow (NaN/Inf) on MPS/CUDA by retrying in float32
        if not torch.isfinite(logits).all():
            logger.warning("⚠️ Non-finite logits detected in FP16 inference; retrying in float32.")
            model.float()
            fallback_to_fp32 = True
            outputs = model(**inputs)
            logits = outputs.logits.float().cpu()
            del outputs
        del inputs
        if use_sliding and getattr(target_device, "type", None) == "mps":
            _empty_accelerator_cache()

    # Synchronize global FP16 flag & peer model cast under consistent lock ordering (_load_lock -> _infer_lock)
    if fallback_to_fp32:
        with _load_lock:
            with _infer_lock:
                global _use_fp16
                if _model is not None and _model is not model:
                    try:
                        _model.float()
                    except Exception:
                        pass
                if _secondary_model is not None and _secondary_model is not model:
                    try:
                        _secondary_model.float()
                    except Exception:
                        pass
                _use_fp16 = False

    if not torch.isfinite(logits).all():
        raise ValueError("Model produced non-finite (NaN/Inf) logits even in float32.")

    safe_temp = _sanitize_temperature(temperature, default=1.0)
    probs_raw = F.softmax(logits, dim=-1)
    scaled_logits = logits / max(safe_temp, 0.05)
    probs_calibrated = F.softmax(scaled_logits, dim=-1)

    if probs_calibrated.shape[0] > 1:
        return _pool_window_probabilities(probs_calibrated, probs_raw)
    return probs_calibrated, probs_raw


def classify(text: str) -> Optional[dict]:
    """
    Classify a single text as Real or Fake using the primary RoBERTa-Large model
    or the full Option A calibrated ensemble (RoBERTa-Large 355M + XLM-RoBERTa-Large 560M).

    Auto-loads models on first call (lazy singleton).

    Returns:
        {
            "label": "Real" | "Fake",
            "confidence": float,       # calibrated (post-temperature)
            "confidence_raw": float,    # uncalibrated (pre-temperature)
            "fake_probability": float, # calibrated P(Fake)
        }
        or None if the model is unavailable or input is empty.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    if not _loaded:
        if not load_model():
            return None

    # Thread-safe snapshot under _load_lock prevents mid-inference races with retrain._swap_model()
    with _load_lock:
        if not _loaded or _model is None or _tokenizer is None:
            return None
        model = _model
        tokenizer = _tokenizer
        max_len = _max_len
        temperature = _temperature
        opt_thresh = _optimal_threshold
        label_map = dict(_label_map)
        fake_idx = _fake_idx
        sec_loaded = _secondary_loaded
        sec_model = _secondary_model
        sec_tokenizer = _secondary_tokenizer
        sec_max_len = _secondary_max_len
        sec_temp = _secondary_temperature
        sec_thresh = _secondary_optimal_threshold
        sec_flip = _secondary_flip_probs
        ens_cfg = _ensemble_config

    if ens_cfg is None:
        ens_cfg = _load_json_safe(ENSEMBLE_CONFIG_PATH)

    try:
        # Option A Ensemble Pooling when secondary XLM-RoBERTa-Large is loaded
        if sec_loaded and sec_model is not None and sec_tokenizer is not None:
            # Language-aware dynamic weighting (cached from models/ensemble_config.json at load time)
            if _is_multilingual_or_hinglish(text):
                mw = ens_cfg.get("multilingual_weights", {}) if isinstance(ens_cfg, dict) else {}
                default_wp, default_ws = 0.0, 1.0
                raw_wp = mw.get("primary_roberta_355m", default_wp)
                raw_ws = mw.get("secondary_xlm_roberta_560m", default_ws)
            else:
                ew = ens_cfg.get("en_weights", {}) if isinstance(ens_cfg, dict) else {}
                default_wp, default_ws = 0.75, 0.25
                raw_wp = ew.get("primary_roberta_355m", default_wp)
                raw_ws = ew.get("secondary_xlm_roberta_560m", default_ws)

            try:
                w_primary = float(raw_wp)
                w_secondary = float(raw_ws)
                if (
                    not (math.isfinite(w_primary) and math.isfinite(w_secondary))
                    or w_primary < 0
                    or w_secondary < 0
                    or (w_primary + w_secondary) <= 0
                ):
                    w_primary, w_secondary = default_wp, default_ws
            except (TypeError, ValueError):
                w_primary, w_secondary = default_wp, default_ws

            w_sum = w_primary + w_secondary
            w_primary, w_secondary = w_primary / w_sum, w_secondary / w_sum

            # Zero-weight fast-path: skip primary RoBERTa completely on multilingual text (w_primary == 0)
            # to eliminate English-only Fake bias and cut Indic inference latency ~50%.
            if w_primary == 0.0 and w_secondary > 0.0:
                sec_cal = sec_raw = None
                try:
                    sec_cal, sec_raw = _infer_single_probs(
                        sec_model,
                        sec_tokenizer,
                        text,
                        sec_max_len,
                        sec_temp,
                    )
                except Exception as sec_inf_err:
                    logger.warning(f"⚠️ Secondary model inference failed; falling back to primary RoBERTa: {sec_inf_err}")

                if sec_cal is not None and sec_raw is not None and sec_cal.shape[-1] == 2:
                    if sec_flip:
                        sec_cal = sec_cal.flip(-1)
                        sec_raw = sec_raw.flip(-1)
                    real_idx = 1 - fake_idx
                    fake_prob = float(sec_cal[0, fake_idx].item())
                    predicted_idx = fake_idx if fake_prob >= sec_thresh else real_idx
                    label = "Fake" if predicted_idx == fake_idx else "Real"
                    confidence = float(sec_cal[0, predicted_idx].item())
                    confidence_raw = float(sec_raw[0, predicted_idx].item())
                    if not (math.isfinite(confidence) and math.isfinite(confidence_raw) and math.isfinite(fake_prob)):
                        return None
                    return {
                        "label": label,
                        "confidence": round(confidence, 4),
                        "confidence_raw": round(confidence_raw, 4),
                        "fake_probability": round(fake_prob, 4),
                    }
                # Secondary failed or non-binary: run primary once and drop to single-model return
                probs_cal, probs_raw = _infer_single_probs(model, tokenizer, text, max_len, temperature)
            else:
                probs_cal, probs_raw = _infer_single_probs(model, tokenizer, text, max_len, temperature)

                if w_secondary > 0.0 and probs_cal.shape[-1] == 2:
                    sec_cal = sec_raw = None
                    try:
                        sec_cal, sec_raw = _infer_single_probs(
                            sec_model,
                            sec_tokenizer,
                            text,
                            sec_max_len,
                            sec_temp,
                        )
                    except Exception as sec_inf_err:
                        logger.warning(f"⚠️ Secondary model inference failed; falling back to primary RoBERTa: {sec_inf_err}")

                    if sec_cal is not None and sec_raw is not None and sec_cal.shape[-1] == 2:
                        if sec_flip:
                            sec_cal = sec_cal.flip(-1)
                            sec_raw = sec_raw.flip(-1)

                        ens_cal = w_primary * probs_cal + w_secondary * sec_cal
                        ens_raw = w_primary * probs_raw + w_secondary * sec_raw
                        ens_thresh = w_primary * opt_thresh + w_secondary * sec_thresh

                        real_idx = 1 - fake_idx
                        fake_prob = float(ens_cal[0, fake_idx].item())
                        predicted_idx = fake_idx if fake_prob >= ens_thresh else real_idx
                        label = "Fake" if predicted_idx == fake_idx else "Real"
                        confidence = float(ens_cal[0, predicted_idx].item())
                        confidence_raw = float(ens_raw[0, predicted_idx].item())
                        if not (math.isfinite(confidence) and math.isfinite(confidence_raw) and math.isfinite(fake_prob)):
                            return None
                        return {
                            "label": label,
                            "confidence": round(confidence, 4),
                            "confidence_raw": round(confidence_raw, 4),
                            "fake_probability": round(fake_prob, 4),
                        }
        else:
            probs_cal, probs_raw = _infer_single_probs(model, tokenizer, text, max_len, temperature)

        # Single-model calibrated prediction (primary RoBERTa-Large)
        if probs_cal.shape[-1] == 2:
            real_idx = 1 - fake_idx
            fake_prob = float(probs_cal[0, fake_idx].item())
            predicted_idx = fake_idx if fake_prob >= opt_thresh else real_idx
            label = "Fake" if predicted_idx == fake_idx else "Real"
        else:
            predicted_idx = int(torch.argmax(probs_cal, dim=-1).item())
            label = label_map.get(predicted_idx, "Unknown")
            if 0 <= fake_idx < probs_cal.shape[-1]:
                fake_prob = float(probs_cal[0, fake_idx].item())
            else:
                pred_prob = float(probs_cal[0, predicted_idx].item())
                fake_prob = (1.0 - pred_prob) if str(label).lower() == "real" else pred_prob
        confidence = float(probs_cal[0, predicted_idx].item())
        confidence_raw = float(probs_raw[0, predicted_idx].item())
        if not (math.isfinite(confidence) and math.isfinite(confidence_raw) and math.isfinite(fake_prob)):
            return None

        return {
            "label": label,
            "confidence": round(confidence, 4),
            "confidence_raw": round(confidence_raw, 4),
            "fake_probability": round(fake_prob, 4),
        }

    except Exception as e:
        logger.error(f"❌ Classification error: {e}", exc_info=True)
        return None


def classify_batch(texts: list[str]) -> list[Optional[dict]]:
    """
    Classify multiple texts cleanly. Uses dynamic-length inference per claim
    so short claims finish in milliseconds without fixed-512 padding overhead.
    """
    if not texts:
        return []
    if not _loaded:
        if not load_model():
            return [None] * len(texts)

    return [classify(text) for text in texts]


# ══════════════════════════════════════════════════════════════════════════════
# STYLE ANALYSIS (display only — not fed into the model)
# ══════════════════════════════════════════════════════════════════════════════

# Clickbait patterns (case-insensitive, strictly non-capturing & bounded wildcards)
_CLICKBAIT_PATTERNS = [
    r"\byou won'?t believe\b",
    r"\bshocking\b",
    r"\bbreaking\b",
    r"\burgent\b",
    r"\bexclusive\b",
    r"\bbombshell\b",
    r"\bjust in\b",
    r"\balert\b",
    r"\bwhat happens next\b",
    r"\bthis is (?:huge|big|massive)\b",
    r"\beveryone is talking about\b",
    r"\bthey don'?t want you to know\b",
    r"\bthe truth about\b",
    r"\bwhat they'?re hiding\b",
    r"\bwill blow your mind\b",
    r"\bwhat [^.!?,\n]{1,60}? doesn'?t want you to (?:see|know|hear)\b",
    r"\b(?:share|spread) before [^.!?,\n]{1,60}? (?:delete|remove|ban)\b",
    r"\bneed to know\b",
    r"\bgoing viral\b",
    r"\bunbelievable\b",
]

_CLICKBAIT_RE = re.compile(
    "|".join(_CLICKBAIT_PATTERNS), re.IGNORECASE
)


def analyze_style(text: str) -> dict:
    """
    Compute regex-based style features from the input text.
    These are for display only — they are NOT fed into the RoBERTa model.

    Returns:
        {
            "caps_ratio": float,          # 0.0–1.0, fraction of uppercase letters
            "caps_flag": bool,            # True if caps_ratio > 0.3
            "exclamation_count": int,     # Number of ! characters
            "exclamation_flag": bool,     # True if count > 2
            "clickbait_score": int,       # Number of clickbait patterns matched
            "clickbait_flag": bool,       # True if score > 0
            "clickbait_matches": list,    # Matched clickbait phrases
        }
    """
    if not text or not text.strip():
        return {
            "caps_ratio": 0.0,
            "caps_flag": False,
            "exclamation_count": 0,
            "exclamation_flag": False,
            "clickbait_score": 0,
            "clickbait_flag": False,
            "clickbait_matches": [],
        }

    bounded = _bound_ml_text(text)

    # ── CAPS ratio ──
    alpha_chars = [c for c in bounded if c.isalpha()]
    if alpha_chars:
        caps_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
    else:
        caps_ratio = 0.0

    # ── Exclamation count ──
    exclamation_count = bounded.count("!")

    # ── Clickbait patterns ──
    clickbait_matches = [m.group(0) for m in _CLICKBAIT_RE.finditer(bounded)]
    clickbait_score = len(clickbait_matches)

    return {
        "caps_ratio": round(caps_ratio, 3),
        "caps_flag": caps_ratio > 0.3,
        "exclamation_count": exclamation_count,
        "exclamation_flag": exclamation_count > 2,
        "clickbait_score": clickbait_score,
        "clickbait_flag": clickbait_score > 0,
        "clickbait_matches": clickbait_matches,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SENSATIONALIST WORD HIGHLIGHTING
# ══════════════════════════════════════════════════════════════════════════════

# Loaded/sensationalist words (matched as whole words, case-insensitive)
_SENSATIONALIST_WORDS = [
    # Emotional amplifiers
    "devastating", "explosive", "outrageous", "horrifying", "terrifying",
    "catastrophic", "apocalyptic", "nightmare", "crisis", "chaos",
    "deadly", "lethal", "fatal", "destruction", "destroyed",
    # Superlatives / hype
    "incredible", "unbelievable", "unimaginable", "unprecedented",
    "revolutionary", "groundbreaking", "miracle", "game-changer",
    "bombshell", "massive", "enormous", "staggering",
    # Fear / urgency
    "dangerous", "alarming", "warning", "threat", "exposed",
    "scandal", "conspiracy", "cover-up", "coverup", "corrupt",
    "corruption", "treason", "traitor", "evil", "sinister",
    # Loaded political terms
    "radical", "extremist", "propaganda", "regime", "tyranny",
    "dictator", "authoritarian", "fascist", "marxist",
    # Clickbait emotional hooks
    "shocking", "stunned", "speechless", "furious", "outrage",
    "disgusting", "disgusted", "sickening", "insane", "crazy", "mad",
]

_SENSATIONALIST_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in _SENSATIONALIST_WORDS) + r")\b",
    re.IGNORECASE,
)


def find_highlights(text: str) -> list[str]:
    """
    Scan text for sensationalist/loaded words and return unique matches.
    Used by the frontend to highlight these words in the verdict card.

    Returns a deduplicated list of matched words (lowercased).
    """
    if not text or not isinstance(text, str):
        return []

    matches = _SENSATIONALIST_RE.findall(_bound_ml_text(text))
    # Deduplicate while preserving order, lowercase
    seen = set()
    result = []
    for m in matches:
        lower = m.lower()
        if lower not in seen:
            seen.add(lower)
            result.append(lower)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# UNIFIED ANALYSIS (used by the pipeline)
# ══════════════════════════════════════════════════════════════════════════════


def analyze(text: str) -> dict:
    """
    Run full ML analysis on a single text:
      1. RoBERTa classification (label + calibrated confidence)
      2. Style analysis (CAPS, exclamations, clickbait)
      3. Sensationalist highlights

    Returns a combined dict ready for the pipeline.
    """
    # Classification
    classification = classify(text)

    # Style analysis (always runs, even without model)
    style = analyze_style(text)

    # Sensationalist highlights (always runs)
    highlights = find_highlights(text)

    if classification:
        return {
            "ml_label": classification["label"],
            "ml_confidence": classification["confidence"],
            "ml_confidence_raw": classification["confidence_raw"],
            "highlights": highlights,
            "features": style,
        }
    else:
        # Model unavailable — return None for ML fields, still provide style info
        return {
            "ml_label": None,
            "ml_confidence": None,
            "ml_confidence_raw": None,
            "highlights": highlights,
            "features": style,
        }
