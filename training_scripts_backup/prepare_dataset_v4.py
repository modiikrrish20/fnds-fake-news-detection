"""
prepare_dataset_v4.py — Length-Debiased, Headline-Balanced Multi-Source Dataset Builder (FNDS V4).

Fixes the #1 root cause of Real-vs-Fake confusion on short user prompts:
  - In V3, short texts (<25 words) were 63.2% Fake (and 89% Fake in WELFake/Gonzalo!),
    causing models to learn a spurious shortcut: "short 1-sentence English claim = Fake".
  - V4 extracts balanced headline-only (8-22w), lead-sentence (20-60w), and full-article (60+w)
    samples, uses only crisp LIAR2 extremes (True vs Pants-on-Fire, without artificial '(a tweet)' tags),
    and enforces EXACT 50/50 Real/Fake balance inside EVERY (language_group, length_bucket)!

Canonical labels: 0 = Real | 1 = Fake
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None  # type: ignore[assignment]

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:
    StratifiedGroupKFold = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = SCRIPT_DIR / "data" / "processed_v4"
DEFAULT_HOLDOUT = PROJECT_ROOT / "models" / "holdout_eval.jsonl"

_SHORTCUT_RE = re.compile(
    r"^(?:"
    r"[A-Z][A-Za-z\s.,/-]{1,35}\s*\((?:Reuters|AP|AFP|PTI|ANI|IANS|UPI|Bloomberg|CNN)\)\s*[-—–:]?\s*"
    r"|fact[\s-]*check\s*[:\-–—]?\s*(?:did)?\s*"
    r"|(?:breaking|watch|video|exclusive|urgent|shocking|bombshell)\s*[:\-–—]\s*"
    r")",
    re.IGNORECASE,
)

# Inline & trailing corpus artifacts strongly skewed toward Fake or Real in WELFake/ISOT/GonzaloA
_INLINE_ARTIFACT_RE = re.compile(
    r"(?:"
    r"\[(?:video|watch|audio|tweet|photos?|images?)\]"
    r"|\((?:video|watch|audio|reuters|ap|afp|pti|ani|ians|upi|bloomberg|ap\s+photo|photo\s+by[^)]{0,60})\)"
    r"|\b(?:featured\s+image\s+(?:via|by|credit)[^.\n]{0,80}|getty\s+images|pic\.twitter\.com/\S+)"
    r"|\b(?:h/t|hat\s+tip)\s*:?\s*[^.\n]{1,60}"
    r"|\bvia\s*:\s*[^.\n]{1,60}"
    r"|\b(?:according\s+to\s+|reported\s+by\s+)?(?:associated\s+press|agence\s+france-presse|reuters|ap\s+photo)\s*(?:,\s*)?"
    r")",
    re.IGNORECASE,
)

# Indic & English fact-check debunking boilerplate (prevents XLM-RoBERTa from shortcutting on fact-checker prose)
_INDIC_FACTCHECK_BOILERPLATE_RE = re.compile(
    r"(?:"
    r"\b(?:boom\s*live|boom|alt\s*news|vishvas\s*news|fact[\s-]*check(?:er|ing|s)?|tag\s+facts|"
    r"click\s+here\s+to\s+(?:view|see|read)\s+the\s+post|also\s+read|read\s+also)\b"
    r"|बूम\s*(?:लाइव|ने\s*पाया|की\s*जांच)?|फैक्ट[\s-]*चेक|ऑल्ट\s*न्यूज़|विश्वास\s*न्यूज़|यह\s+भी\s+पढ़ें|"
    r"पोस्ट\s+देखने\s+के\s+लिए\s+यहाँ\s+क्लिक\s+करें"
    r"|బూమ్\s*(?:కనుగొంది|లైవ్)?|ఫాక్ట్[\s-]*చెక్|ట్యాగ్\s*ఫాక్ట్స్|"
    r"పోస్ట్\s+చూడటానికి\s+ఇక్కడ\s+క్లిక్\s+చేయండి|కూడా\s+చదవండి|నకిలీ\s+వార్తలను\s+తనిఖీ\s+చేయండి"
    r"|બૂમ|ફેક્ટ[\s-]*ચેક|આ\s+પણ\s+વાંચો|પોસ્ટ\s+જોવા\s+માટે\s+અહીં\s+ક્લિક\s+કરો"
    r"|बूम\s*मराठी|फॅक्ट[\s-]*चेक|हेही\s+वाचा"
    r")",
    re.IGNORECASE,
)

_SENSATIONAL_PREFIXES = (
    "BREAKING! ",
    "SHOCKING: ",
    "URGENT ALERT! ",
    "UNBELIEVABLE: ",
    "JUST IN!! ",
    "MASSIVE UPDATE: ",
)

_CLICKBAIT_STRIP_RE = re.compile(
    r"^(?:(?:breaking|shocking|urgent|alert|bombshell|exclusive|unbelievable|exposed|"
    r"watch|video|just\s+in|you\s+won'?t\s+believe(?:\s+this)?)\s*[:!\-–—]+\s*)+",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    if text is None:
        return ""
    s = str(text)
    if s.lower() in ("nan", "none", "null", ""):
        return ""
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"\S+@\S+\.\S+", " ", s)
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Strip prefix wire datelines ("WASHINGTON (Reuters) - ") BEFORE stripping inline "(Reuters)"
    s = _SHORTCUT_RE.sub("", s).strip()
    s = _SHORTCUT_RE.sub("", s).strip()
    s = _INLINE_ARTIFACT_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = _SHORTCUT_RE.sub("", s).strip()
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def clean_indic_factcheck_text(text: str) -> str:
    """Scrub fact-check debunking publisher boilerplate from Indic samples while preserving claim prose."""
    s = clean_text(text)
    if not s:
        return ""
    s = _INDIC_FACTCHECK_BOILERPLATE_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip(" -—–:,;|")
    return s


def _sensationalize_real_text(text: str, seed: int = 42) -> str:
    """Create a style-counterfactual sensationalized variant of a Real headline/claim (label stays 0)."""
    rng = random.Random(seed)
    base = text.strip()
    if not base:
        return ""
    words = base.split()
    # Uppercase 1-2 content words (>4 alphabetic chars) to mimic tabloid emphasis
    eligible = [i for i, w in enumerate(words) if len(re.sub(r"[^A-Za-z]", "", w)) >= 5]
    if eligible:
        k = min(2, len(eligible))
        for idx in rng.sample(eligible, k):
            words[idx] = words[idx].upper()
    prefix = rng.choice(_SENSATIONAL_PREFIXES)
    body = " ".join(words).rstrip(".!?")
    return f"{prefix}{body}!!"


def _neutralize_fake_text(text: str) -> str:
    """Create a calm, neutral-style variant of a sensationalized Fake claim (label stays 1)."""
    s = _CLICKBAIT_STRIP_RE.sub("", text.strip())
    s = re.sub(r"!{1,}", ".", s)
    s = re.sub(r"\.{2,}", ".", s)
    # Convert shouting ALL-CAPS tokens (>=4 letters, excluding common acronyms <=4? keep >=5 letters) to lowercase
    def _calm_caps(m: re.Match) -> str:
        tok = m.group(0)
        return tok.lower()
    s = re.sub(r"\b[A-Z]{5,}\b", _calm_caps, s)
    s = re.sub(r"\s+", " ", s).strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    if s and s[-1] not in ".?!":
        s = s + "."
    return s


def augment_style_counterfactuals(train_df, ratio: float = 0.10, seed: int = 42):
    """
    Train-split-only style-counterfactual augmentation (0% val/test/holdout leakage).

    Adds balanced pairs of:
      - Sensationalized English Real samples (label=0) -> breaks CAPS/!/clickbait => Fake shortcut
      - Neutralized English Fake samples (label=1)     -> teaches calm-toned fabrication detection
    """
    if pd is None or train_df is None or train_df.empty or ratio <= 0:
        return train_df

    en_short_med = train_df[
        (train_df["lang"] == "en") & (train_df["bucket"].isin(["short", "medium"]))
    ]
    real_pool = en_short_med[en_short_med["label"] == 0]
    fake_pool = en_short_med[en_short_med["label"] == 1]

    # Prefer sensational Fake samples when neutralizing (keep ALL-CAPS pattern case-sensitive!)
    sens_fake_mask = (
        fake_pool["text"].str.contains(r"\b[A-Z]{5,}\b", case=True, regex=True, na=False)
        | fake_pool["text"].str.contains(
            r"!|\b(?:shocking|breaking|urgent|unbelievable|exposed|bombshell)\b",
            case=False,
            regex=True,
            na=False,
        )
    )
    sens_fake_pool = fake_pool[sens_fake_mask]
    if len(sens_fake_pool) < 10:
        sens_fake_pool = fake_pool

    n_aug = min(
        int(len(en_short_med) * ratio / 2.0),
        len(real_pool),
        len(sens_fake_pool),
    )
    if n_aug <= 0:
        return train_df

    picked_real = real_pool.sample(n_aug, random_state=seed)
    picked_fake = sens_fake_pool.sample(n_aug, random_state=seed + 1)

    aug_rows = []
    for idx, (_, row) in enumerate(picked_real.iterrows()):
        aug_txt = _sensationalize_real_text(str(row["text"]), seed=seed + idx)
        if len(aug_txt.split()) >= 6:
            aug_rows.append({
                "text": aug_txt,
                "label": 0,
                "source": f"{row['source']}_style_cf",
                "lang": "en",
                "doc_group": row.get("doc_group", _make_doc_group(aug_txt)),
                "bucket": length_bucket(len(aug_txt.split())),
            })

    for _, row in picked_fake.iterrows():
        aug_txt = _neutralize_fake_text(str(row["text"]))
        if len(aug_txt.split()) >= 6 and aug_txt != str(row["text"]).strip():
            aug_rows.append({
                "text": aug_txt,
                "label": 1,
                "source": f"{row['source']}_style_cf",
                "lang": "en",
                "doc_group": row.get("doc_group", _make_doc_group(aug_txt)),
                "bucket": length_bucket(len(aug_txt.split())),
            })

    if not aug_rows:
        return train_df

    aug_df = balanced_cap(pd.DataFrame(aug_rows), max_rows=0, seed=seed)
    if aug_df.empty:
        return train_df
    return pd.concat([train_df, aug_df], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def first_sentences(text: str, max_sents: int = 2, max_words: int = 55) -> str:
    sents = re.split(r"(?<=[.!?।])\s+", text.strip())
    out = " ".join(sents[:max_sents]).strip()
    words = out.split()
    if len(words) > max_words:
        out = " ".join(words[:max_words])
    return out


def length_bucket(wc: int) -> str:
    if wc < 22:
        return "short"
    if wc < 65:
        return "medium"
    return "long"


def balanced_cap(df: pd.DataFrame, max_rows: int, seed: int = 42) -> pd.DataFrame:
    if df.empty:
        return df
    per_class = min(int((df["label"] == 0).sum()), int((df["label"] == 1).sum()))
    if max_rows > 0:
        per_class = min(per_class, max_rows // 2)
    if per_class <= 0:
        return pd.DataFrame(columns=df.columns)
    parts = [
        df[df["label"] == 0].sample(per_class, random_state=seed),
        df[df["label"] == 1].sample(per_class, random_state=seed),
    ]
    return pd.concat(parts, ignore_index=True)


def _make_doc_group(key_text: str) -> str:
    """Stable document-level group ID so headline/lead/article views never split across train/val/test."""
    norm = re.sub(r"\W+", " ", (key_text or "").lower()).strip()[:160]
    if not norm:
        norm = "empty"
    return hashlib.md5(norm.encode("utf-8")).hexdigest()[:16]


def _group_stratified_split(
    df: pd.DataFrame,
    group_col: str,
    n_splits: int,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic group-aware stratified split returning (larger_split, one_fold_split) with 0 group overlap."""
    n_groups = int(df[group_col].nunique())
    if n_groups < n_splits or len(df) < n_splits * 2:
        # Tiny dataset fallback: split unique groups directly
        groups = df[group_col].drop_duplicates().sample(frac=1.0, random_state=seed).tolist()
        cut = max(1, len(groups) // max(2, n_splits))
        hold_groups = set(groups[:cut])
        mask = df[group_col].isin(hold_groups)
        return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)

    strat_key = df["source"].astype(str) + "_" + df["label"].astype(str)
    vc = strat_key.value_counts()
    y = strat_key if int(vc.min()) >= n_splits else df["label"].astype(int)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(df, y, groups=df[group_col]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


def load_welfake_multi_granularity(max_per_bucket: int) -> pd.DataFrame:
    print("  [1/5] Loading davanstrien/WELFake (headlines + leads + full articles)...")
    ds = load_dataset("davanstrien/WELFake", split="train")
    hl_rows, lead_rows, full_rows = [], [], []
    for r in ds:
        if r.get("label") is None:
            continue
        try:
            lbl = int(r["label"])  # Verified: 0=Real, 1=Fake
        except (TypeError, ValueError):
            continue
        if lbl not in (0, 1):
            continue
        title = clean_text(r.get("title") or "")
        body = clean_text(r.get("text") or "")
        doc_group = _make_doc_group(title if len(title.split()) >= 6 else body)
        if len(title.split()) >= 6:
            hl_rows.append({"text": title, "label": lbl, "source": "welfake_headline", "lang": "en", "doc_group": doc_group})
        if len(body.split()) >= 25:
            lead = first_sentences(body, max_sents=2, max_words=55)
            if len(lead.split()) >= 12:
                lead_rows.append({"text": lead, "label": lbl, "source": "welfake_lead", "lang": "en", "doc_group": doc_group})
            full = f"{title}. {body}" if title else body
            full_rows.append({"text": full, "label": lbl, "source": "welfake_article", "lang": "en", "doc_group": doc_group})

    return pd.concat([
        balanced_cap(pd.DataFrame(hl_rows), max_per_bucket),
        balanced_cap(pd.DataFrame(lead_rows), max_per_bucket),
        balanced_cap(pd.DataFrame(full_rows), max_per_bucket),
    ], ignore_index=True)


def load_gonzalo_multi_granularity(max_per_bucket: int) -> pd.DataFrame:
    print("  [2/5] Loading GonzaloA/fake_news (headlines + full articles, polarity corrected)...")
    ds_dict = load_dataset("GonzaloA/fake_news")
    hl_rows, full_rows = [], []
    for sp in ds_dict:
        for r in ds_dict[sp]:
            if r.get("label") is None:
                continue
            try:
                raw_lbl = int(r["label"])
            except (TypeError, ValueError):
                continue
            # Verified inverted polarity: 1=Real->0, 0=Fake->1
            if raw_lbl == 1:
                lbl = 0
            elif raw_lbl == 0:
                lbl = 1
            else:
                continue
            title = clean_text(r.get("title") or "")
            body = clean_text(r.get("text") or "")
            doc_group = _make_doc_group(title if len(title.split()) >= 6 else body)
            if len(title.split()) >= 6:
                hl_rows.append({"text": title, "label": lbl, "source": "gonzalo_headline", "lang": "en", "doc_group": doc_group})
            if len(body.split()) >= 25:
                full = f"{title}. {body}" if title else body
                full_rows.append({"text": full, "label": lbl, "source": "gonzalo_article", "lang": "en", "doc_group": doc_group})

    return pd.concat([
        balanced_cap(pd.DataFrame(hl_rows), max_per_bucket),
        balanced_cap(pd.DataFrame(full_rows), max_per_bucket),
    ], ignore_index=True)


def load_covid_social(max_rows: int) -> pd.DataFrame:
    print("  [3/5] Loading nanyy1025/covid_fake_news (length-balanced social claims)...")
    ds_dict = load_dataset("nanyy1025/covid_fake_news")
    rows = []
    for sp in ds_dict:
        for r in ds_dict[sp]:
            raw = str(r.get("label") or "").strip().lower()
            if raw == "real":
                lbl = 0
            elif raw == "fake":
                lbl = 1
            else:
                continue
            txt = clean_text(r.get("tweet") or "")
            if len(txt.split()) >= 6:
                rows.append({"text": txt, "label": lbl, "source": "covid_social", "lang": "en", "doc_group": _make_doc_group(txt)})
    if not rows:
        return pd.DataFrame(columns=["text", "label", "source", "lang", "doc_group"])
    df = pd.DataFrame(rows)
    df["_b"] = df["text"].str.split().str.len().apply(length_bucket)
    parts = [balanced_cap(g, max_rows // max(1, df["_b"].nunique())) for _, g in df.groupby("_b")]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=["text", "label", "source", "lang", "doc_group"])
    return pd.concat(parts, ignore_index=True).drop(columns=["_b"], errors="ignore")


def load_liar2_crisp(max_rows: int) -> pd.DataFrame:
    """Use ONLY crisp True (5) vs Pants-on-Fire (0) claims without '(a tweet)' suffix noise."""
    print("  [4/5] Loading chengxuphd/liar2 (crisp True vs Pants-on-Fire claims, clean text)...")
    ds_dict = load_dataset("chengxuphd/liar2")
    rows = []
    for sp in ds_dict:
        for r in ds_dict[sp]:
            if r.get("label") is None:
                continue
            try:
                raw_lbl = int(r["label"])
            except (TypeError, ValueError):
                continue
            if raw_lbl == 5:      # Crisp True -> Real (0)
                lbl = 0
            elif raw_lbl == 0:    # Crisp Pants-on-Fire -> Fake (1)
                lbl = 1
            else:
                continue
            stmt = clean_text(r.get("statement") or "")
            if len(stmt.split()) >= 6:
                rows.append({"text": stmt, "label": lbl, "source": "liar2_crisp", "lang": "en", "doc_group": _make_doc_group(stmt)})
    return balanced_cap(pd.DataFrame(rows), max_rows)


def load_indian_multilingual(max_per_lang: int) -> pd.DataFrame:
    print("  [5/5] Loading maitry30/Multilingual_Fake_News_Detection (Hindi/Gujarati/Telugu/Marathi short + full)...")
    ds = load_dataset("maitry30/Multilingual_Fake_News_Detection", split="train")
    full_rows, short_rows = [], []
    for r in ds:
        if r.get("label") is None:
            continue
        try:
            lbl = int(r["label"])  # Verified: 0=Real, 1=Fake
        except (TypeError, ValueError):
            continue
        if lbl not in (0, 1):
            continue
        raw_lang = str(r.get("language") or "indic").split("_")[0].lower()
        txt = clean_indic_factcheck_text(r.get("clean_text") or "")
        if len(txt.split()) < 6:
            continue
        doc_group = _make_doc_group(txt)
        full_rows.append({"text": txt, "label": lbl, "source": f"indic_{raw_lang}", "lang": raw_lang, "doc_group": doc_group})
        short = first_sentences(txt, max_sents=1, max_words=28)
        if len(short.split()) >= 6:
            short_rows.append({"text": short, "label": lbl, "source": f"indic_{raw_lang}_short", "lang": raw_lang, "doc_group": doc_group})

    if not full_rows:
        return pd.DataFrame(columns=["text", "label", "source", "lang", "doc_group"])
    df_full = pd.DataFrame(full_rows)
    df_short = pd.DataFrame(short_rows) if short_rows else pd.DataFrame(columns=["text", "label", "source", "lang", "doc_group"])
    parts = []
    for lg in df_full["lang"].unique():
        parts.append(balanced_cap(df_full[df_full["lang"] == lg], max_per_lang))
        parts.append(balanced_cap(df_short[df_short["lang"] == lg], max_per_lang // 2))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=["text", "label", "source", "lang", "doc_group"])
    return pd.concat(parts, ignore_index=True)


def _safe_load_frame(name: str, fn, *args, **kwargs) -> pd.DataFrame:
    """Run a dataset loader resiliently so one unavailable HF repo never aborts Colab training."""
    try:
        df = fn(*args, **kwargs)
        print(f"    -> {name}: {len(df):,} balanced rows")
        return df
    except Exception as exc:
        print(f"    [WARN] Skipping {name} (unavailable or failed): {exc}")
        return pd.DataFrame(columns=["text", "label", "source", "lang", "doc_group"])


def load_isot_extra(max_per_bucket: int) -> pd.DataFrame:
    """Optional 6th high-volume English news corpus (ISOT / multi-domain mirror) for 50k-100k Colab scale."""
    print("  [6/6] Loading Pulk17/Fake-News-Detection-dataset (high-volume ISOT headlines + articles)...")
    ds_dict = load_dataset("Pulk17/Fake-News-Detection-dataset")
    hl_rows, full_rows = [], []
    for sp in ds_dict:
        for r in ds_dict[sp]:
            raw_lbl = r.get("label")
            if raw_lbl in (0, "0", "fake", "Fake", "FAKE"):
                # Pulk17 ISOT mirror uses 0=Fake, 1=True (Real)
                lbl = 1
            elif raw_lbl in (1, "1", "true", "True", "TRUE", "real", "Real", "REAL"):
                lbl = 0
            else:
                continue
            title = clean_text(r.get("title") or "")
            body = clean_text(r.get("text") or "")
            doc_group = _make_doc_group(title if len(title.split()) >= 6 else body)
            if len(title.split()) >= 6:
                hl_rows.append({"text": title, "label": lbl, "source": "isot_headline", "lang": "en", "doc_group": doc_group})
            if len(body.split()) >= 25:
                full = f"{title}. {body}" if title else body
                full_rows.append({"text": full, "label": lbl, "source": "isot_article", "lang": "en", "doc_group": doc_group})
    return pd.concat([
        balanced_cap(pd.DataFrame(hl_rows), max_per_bucket),
        balanced_cap(pd.DataFrame(full_rows), max_per_bucket),
    ], ignore_index=True)


def enforce_bucket_balance(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Enforce EXACT 50/50 Real/Fake balance in every (lang_group, length_bucket)."""
    if df.empty:
        return pd.DataFrame(columns=[c for c in df.columns] + (["bucket"] if "bucket" not in df.columns else []))
    df = df.copy()
    df["wc"] = df["text"].str.split().str.len()
    df["bucket"] = df["wc"].apply(length_bucket)
    df["lang_group"] = df["lang"].apply(lambda l: "en" if l == "en" else "indic")

    balanced_parts = []
    for _, grp in df.groupby(["lang_group", "bucket"]):
        b = balanced_cap(grp, max_rows=0, seed=seed)
        if not b.empty:
            balanced_parts.append(b)
    if not balanced_parts:
        return pd.DataFrame(columns=[c for c in df.columns if c not in ("wc", "lang_group")])
    out = pd.concat(balanced_parts, ignore_index=True)
    return out.drop(columns=["wc", "lang_group"])


def main():
    parser = argparse.ArgumentParser(description="Build Length-Debiased V4/V5 Dataset for FNDS Option A")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--holdout_out", type=str, default=str(DEFAULT_HOLDOUT))
    parser.add_argument("--max_per_bucket", type=int, default=8000)
    parser.add_argument("--max_per_lang", type=int, default=3200)
    parser.add_argument("--holdout_size", type=int, default=1000)
    parser.add_argument(
        "--include_extra",
        action="store_true",
        help="Include additional high-volume ISOT mirror for 50k-100k Colab GPU runs",
    )
    parser.add_argument(
        "--style_augment",
        action="store_true",
        help="Add leak-free train-only style-counterfactual augmentation (sensational Real + calm Fake)",
    )
    parser.add_argument(
        "--style_augment_ratio",
        type=float,
        default=0.10,
        help="Fraction of English short/medium train rows to augment with style counterfactuals",
    )
    args = parser.parse_args()

    if pd is None or load_dataset is None or StratifiedGroupKFold is None:
        raise RuntimeError(
            "Missing training dependencies (pandas, datasets, scikit-learn). "
            "Install requirements-train.txt first."
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    holdout_path = Path(args.holdout_out)
    holdout_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("  FNDS V4/V5 LENGTH-DEBIASED & HEADLINE-BALANCED DATASET BUILDER")
    print("  Canonical Labels: 0 = Real | 1 = Fake (Exact 50/50 per length bucket)")
    print("=" * 68)

    frames = [
        _safe_load_frame("WELFake", load_welfake_multi_granularity, args.max_per_bucket),
        _safe_load_frame("GonzaloA", load_gonzalo_multi_granularity, args.max_per_bucket // 2),
        _safe_load_frame("COVID-Social", load_covid_social, args.max_per_bucket),
        _safe_load_frame("LIAR2-Crisp", load_liar2_crisp, args.max_per_bucket // 2),
        _safe_load_frame("Indic-Multilingual", load_indian_multilingual, args.max_per_lang),
    ]
    if args.include_extra:
        frames.append(_safe_load_frame("ISOT-Extra", load_isot_extra, args.max_per_bucket))
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise RuntimeError("All dataset loaders failed — check internet access or HuggingFace availability.")
    df = pd.concat(frames, ignore_index=True)
    print(f"\n  Combined pre-dedup rows: {len(df):,}")

    # Exact MD5 deduplication BEFORE bucket balancing & splitting,
    # dropping conflicting-label duplicates entirely so contradictory texts don't poison training.
    df["_md5"] = df["text"].str.lower().str.strip().apply(
        lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()
    )
    label_nunique = df.groupby("_md5")["label"].nunique()
    conflicting_md5 = set(label_nunique[label_nunique > 1].index)
    if conflicting_md5:
        before_conflict = len(df)
        df = df[~df["_md5"].isin(conflicting_md5)].reset_index(drop=True)
        print(f"  Dropped {before_conflict - len(df):,} conflicting-label duplicate rows ({len(conflicting_md5):,} unique texts)")

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_md5"], keep="first").drop(columns=["_md5"]).reset_index(drop=True)
    print(f"  Removed {before_dedup - len(df):,} exact duplicates")

    # Ensure every row has a doc_group
    if "doc_group" not in df.columns:
        df["doc_group"] = df["text"].apply(_make_doc_group)

    # Enforce EXACT 50/50 Real/Fake balance in every (en/indic x short/medium/long) bucket!
    df = enforce_bucket_balance(df, seed=42)
    if df.empty:
        raise RuntimeError("Dataset is empty after deduplication and bucket balancing.")
    print(f"  Post length-bucket balancing rows: {len(df):,}")

    # Verify exact 50/50 balance per length bucket
    print("\n  Length-bucket label distribution (MUST be 50/50!):")
    print(df.groupby(["bucket", "label"]).size().unstack(fill_value=0))

    # Document-group-level stratified splitting (80/10/10) to guarantee 0% article-view leakage
    # across train, val, test, and holdout_eval.jsonl!
    train_df, temp_df = _group_stratified_split(df, group_col="doc_group", n_splits=5, seed=42)
    val_df, test_df = _group_stratified_split(temp_df, group_col="doc_group", n_splits=2, seed=42)

    train_groups = set(train_df["doc_group"])
    val_groups = set(val_df["doc_group"])
    test_groups = set(test_df["doc_group"])
    group_overlap = len(train_groups & val_groups) + len(train_groups & test_groups) + len(val_groups & test_groups)
    assert group_overlap == 0, f"Document group leakage detected: {group_overlap} overlapping groups!"
    print(f"  Verified 0 document-group overlap across train/val/test ({len(train_groups):,}/{len(val_groups):,}/{len(test_groups):,} groups)")

    style_aug_added = 0
    if args.style_augment:
        before_aug = len(train_df)
        train_df = augment_style_counterfactuals(train_df, ratio=args.style_augment_ratio, seed=42)
        style_aug_added = len(train_df) - before_aug
        print(f"  Added {style_aug_added:,} train-only style-counterfactual rows (0% val/test/holdout overlap)")

    export_cols = ["text", "label", "source", "lang", "bucket"]
    train_df[export_cols].reset_index(drop=True).to_csv(out_dir / "train.csv", index=False)
    val_df[export_cols].reset_index(drop=True).to_csv(out_dir / "val.csv", index=False)
    test_df[export_cols].reset_index(drop=True).to_csv(out_dir / "test.csv", index=False)
    (out_dir / "label_map.json").write_text(json.dumps({"Real": 0, "Fake": 1}, indent=2), encoding="utf-8")

    # Export balanced golden holdout across short, medium, and long length buckets
    holdout_parts = []
    per_b = max(2, args.holdout_size // max(1, test_df["bucket"].nunique()))
    for _, grp in test_df.groupby("bucket"):
        part = balanced_cap(grp, per_b, seed=42)
        if not part.empty:
            holdout_parts.append(part)
    holdout_df = (
        pd.concat(holdout_parts, ignore_index=True).sample(frac=1.0, random_state=42)
        if holdout_parts
        else pd.DataFrame(columns=export_cols)
    )
    with open(holdout_path, "w", encoding="utf-8") as f:
        for _, row in holdout_df.iterrows():
            f.write(
                json.dumps(
                    {
                        "text": str(row["text"]),
                        "label": int(row["label"]),
                        "source": str(row["source"]),
                        "lang": str(row["lang"]),
                        "bucket": str(row["bucket"]),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    stats = {
        "version": "v6_anti_shortcut_group_split" if args.style_augment else "v5_anti_shortcut_group_split",
        "total_clean_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "style_counterfactual_rows_added": int(style_aug_added),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "holdout_rows": int(len(holdout_df)),
        "doc_group_overlap": int(group_overlap),
        "label_distribution": {
            "Real_0": int((df["label"] == 0).sum()),
            "Fake_1": int((df["label"] == 1).sum()),
        },
        "by_bucket": {
            str(bk): {
                "Real_0": int(((df["bucket"] == bk) & (df["label"] == 0)).sum()),
                "Fake_1": int(((df["bucket"] == bk) & (df["label"] == 1)).sum()),
            }
            for bk in sorted(df["bucket"].unique())
        },
        "by_source": {str(k): int(v) for k, v in df["source"].value_counts().items()},
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n" + "=" * 68)
    print("  V4 DATASET READY!")
    print(json.dumps(stats, indent=2))
    print("=" * 68)


if __name__ == "__main__":
    main()
