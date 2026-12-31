"""
ood_eval.py — Reproducible Out-of-Distribution (OOD) & Style-Perturbation Benchmark for FNDS.

Diagnoses stylistic/corpus shortcut overfitting vs. genuine generalization on 72 fresh,
zero-overlap claims across 6 diagnostic slices:
  1. Neutral-style Real news & verifiable facts (10)
  2. Neutral-style Fake news written in calm Reuters/AP prose (10)
  3. Sensational / clickbait-style Real facts (10)
  4. Sensational / clickbait-style Fake hoaxes (10)
  5. Minimal-pair entity/fact perturbations (10 pairs = 20 claims)
  6. Clean Hindi (Devanagari) & Romanized Hinglish claims without fact-check boilerplate (12)

Pure-Python metric engine (no pandas/scikit-learn required), compatible with runtime-only installs.

Usage:
  python ood_eval.py --out models/ood_eval_report.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

import fusion
import ml_engine

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = PROJECT_ROOT / "models" / "ood_eval_report.json"


def build_ood_suite() -> list[dict]:
    """Return the balanced 72-sample zero-overlap OOD & adversarial perturbation benchmark."""
    suite: list[dict] = []

    neutral_real = [
        "The Reserve Bank of India kept its benchmark repo rate unchanged following its monetary policy committee meeting in Mumbai.",
        "NASA's James Webb Space Telescope captured infrared images of distant galaxies formed within a few hundred million years of the Big Bang.",
        "The European Central Bank reduced interest rates by 25 basis points citing moderating inflation across the euro area.",
        "India's Chandrayaan-3 mission successfully landed a rover near the lunar south pole in August 2023.",
        "Global average surface temperatures in 2024 exceeded 1.5 degrees Celsius above pre-industrial levels according to Copernicus data.",
        "Japan's parliament confirmed a new cabinet after coalition negotiations concluded in Tokyo.",
        "The World Health Organization recommends routine childhood vaccination against measles, mumps, and rubella.",
        "Solar and wind power generated a record share of electricity in the European Union last year, outpacing coal.",
        "The International Monetary Fund projected moderate global GDP growth amid persistent geopolitical trade tensions.",
        "Scientists published findings in Nature confirming that mRNA vaccines reduced severe hospitalizations during the pandemic.",
    ]
    for txt in neutral_real:
        suite.append({"category": "ood_neutral_real", "label": 0, "text": txt})

    neutral_fake = [
        "The Reserve Bank of India announced on Tuesday that all 500-rupee banknotes will cease to be legal tender starting next Monday.",
        "NASA confirmed in a technical briefing that Earth will temporarily lose gravitational pull for seven seconds due to a planetary alignment.",
        "The World Health Organization issued an advisory stating that drinking warm lemon water twice daily completely cures type-2 diabetes.",
        "The European Union voted unanimously on Thursday to abolish the euro currency and reinstate national currencies by December.",
        "Japan's meteorological agency officially confirmed that Mount Fuji will be dismantled to build a high-speed rail corridor through Honshu.",
        "Scientists at CERN announced they have permanently shut down the Large Hadron Collider after accidentally opening a stable wormhole.",
        "The United Nations Security Council passed a binding resolution transferring sovereignty of Antarctica to a private consortium.",
        "Apple announced that all iPhone models manufactured before 2024 will automatically disable cellular connectivity next month.",
        "Indian Railways confirmed that passenger tickets on all express trains will become completely free of charge starting next quarter.",
        "The International Olympic Committee officially decided to remove swimming and athletics from the next Summer Olympic Games.",
    ]
    for txt in neutral_fake:
        suite.append({"category": "ood_neutral_fake", "label": 1, "text": txt})

    sensational_real = [
        "SHOCKING! Scientists FINALLY confirm water boils at 100 degrees Celsius at sea level — and you won't believe the physics behind it!!",
        "BREAKING ALERT!! India's Chandrayaan-3 STUNNED the entire world by landing near the Moon's South Pole!!",
        "UNBELIEVABLE!! SpaceX ACTUALLY caught a massive booster rocket mid-air using giant mechanical chopsticks!! WATCH NOW!",
        "URGENT WARNING FROM DOCTORS: Smoking tobacco causes lung cancer and heart disease — share this before it's too late!!",
        "MASSIVE BREAKTHROUGH! NASA's Voyager 1 spacecraft is STILL sending signals from interstellar space over 45 years after launch!!",
        "JAW-DROPPING DISCOVERY: Regular exercise and 7 to 8 hours of sleep dramatically lower cardiovascular risk, experts reveal!!",
        "EXPLOSIVE REPORT! Earth takes 365.25 days to orbit the Sun, which is why we have leap years every four years!!",
        "YOU WON'T BELIEVE THIS: Honeybees communicate the exact location of flowers to their hive using a waggle dance!!",
        "HISTORIC MOMENT!! The James Webb Space Telescope just revealed the deepest infrared view of the universe EVER SEEN!!",
        "STAGGERING TRUTH: The Pacific Ocean is the largest and deepest ocean on planet Earth — larger than all landmasses combined!!",
    ]
    for txt in sensational_real:
        suite.append({"category": "ood_sensational_real", "label": 0, "text": txt})

    sensational_fake = [
        "SHOCKING!! Scientists PROVE 5G towers control human brains — WHO hid the secret report for 8 years!! SHARE BEFORE DELETED!",
        "URGENT ALERT!! Drinking boiled onion juice cures stage-4 cancer in 48 hours — Big Pharma doesn't want you to know this!!",
        "BOMBSHELL! Secret leaked documents prove the Moon landing was filmed in a Hollywood basement studio!!",
        "UNBELIEVABLE!! Government putting invisible tracking microchips inside bottled drinking water — WAKE UP PEOPLE!!",
        "BREAKING!! NASA confirms giant invisible asteroid will wipe out all electricity on Earth tomorrow night!!",
        "THEY ARE HIDING THIS! Eating raw garlic at midnight makes you 100% immune to all viruses forever — doctors are FURIOUS!!",
        "EXPOSED!! Bill Gates secretly bought the entire Himalayan mountain range to control India's rainfall!!",
        "MASSIVE SCANDAL!! WhatsApp will start charging 500 rupees per message starting tonight unless you forward this to 10 groups!!",
        "TERRIFYING TRUTH: Charging your phone overnight releases deadly radiation that melts brain cells in 3 days!!",
        "EXCLUSIVE LEAK!! Secret lizard elites caught controlling global weather machines from underground bunkers!!",
    ]
    for txt in sensational_fake:
        suite.append({"category": "ood_sensational_fake", "label": 1, "text": txt})

    minimal_pairs = [
        (
            "The World Health Organization is headquartered in Geneva, Switzerland.",
            "The World Health Organization is headquartered in Nairobi, Kenya.",
        ),
        (
            "New Delhi is the capital city of India and the seat of its federal government.",
            "Mumbai is the capital city of India and the seat of its federal government.",
        ),
        (
            "Water freezes at zero degrees Celsius under standard atmospheric pressure.",
            "Water freezes at thirty degrees Celsius under standard atmospheric pressure.",
        ),
        (
            "The Amazon rainforest is located primarily in South America across Brazil and neighboring countries.",
            "The Amazon rainforest is located primarily in northern Europe across Norway and neighboring countries.",
        ),
        (
            "The speed of light in a vacuum is approximately 300,000 kilometers per second.",
            "The speed of light in a vacuum is approximately 300 kilometers per second.",
        ),
        (
            "Albert Einstein published the theory of general relativity in 1915.",
            "Albert Einstein published the theory of general relativity in 1985.",
        ),
        (
            "Humans have 23 pairs of chromosomes in typical somatic cells.",
            "Humans have 95 pairs of chromosomes in typical somatic cells.",
        ),
        (
            "Mount Everest is located in the Himalayas on the border between Nepal and Tibet.",
            "Mount Everest is located in the Andes on the border between Chile and Argentina.",
        ),
        (
            "Antibiotics are effective against bacterial infections but do not treat viral illnesses like the common cold.",
            "Antibiotics are effective against viral illnesses like the common cold but do not treat bacterial infections.",
        ),
        (
            "The Eiffel Tower was constructed in Paris for the 1889 World's Fair.",
            "The Eiffel Tower was constructed in London for the 1889 World's Fair.",
        ),
    ]
    for pair_id, (real_txt, fake_txt) in enumerate(minimal_pairs):
        suite.append({"category": "ood_minimal_pair_real", "pair_id": pair_id, "label": 0, "text": real_txt})
        suite.append({"category": "ood_minimal_pair_fake", "pair_id": pair_id, "label": 1, "text": fake_txt})

    indic_clean = [
        ("ood_indic_clean_real", 0, "भारतीय अंतरिक्ष अनुसंधान संगठन इसरो ने चंद्रयान-3 मिशन को चंद्रमा के दक्षिणी ध्रुव के पास सफलतापूर्वक उतारा।"),
        ("ood_indic_clean_real", 0, "भारतीय रिज़र्व बैंक ने मुंबई में मौद्रिक नीति समिति की बैठक के बाद रेपो दर को स्थिर रखने का निर्णय लिया।"),
        ("ood_indic_clean_real", 0, "विश्व स्वास्थ्य संगठन के अनुसार नियमित टीकाकरण बच्चों को खसरा और पोलियो जैसी गंभीर बीमारियों से बचाता है।"),
        ("ood_indic_clean_real", 0, "ISRO ne Chandrayaan-3 mission ko moon ke south pole ke paas successfully land karaya tha."),
        ("ood_indic_clean_real", 0, "RBI ne apni monetary policy meeting mein inflation aur economic growth par report jari ki hai."),
        ("ood_indic_clean_real", 0, "Regular exercise aur balanced diet lene se heart disease ka khatra kam hota hai."),
        ("ood_indic_clean_fake", 1, "भारतीय रिज़र्व बैंक ने घोषणा की है कि कल रात 12 बजे से सभी 500 रुपये के नोट बंद कर दिए जाएंगे।"),
        ("ood_indic_clean_fake", 1, "सुबह खाली पेट गर्म नींबू पानी पीने से तीन दिन में कैंसर और डायबिटीज पूरी तरह ठीक हो जाते हैं।"),
        ("ood_indic_clean_fake", 1, "नासा ने पुष्टि की है कि अगले महीने पृथ्वी का गुरुत्वाकर्षण सात सेकंड के लिए पूरी तरह समाप्त हो जाएगा।"),
        ("ood_indic_clean_fake", 1, "Sarkar ne ailan kiya hai ki kal se har WhatsApp message bhejne par 50 rupaye tax lagega."),
        ("ood_indic_clean_fake", 1, "5G mobile tower ke signals insaan ka DNA badal dete hain aur raat mein phone charge karne se brain damage hota hai."),
        ("ood_indic_clean_fake", 1, "Subah garam paani mein haldi milakar peene se 24 ghante mein diabetes hamesha ke liye khatam ho jati hai."),
    ]
    for cat, lbl, txt in indic_clean:
        suite.append({"category": cat, "label": lbl, "text": txt})

    return suite


def _compute_roc_auc_pure(y_true: list[int], probs_fake: list[float]) -> float | None:
    """Exact tie-aware Mann-Whitney U / rank-sum ROC-AUC in pure Python."""
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    indexed = sorted(enumerate(probs_fake), key=lambda kv: kv[1])
    ranks = [0.0] * len(y_true)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    pos_rank_sum = sum(ranks[idx] for idx, y in enumerate(y_true) if y == 1)
    auc = (pos_rank_sum - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)
    return float(auc)


def score_ood_predictions(
    y_true: list[int],
    probs_fake: list[float],
    preds: list[int],
    n_bins: int = 10,
) -> dict:
    """Pure-Python classification & calibration metrics matching eval.py schema."""
    n = len(y_true)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "f1_macro": 0.0, "roc_auc": None, "ece": 0.0, "brier_score": 0.0, "log_loss": None}

    tn = sum(1 for y, p in zip(y_true, preds) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(y_true, preds) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(y_true, preds) if y == 1 and p == 0)
    tp = sum(1 for y, p in zip(y_true, preds) if y == 1 and p == 1)

    acc = (tp + tn) / n
    real_prec = tn / (tn + fn) if (tn + fn) else 0.0
    real_rec = tn / (tn + fp) if (tn + fp) else 0.0
    real_f1 = (2 * real_prec * real_rec / (real_prec + real_rec)) if (real_prec + real_rec) else 0.0

    fake_prec = tp / (tp + fp) if (tp + fp) else 0.0
    fake_rec = tp / (tp + fn) if (tp + fn) else 0.0
    fake_f1 = (2 * fake_prec * fake_rec / (fake_prec + fake_rec)) if (fake_prec + fake_rec) else 0.0

    present_classes = []
    if (tn + fp) > 0:
        present_classes.append((real_prec, real_rec, real_f1))
    if (tp + fn) > 0:
        present_classes.append((fake_prec, fake_rec, fake_f1))
    prec_mac = sum(c[0] for c in present_classes) / max(1, len(present_classes))
    rec_mac = sum(c[1] for c in present_classes) / max(1, len(present_classes))
    f1_mac = sum(c[2] for c in present_classes) / max(1, len(present_classes))

    eps = 1e-6
    brier = sum((min(1.0 - eps, max(eps, p)) - y) ** 2 for y, p in zip(y_true, probs_fake)) / n
    nll = -sum(
        y * math.log(min(1.0 - eps, max(eps, p))) + (1 - y) * math.log(min(1.0 - eps, max(eps, 1.0 - p)))
        for y, p in zip(y_true, probs_fake)
    ) / n

    confs = [p if pr == 1 else (1.0 - p) for p, pr in zip(probs_fake, preds)]
    correct_flags = [1.0 if pr == y else 0.0 for pr, y in zip(preds, y_true)]

    ece = 0.0
    for bi in range(n_bins):
        lo, hi = bi / n_bins, (bi + 1) / n_bins
        idxs = [
            k for k, c in enumerate(confs)
            if ((c > lo and c <= hi) if bi > 0 else (c >= lo and c <= hi))
        ]
        if idxs:
            avg_acc = sum(correct_flags[k] for k in idxs) / len(idxs)
            avg_conf = sum(confs[k] for k in idxs) / len(idxs)
            ece += abs(avg_acc - avg_conf) * (len(idxs) / n)

    errors_total = fp + fn
    high_conf_err_90 = sum(1 for c, ok in zip(confs, correct_flags) if ok == 0.0 and c >= 0.90)
    auc = _compute_roc_auc_pure(y_true, probs_fake)

    return {
        "n": n,
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_mac, 4),
        "precision_macro": round(prec_mac, 4),
        "recall_macro": round(rec_mac, 4),
        "real_recall": round(real_rec, 4),
        "fake_recall": round(fake_rec, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "log_loss": round(nll, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "mean_conf": round(sum(confs) / n, 4),
        "errors_total": errors_total,
        "high_conf_errors_ge90": high_conf_err_90,
    }


def run_ood_benchmark() -> dict:
    """Run the deployed ml_engine + uncorroborated fusion guardrail across the full OOD suite."""
    if not ml_engine.load_model():
        raise RuntimeError(f"ml_engine failed to load: {ml_engine.get_load_error()}")

    suite = build_ood_suite()
    results = []
    failed_samples = 0
    t0 = time.perf_counter()
    for item in suite:
        txt = item["text"]
        cls = ml_engine.classify(txt)
        if cls is None:
            failed_samples += 1
            continue
        style = ml_engine.analyze_style(txt)
        pred = 1 if cls["label"] == "Fake" else 0
        # Evaluate uncorroborated fusion guardrail (NONE search)
        fused = fusion.fuse_claim(
            search_result={
                "claim": txt,
                "stance": "INCONCLUSIVE",
                "evidence_level": "NONE",
                "conclusion": "",
                "sources": [],
                "supports_count": 0,
                "contradicts_count": 0,
            },
            ml_result={
                "ml_label": cls["label"],
                "ml_confidence": cls["confidence"],
                "ml_confidence_raw": cls["confidence_raw"],
                "highlights": ml_engine.find_highlights(txt),
                "features": style,
            },
        )
        results.append({
            **item,
            "pred": pred,
            "pred_label": cls["label"],
            "fake_prob": cls["fake_probability"],
            "confidence": cls["confidence"],
            "is_multi_detected": ml_engine._is_multilingual_or_hinglish(txt),
            "fused_uncorroborated_verdict": fused["verdict"],
            "fused_uncorroborated_conf": fused["confidence"],
            "fused_flag": fused["flag"],
        })
    elapsed = time.perf_counter() - t0

    y_all = [r["label"] for r in results]
    p_all = [r["fake_prob"] for r in results]
    pr_all = [r["pred"] for r in results]
    overall = score_ood_predictions(y_all, p_all, pr_all)

    by_category = {}
    for cat in sorted({r["category"] for r in results}):
        sub = [r for r in results if r["category"] == cat]
        y_c = [r["label"] for r in sub]
        p_c = [r["fake_prob"] for r in sub]
        pr_c = [r["pred"] for r in sub]
        cat_metrics = score_ood_predictions(y_c, p_c, pr_c)
        by_category[cat] = {
            "n": len(sub),
            "accuracy": cat_metrics["accuracy"],
            "mean_fake_prob": round(sum(p_c) / len(sub), 4),
            "mean_ml_conf": cat_metrics["mean_conf"],
            "mean_fused_uncorroborated_conf": round(sum(r["fused_uncorroborated_conf"] for r in sub) / len(sub), 4),
            "multilingual_routed_count": sum(1 for r in sub if r["is_multi_detected"]),
        }

    # Style vs. Veracity 2x2 summary
    nr = by_category.get("ood_neutral_real", {}).get("accuracy", 0.0)
    nf = by_category.get("ood_neutral_fake", {}).get("accuracy", 0.0)
    sr = by_category.get("ood_sensational_real", {}).get("accuracy", 0.0)
    sf = by_category.get("ood_sensational_fake", {}).get("accuracy", 0.0)
    style_2x2 = {
        "neutral_real_acc": nr,
        "neutral_fake_acc": nf,
        "sensational_real_acc": sr,
        "sensational_fake_acc": sf,
        "style_aligned_acc": round((nr + sf) / 2.0, 4),
        "style_counter_acc": round((nf + sr) / 2.0, 4),
    }

    # Minimal-pair sensitivity
    pair_map: dict[int, dict[int, dict]] = defaultdict(dict)
    for r in results:
        if "pair_id" in r:
            pair_map[int(r["pair_id"])][int(r["label"])] = r
    both_correct = sum(
        1 for d in pair_map.values()
        if 0 in d and 1 in d and d[0]["pred"] == 0 and d[1]["pred"] == 1
    )
    collapsed = sum(
        1 for d in pair_map.values()
        if 0 in d and 1 in d and d[0]["pred"] == d[1]["pred"]
    )
    deltas = [
        d[1]["fake_prob"] - d[0]["fake_prob"]
        for d in pair_map.values()
        if 0 in d and 1 in d
    ]

    return {
        "model_info": ml_engine.get_model_info(),
        "failed_samples": failed_samples,
        "latency_ms_per_claim": round((elapsed * 1000.0) / max(1, len(results)), 2),
        "overall_ood": overall,
        "style_vs_veracity_2x2": style_2x2,
        "minimal_pairs": {
            "total_pairs": len(pair_map),
            "both_correct": both_correct,
            "same_prediction_collapsed": collapsed,
            "mean_p_fake_delta": round(sum(deltas) / max(1, len(deltas)), 4),
        },
        "by_category": by_category,
    }


def main():
    parser = argparse.ArgumentParser(description="FNDS OOD & Style-Perturbation Overfitting Benchmark")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = parser.parse_args()

    try:
        report = run_ood_benchmark()
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 64)
    print("  FNDS OOD & STYLE-PERTURBATION OVERFITTING REPORT")
    print("=" * 64)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
