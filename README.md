# FNDS — Hybrid Fake News Detection System 

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](<https://img.shields.io/badge/FastAPI-Async%20%2B%20WebSocket-009688?style=flat-square&logo=fastapi&logoColor=white>)
![PyTorch](<https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA%20%7C%20CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white>)
![Ensemble Params](<https://img.shields.io/badge/ML%20Ensemble-915.25M%20Params-6366F1?style=flat-square>)
![Holdout Accuracy](<https://img.shields.io/badge/Holdout%20Accuracy-96.75%25-10B981?style=flat-square>)
![ECE Calibration](<https://img.shields.io/badge/ECE-0.0087%20(Calibrated)-0EA5E9?style=flat-square>)
![Tests](<https://img.shields.io/badge/Pytest-434%20Passed%20(12%20Suites)-22C55E?style=flat-square&logo=pytest&logoColor=white>)
![Docker](<https://img.shields.io/badge/Docker-Hardened%20Non--Root-2496ED?style=flat-square&logo=docker&logoColor=white>)

> **An enterprise-grade, multi-signal fake news detection, visual forensics, and real-time fact-checking platform.**
> Fuses a calibrated **915.25M-parameter multilingual Dual-Encoder ML ensemble**, **live web search grounding with 3-tier source credibility**, **multimodal Vision OCR forensics**, and **adaptive natural-tone AI synthesis** inside a hardened FastAPI + WebSocket intelligence workbench.

---

## Table of Contents

1. [Core Capabilities](#1-core-capabilities)
2. [System Architecture &amp; Cascading Fusion](#2-system-architecture--cascading-fusion)
3. [V5 Empirical Benchmarks &amp; Model Card](#3-v5-empirical-benchmarks--model-card)
4. [ML Architecture, Datasets (13 Corpora) &amp; Calibration](#4-ml-architecture-datasets-13-corpora--calibration)
5. [Quick Start &amp; Deployment (Local &amp; Docker)](#5-quick-start--deployment-local--docker)
6. [Configuration &amp; Environment Variables](#6-configuration--environment-variables)
7. [API &amp; WebSocket Reference](#7-api--websocket-reference)
8. [Training &amp; Evaluation Kit (Google Colab L4 &amp; Local CLI)](#8-training--evaluation-kit-google-colab-l4--local-cli)
9. [Frontend Architecture (Neo-Glass Intelligence Canvas)](#9-frontend-architecture-neo-glass-intelligence-canvas)
10. [Security Hardening &amp; Anti-Poisoning Retraining](#10-security-hardening--anti-poisoning-retraining)
11. [Automated Testing &amp; CI/CD](#11-automated-testing--cicd)
12. [Project Directory Structure](#12-project-directory-structure)
13. [Troubleshooting](#13-troubleshooting)
14. [Development Milestones &amp; License](#14-development-milestones--license)

---

## 1. Core Capabilities

| Pillar                                    | What FNDS Delivers                                                                                                                                                                                                                                                                                                                                       |
| :---------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Multimodal Verification**         | Fact-checks **plain-text claims**, **live news URLs** (Trafilatura + Playwright deep extraction), and **uploaded screenshots / images** (Vision OCR + visual manipulation forensics).                                                                                                                                                  |
| **915.25M Calibrated ML Ensemble**  | Dual-encoder `FacebookAI/roberta-large` (**355.36M**) + `FacebookAI/xlm-roberta-large` (**559.89M**) with language-aware weighting (`75/25` English, `0/100` Hindi / Hinglish / Indic / 100 languages — skipping English-only RoBERTa on Indic scripts for zero bias & ~50% lower Indic latency) running locally on Apple MPS FP16. |
| **Real-Time Live Grounding**        | Cross-checks extracted claims against DuckDuckGo, Wikipedia, and live news scraping with a **3-tier domain credibility engine** (`credibility.py`) and an **AI factual knowledge cross-check fallback** when live web results are sparse.                                                                                                  |
| **Bayesian Cascading Fusion**       | 6-case priority decision tree (`fusion.py`) combining Search Grounding, Calibrated ML, and Visual Forensics — with an **anti-whitewashing guardrail** preventing satire or low-credibility sites from overriding ML.                                                                                                                            |
| **Adaptive Natural-Tone Synthesis** | Replaces robotic templates with **8 contextual tone profiles** (reassuring health, visual forensics, nuanced mixed verdicts, honest unverified, multi-claim briefings, etc.) powered by fast free-tier cloud LLMs (**Groq → Gemini → OpenCode Zen**).                                                                                      |
| **Multi-Chat Real-Time SPA**        | Neo-Glass Intelligence Canvas with Dark/Light modes, **concurrent multi-conversation execution**, live WebSocket step progress, instant Stop/Cancel with circuit breaker, and one-click self-contained HTML report export.                                                                                                                         |
| **Security & Anti-Poisoning**       | Hardened against SSRF, XSS, SQLi, CSRF, path traversal, MIME spoofing, and LLM prompt injection; continuous feedback retraining gated by 5-criteria genuineness scoring and a frozen `1,998`-sample golden holdout anchor.                                                                                                                             |

---

## 2. System Architecture & Cascading Fusion

### End-to-End Verification Pipeline

```text
                      ┌──────────────────────────────────────────────┐
                      │   User Input: Text │ News URL │ Screenshot   │
                      └──────────────────────┬───────────────────────┘
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │  [1] Sanitization & Security Guard           │
                      │  sanitizer.py • SSRF/XSS/MIME • 10 req/min   │
                      └──────────────────────┬───────────────────────┘
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │  [2] Multimodal Extraction & Claim Splitting │
                      │  extractor.py • Trafilatura/Playwright • OCR │
                      │  + SHA-256 24h Claim Cache (cache.py)        │
                      └─────────────┬──────────────────┬─────────────┘
                                    │                  │
                 ┌──────────────────▼───┐          ┌───▼───────────────────────────┐
                 │ [3A] Local ML Engine │          │ [3B] Live Web Grounding       │
                 │ ml_engine.py (MPS)   │          │ retriever.py + credibility.py │
                 │ RoBERTa-Large 355M   │          │ DuckDuckGo • Wiki • Scraping  │
                 │ XLM-RoBERTa  560M    │          │ 3-Tier Domain Credibility     │
                 │ Temp-Scaled Softmax  │          │ + AI Knowledge Cross-Check    │
                 └──────────────────┬───┘          └───┬───────────────────────────┘
                                    │                  │
                                    └────────┬─────────┘
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │  [4] Cascading Bayesian Fusion (fusion.py)   │
                      │  6-Case Decision Tree + Credibility Guardrail│
                      └──────────────────────┬───────────────────────┘
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │  [5] Adaptive AI Synthesis (extractor.py)    │
                      │  8 Contextual Tone Profiles (Groq / Gemini)  │
                      └──────────────────────┬───────────────────────┘
                                             ▼
                      ┌──────────────────────────────────────────────┐
                      │  [6] Live WebSocket Canvas + Persistence     │
                      │  SQLite WAL • HTML Export • Retrain Gate     │
                      └──────────────────────────────────────────────┘
```

### 6-Case Cascading Decision Tree (`fusion.py`)

|       Case       | Condition                                              | Decision Logic                                                                                                                                                                                                                                                                                             |
| :--------------: | :----------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Case 1** | Search & ML agree                                      | High-confidence Bayesian joint reinforcement verdict (`REAL` or `FAKE`).                                                                                                                                                                                                                               |
| **Case 2** | Search `STRONG`/`MODERATE` & ML disagrees          | Credible live web evidence overrides static ML (subject to **anti-whitewashing guardrail**: low-credibility/satire domains are downgraded to `WEAK`).                                                                                                                                              |
| **Case 3** | Search `WEAK`/`NONE` & ML confident ($\ge 0.65$) | Calibrated ML ensemble verdict takes precedence (with a **style-shortcut overfitting guardrail**: uncorroborated ML `Fake` predictions firing $\ge 2$ sensationalist style flags are discounted $\times 0.75$ and capped $\le 0.75$, falling through to `UNVERIFIED` when below `0.65`). |
| **Case 4** | Search `WEAK`/`NONE` & ML uncertain ($< 0.65$)   | **4a:** High-confidence Visual Forensics ($\ge 0.65$) overrides; **4b:** Otherwise returns honest `UNVERIFIED`.                                                                                                                                                                            |
| **Case 5** | Search sources conflict (`MIXED`)                    | Returns `MIXED` with nuanced multi-perspective explanation.                                                                                                                                                                                                                                              |
| **Case 6** | ML engine unavailable (graceful degradation)           | Search-only verdict with `0.8×` confidence penalty.                                                                                                                                                                                                                                                     |

---

## 3. V5 Empirical Benchmarks & Model Card

### Active V5 Option A Model Card

| Attribute                             | Specification                                                                                                                                                                                                  |
| :------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Ensemble Architecture**       | Dual-Encoder: `FacebookAI/roberta-large` (**355.36M**) + `FacebookAI/xlm-roberta-large` (**559.89M**)                                                                                          |
| **Total Classifier Parameters** | **915.25 Million** (`24` Transformer layers, `1024` hidden dim, `16` attention heads per encoder)                                                                                                  |
| **Language Routing**            | Dynamic weights (`models/ensemble_config.json`, `v5.1_calibrated_routing`): `75/25` English, `0/100` Hindi / Hinglish / Devanagari / Indic (zero-weight fast-path skips primary RoBERTa on Indic text) |
| **Task & Labels**               | Binary Sequence Classification (`0 = Real`, `1 = Fake`)                                                                                                                                                    |
| **Training Strategy (V5)**      | Length-debiased 50/50 bucket-balanced corpus, PEFT LoRA (`r=32`, `alpha=32`, `max_len=320`, `3` epochs, native `BF16` on Colab Pro NVIDIA L4 22.5 GB) merged into zero-overhead `.safetensors`     |
| **Loss & Calibration**          | Class-Weighted Cross-Entropy + Label Smoothing ($\epsilon = 0.1$) + Post-hoc L-BFGS Temperature Scaling ($T$) + Macro-F1 Threshold Sweep ($\tau^*$)                                                      |
| **Artifact Footprint**          | `1.3 GB` (`roberta_fakenews`) + `2.1 GB` (`xlm_roberta_fakenews`) = `3.4 GB` merged `.safetensors`                                                                                                 |

### V4 vs. V5 Unseen Holdout Benchmark (`eval.py`)

Evaluated on **`1,998` completely unseen holdout samples** (`models/holdout_eval.jsonl` — `999` Real / `999` Fake, `0` failed samples) using Apple Silicon **MPS FP16**:

| Metric                            |    Old V4 (`n = 400`)    | **Active V5.1 Local MPS FP16 (`n = 1,998`)** | V5.0 Local MPS FP16 (`50/50` / `10/90`) | Improvement (V4 → V5.1) |
| :-------------------------------- | :------------------------: | :--------------------------------------------------: | :-----------------------------------------: | :----------------------: |
| **Accuracy**                |         `93.00%`         |                 **`96.75%`**                 |                 `96.55%`                 |     **+3.75%**     |
| **Macro F1**                |         `92.99%`         |                 **`96.75%`**                 |                 `96.55%`                 |     **+3.76%**     |
| **Macro Precision**         |             —             |                 **`96.75%`**                 |                 `96.55%`                 |         Balanced         |
| **Fake Recall**             |         `90.00%`         |         **`96.50%`** (`964 / 999`)         |         `96.00%` (`959 / 999`)         |     **+6.50%**     |
| **Real Recall**             |         `96.00%`         |         **`97.00%`** (`969 / 999`)         |         `97.10%` (`970 / 999`)         |     **+1.00%**     |
| **ROC-AUC**                 |         `0.9883`         |                 **`0.9953`**                 |                 `0.9916`                 |    **+0.0070**    |
| **ECE (Calibration Error)** |         `0.0376`         |      **`0.0087`** *(lower is better)*      |                 `0.0195`                 |   **-77% error**   |
| **Brier Score**             |         `0.0450`         |      **`0.0255`** *(lower is better)*      |                 `0.0279`                 |   **-43% error**   |
| **Inference Latency**       | `38.43 ms` *(256 tok)* |     **`62.83 ms / claim`** *(320 tok)*     |            `85.05 ms / claim`            |   ~16 claims/sec local   |

- **Holdout Confusion Matrix (`n = 1,998`):** True Real (`TN`) = **`969`**, False Fake (`FP`) = **`30`**, False Real (`FN`) = **`35`**, True Fake (`TP`) = **`964`**.

### Individual V5 Model Test Scores (`n = 3,000` each)

| Model Directory                 | Role                 |   Params   |  Accuracy  |  Macro F1  | Fake Recall |  ROC-AUC  |    ECE    | Temp ($T$) | Threshold ($\tau^*$) |
| :------------------------------ | :------------------- | :---------: | :--------: | :--------: | :---------: | :--------: | :--------: | :----------: | :--------------------: |
| `models/roberta_fakenews`     | English Specialist   | `355.36M` | `96.13%` | `96.13%` | `95.80%` | `0.9936` | `0.0082` |  `0.7441`  |        `0.50`        |
| `models/xlm_roberta_fakenews` | Multilingual / Indic | `559.89M` | `96.40%` | `96.40%` | `95.47%` | `0.9954` | `0.0059` |  `0.7404`  |        `0.50`        |

### Known Limitations (Honest Scope)

- **Out-of-Distribution (OOD) Style Shift (`ood_eval.py`):** While in-distribution unseen holdout accuracy is **`96.75%`** (`n = 1,998`), standalone ML accuracy on the 72-claim adversarial OOD / style-perturbation suite (`models/ood_eval_report.json`) is **`61.1%`**, showing sensitivity to sensationalized true headlines and neutral-sounding fabricated claims when web search is absent. At runtime, FNDS mitigates this via live search grounding (`retriever.py`), the `fusion.py` style-shortcut confidence discount guardrail (`style_discounted`), and capping 0-source AI-knowledge fallbacks at `WEAK`.
- **Supported Languages:** Deployed weights are validated for **English** and **Hindi / Hinglish / Indic** scripts; other languages fall back to XLM-RoBERTa zero-shot transfer plus live web grounding.
- **Playwright Chromium Optionality:** Local runs without `playwright install chromium` automatically fall back to `trafilatura` for static HTML extraction; Docker builds bundle Chromium (`--disable-dev-shm-usage`, optional `FNDS_PLAYWRIGHT_NO_SANDBOX=1` for restricted containers).

---

## 4. ML Architecture, Datasets (13 Corpora) & Calibration

### 4.1 Dual-Encoder Inference Flow

```text
                        ┌──────────────────────────────────────────────┐
                        │         Input News Article / Headline        │
                        └──────────────────────┬───────────────────────┘
                                               ▼
                        ┌──────────────────────────────────────────────┐
                        │  Sanitization & Language/Script Detection    │
                        │  (English: 75/25  │  Hindi/Indic: 0/100)     │
                        └─────────────┬──────────────────┬─────────────┘
                                      ▼                  ▼
                 ┌──────────────────────────────┐  ┌──────────────────────────────────┐
                 │  RoBERTa-Large (355.36M)     │  │  XLM-RoBERTa-Large (559.89M)     │
                 │  24 Layers, 1024d, 16 Heads  │  │  24 Layers, 1024d, 16 Heads      │
                 │  Byte-Pair Encoding (EN)     │  │  SentencePiece (100 Languages)   │
                 └──────────────┬───────────────┘  └────────────────┬─────────────────┘
                                ▼                                   ▼
                 ┌──────────────────────────────┐  ┌──────────────────────────────────┐
                 │ Logits z_en / T_en → Softmax │  │ Logits z_xlm / T_xlm → Softmax   │
                 └──────────────┬───────────────┘  └────────────────┬─────────────────┘
                                └────────────────┬──────────────────┘
                                                 ▼
                        ┌──────────────────────────────────────────────┐
                        │    Weighted Ensemble Probability (p_fake)    │
                        │  Threshold Check (p_fake >= tau*) → Verdict  │
                        └──────────────────────────────────────────────┘
```

### 4.2 Dataset Evolution (13 Benchmark Corpora Across Two Generations)

#### Phase 1 — Original Pre-V4 / V2 Baseline (`prepare_dataset.py`, 7 Corpora)

Trained the initial single-encoder `RoBERTa-Large` (355M) across `~311,440` raw articles (`274,135` cleaned & MD5-deduplicated; `80/10/10` stratified split: `219,308` train / `27,413` val / `27,414` test):

| # | Dataset                                   | Raw Articles | Domain                                     |
| :-: | :---------------------------------------- | :----------: | :----------------------------------------- |
| 1 | **FakeHealth**                      |  `2,212`  | Healthcare claims & medical misinformation |
| 2 | **MM-Health**                       |  `34,656`  | Multimodal health news & fact-checks       |
| 3 | **Megafake**                        | `107,132` | General news & satire benchmark            |
| 4 | **FineFake**                        |  `16,909`  | Fine-grained labeled contextual news       |
| 5 | **BharatFakeNewsKosh**              |  `26,232`  | South Asian & Indian regional news         |
| 6 | **IFND (Indian Fake News Dataset)** |  `56,714`  | Indian political & international news      |
| 7 | **MMM-Fact**                        |  `67,786`  | Verified claims with evidence summaries    |

#### Phase 2 — Active V4 / V5 Length-Debiased Pipeline (`prepare_dataset_v4.py`, 6 Multi-Granularity Corpora)

Engineered specifically to eliminate headline length-bias and unlock native Indian multilingual verification for the **915.25M Dual-Encoder Ensemble**:

| # | HuggingFace Dataset ID                        | Domain                          | Granularity & Anti-Bias Handling                                                    |
| :-: | :-------------------------------------------- | :------------------------------ | :---------------------------------------------------------------------------------- |
| 1 | `davanstrien/WELFake`                       | Global English news             | Multi-granularity views: Headlines + 2-sentence Leads + Full Articles               |
| 2 | `GonzaloA/fake_news`                        | English news articles           | Headlines + Full Articles (inverted polarity verified & corrected)                  |
| 3 | `nanyy1025/covid_fake_news`                 | Health / COVID-19 social tweets | Length-bucket balanced social media claims                                          |
| 4 | `chengxuphd/liar2`                          | PolitiFact fact-checks          | Crisp extremes only (`True` vs `Pants-on-Fire`), cleaned of metadata tags       |
| 5 | `maitry30/Multilingual_Fake_News_Detection` | Indian multilingual news        | **Hindi, Gujarati, Telugu, Marathi** — both short 1-sentence & full articles |
| 6 | `Pulk17/Fake-News-Detection-dataset`        | High-volume ISOT English mirror | Headlines + Full Articles (`--include_extra`, polarity-normalized)                |

**Anti-Leakage & Debiasing Guarantees:**

1. **Document-Group MD5 Deduplication (`_make_doc_group` + `StratifiedGroupKFold`):** Guarantees headline, lead, and full-article views of the same story never split across train, val, test, and holdout.
2. **Exact 50/50 Length-Bucket Balancing:** Enforces exact 50% Real / 50% Fake balance inside every `(language_group, length_bucket)` (`short <22w`, `medium 22–64w`, `long 65+w`).
3. **Wire & Boilerplate Scrubbing + Style-Counterfactual Augmentation (`--style_augment`):** Removes `Reuters`, `AP`, `AFP`, `PTI`, `ANI`, `[Video]`, `h/t`, `Via:`, `Getty Images`, and Indic fact-check debunking boilerplate (`BOOM`, `Fact Check`, `Tag Facts`), plus optional train-only style-counterfactual augmentation (sensationalized Real + calm Fake) so classifiers cannot shortcut on clickbait formatting.
4. **OOD & Style-Perturbation Regression Suite (`ood_eval.py`):** Evaluates 72 zero-overlap claims across a 2×2 style-vs-veracity matrix, minimal-pair factual perturbations, and clean Hindi/Hinglish claims to catch stylistic overfitting alongside `eval.py`.

### 4.3 Loss Function & Post-Hoc Calibration

1. **Class-Weighted Cross-Entropy with Label Smoothing ($\epsilon = 0.1$):**
   $$
   w_c = \frac{N}{K \cdot N_c}, \qquad q_i = (1 - \epsilon) y_i + \frac{\epsilon}{K}, \qquad \mathcal{L}_{\text{CE}} = - \sum_{c=1}^{K} w_c \cdot q_c \cdot \log(\hat{p}_c)
   $$
2. **L-BFGS Temperature Scaling:**
   $$
   \hat{p}_i = \frac{e^{z_i / T}}{\sum_{j} e^{z_j / T}}
   $$

   Minimizes validation Negative Log-Likelihood (`models/temperature.json`, `models/xlm_roberta_fakenews/temperature.json`), cutting ECE by **48%** to **`0.0195`**.
3. **Threshold Optimization:** Grid search over $\tau \in [0.10, 0.90]$ (step `0.01`) maximizing validation Macro F1 (`models/optimal_threshold.json`).

---

## 5. Quick Start & Deployment (Local & Docker)

### Prerequisites

- **Python 3.12** (recommended)
- **Hardware:** Apple Silicon (MPS FP16), NVIDIA GPU (CUDA), or CPU (`16 GB` RAM recommended for the full 915M ensemble; set `FNDS_DISABLE_ENSEMBLE=1` to run the primary 355M model only on low-RAM machines)
- **Free-Tier API Keys** (optional but recommended for live AI synthesis & Vision OCR): [Groq Console](https://console.groq.com/keys), [Google AI Studio (Gemini)](https://aistudio.google.com/apikey), [OpenCode Zen](https://opencode.ai/console)

### Option A — One-Click Local Launch

**macOS / Linux:**

```bash
chmod +x run.sh
./run.sh
```

**Windows:**

```cmd
run.bat
```

Both scripts automatically create `venv`, install `requirements.txt`, install Playwright Chromium, and launch FastAPI at `http://127.0.0.1:8000`.

### Option B — Manual Local Setup

```bash
# 1. Create and activate Python 3.12 virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install runtime dependencies (+ requirements-train.txt for local training)
pip install --upgrade pip
pip install -r requirements.txt

# 3. Install headless Chromium for deep JS-rendered URL scraping
playwright install chromium

# 4. Configure environment variables (never commit .env)
cp .env.example .env
# Edit .env with your free-tier Groq / Gemini / OpenCode Zen keys

# 5. Verify cloud LLM provider connectivity
python check_apis.py

# 6. Start the FNDS server
python main.py
```

Open **`http://127.0.0.1:8000`** in your browser.

### Option C — Hardened Docker Deployment

The repository ships a hardened non-root `Dockerfile` (`python:3.12-slim`, CPU PyTorch, Playwright Chromium, read-only app code owned by `root:root`, runtime user `fnds`, `/healthz` healthcheck):

```bash
# Build image
docker build -t fnds:v5 .

# Run container with persistent volumes (set ADMIN_API_KEY since container binds 0.0.0.0)
docker run -d --name fnds \
  -p 8000:8000 \
  --env-file .env \
  -e ADMIN_API_KEY="replace-with-strong-secret" \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/uploads:/app/uploads" \
  -v fnds_data:/app/data \
  fnds:v5
```

---

## 6. Configuration & Environment Variables

All runtime settings are documented in [`.env.example`](.env.example). Leave unused API keys **empty** (never use placeholder strings).

| Category             | Variable                                                       | Default                  | Description                                                                                                                                       |
| :------------------- | :------------------------------------------------------------- | :----------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Cloud LLMs** | `LLM_PRIMARY_PROVIDER`                                       | `groq`                 | Primary provider order: `groq` (`qwen/qwen3.8-27b`), `gemini` (`gemini-3.5-flash-lite`), `zen` (`muse-ember-1.1-free`), or `ollama` |
| **Cloud LLMs** | `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENCODE_ZEN_API_KEY` | *(empty)*              | Free-tier API credentials; system automatically fails over with per-provider circuit breakers                                                     |
| **Cloud LLMs** | `LLM_TIMEOUT_SECONDS`                                        | `25`                   | Hard async wall-clock timeout per LLM call (`max_retries=0` for instant cancellation)                                                           |
| **Local ML**   | `FNDS_DEVICE`                                                | *(auto)*               | Override compute device: `mps`, `cuda`, or `cpu`                                                                                            |
| **Local ML**   | `FNDS_FP32`                                                  | `0`                    | Set `1` to force FP32 instead of FP16 on MPS/CUDA                                                                                               |
| **Local ML**   | `FNDS_DISABLE_ENSEMBLE`                                      | `0`                    | Set `1` to load only primary `roberta-large` (355M) on low-RAM hosts                                                                          |
| **Runtime**    | `MAX_REQUESTS_PER_MINUTE`                                    | `10`                   | Sliding-window rate limit per session/IP                                                                                                          |
| **Runtime**    | `CACHE_TTL_HOURS`                                            | `24`                   | SHA-256 claim cache TTL (auto-invalidates when LLM model changes)                                                                                 |
| **Security**   | `HOST` / `PORT`                                            | `127.0.0.1` / `8000` | Localhost-only by default; non-loopback binds require `ADMIN_API_KEY`                                                                           |
| **Security**   | `FNDS_API_KEY`                                               | *(empty)*              | Optional bearer / `X-API-Key` protecting `/api/*`, `/uploads/*`, and `/ws/*`                                                              |
| **Security**   | `ADMIN_API_KEY`                                              | *(empty)*              | Bearer / `X-Admin-Key` protecting `POST /api/retrain`                                                                                         |
| **Security**   | `AUTO_RETRAIN_ENABLED`                                       | `false`                | Disabled by default to prevent unsupervised feedback poisoning                                                                                    |
| **Security**   | `ENABLE_API_DOCS`                                            | `false`                | Keeps `/docs`, `/redoc`, and `/openapi.json` disabled in production                                                                         |
| **Security**   | `TRUSTED_PROXY_IPS`                                          | *(empty)*              | Comma-separated reverse-proxy IPs allowed to supply `X-Forwarded-For`                                                                           |

---

## 7. API & WebSocket Reference

| Method & Path                               | Purpose                                                                       | Auth / Guard                                |
| :------------------------------------------ | :---------------------------------------------------------------------------- | :------------------------------------------ |
| `GET /healthz`                            | Lightweight liveness probe (used by Docker `HEALTHCHECK`)                   | Public                                      |
| `GET /`                                   | Serves the Neo-Glass Intelligence Canvas SPA (`frontend/index.html`)        | Public                                      |
| `GET /api/sessions`                       | Lists all investigation sessions ordered by recent activity                   | Optional `FNDS_API_KEY`                   |
| `GET /api/sessions/search?q=...`          | Full-text search across session titles and messages                           | Optional `FNDS_API_KEY`                   |
| `POST /api/sessions`                      | Creates a new investigation session (`201 Created`)                         | Optional `FNDS_API_KEY`                   |
| `DELETE /api/sessions/{session_id}`       | Cascade-deletes session, messages, and unreferenced uploaded images           | Optional `FNDS_API_KEY`                   |
| `GET /api/sessions/{session_id}/messages` | Fetches full message & verdict history for a session                          | Optional `FNDS_API_KEY`                   |
| `POST /api/upload-image`                  | Validates magic bytes, strips EXIF, and saves image for Vision OCR            | Optional `FNDS_API_KEY`                   |
| `POST /api/feedback`                      | Submits Agree/Disagree feedback with 5-criteria genuineness scoring           | Optional `FNDS_API_KEY`                   |
| `POST /api/export/{message_id}`           | Generates a self-contained downloadable HTML fact-check report                | Optional `FNDS_API_KEY`                   |
| `GET /api/model-status`                   | Returns ensemble load state, active parameters, device, and feedback quota    | Optional `FNDS_API_KEY`                   |
| `POST /api/retrain`                       | Triggers holdout-gated anti-poisoning model retraining                        | `ADMIN_API_KEY` (mandatory off-localhost) |
| `WS /ws/{session_id}`                     | Real-time verification stream with step progress, 10s heartbeat & live cancel | Optional `FNDS_API_KEY` + 64 KB frame cap |

---

## 8. Training & Evaluation Kit (Google Colab L4 & Local CLI)

All training assets live in [`training_scripts_backup/`](training_scripts_backup/):

- **`FNDS_OptionA_Colab_Training.ipynb`** — End-to-end Google Colab Pro notebook (auto-tunes hyperparameters for `T4` / `L4` / `G4` / `A100`, writes checkpoints to fast local NVMe `/content/fnds_ckpts`, persists models to Drive, runs holdout evaluation, and packages `fnds_option_a_v5_models.zip`).
- **`prepare_dataset_v4.py`** — Length-debiased, group-deduplicated 6-source dataset & golden holdout builder.
- **`train_classifier_v3.py`** — Universal LoRA / Full-FT trainer with dynamic padding, native BF16/FP16 detection, L-BFGS temperature calibration, and threshold sweep.

### Reproducing V5 Training on Google Colab Pro (Recommended — NVIDIA L4 22.5 GB)

1. Upload `training_scripts_backup/FNDS_OptionA_Colab_Training.ipynb` to Google Colab.
2. Select **Runtime → Change runtime type → GPU (`L4`, `A100`, `G4`, or `T4`)**.
3. Run cells top-to-bottom (`Runtime → Run all`); upload `prepare_dataset_v4.py` and `train_classifier_v3.py` when Cell 3 prompts.
4. On L4 (`22.5 GB VRAM`), the notebook auto-selects **LoRA `r=32` (`alpha=32`, `dropout=0.05`)**, native **`BF16`**, `max_len=320`, `3` epochs, effective batch size `32`, `lr=1.5e-4`, and merges adapters into clean `.safetensors`.
5. Download `fnds_option_a_v5_models.zip` into `FNDS/`, extract (`unzip -o fnds_option_a_v5_models.zip`), and benchmark locally:
   ```bash
   python eval.py --data models/holdout_eval.jsonl --max_samples 0 --out models/eval_report.json
   ```

### Local CLI Training

```bash
# 1. Build length-debiased V5 dataset & frozen golden holdout
python training_scripts_backup/prepare_dataset_v4.py --include_extra

# 2. Train & calibrate XLM-RoBERTa-Large (559.89M)
python training_scripts_backup/train_classifier_v3.py \
    --model_name FacebookAI/xlm-roberta-large \
    --output_dir models/xlm_roberta_fakenews \
    --use_lora --lora_r 32 --epochs 3 --max_len 320

# 3. Train & calibrate RoBERTa-Large (355.36M)
python training_scripts_backup/train_classifier_v3.py \
    --model_name FacebookAI/roberta-large \
    --output_dir models/roberta_fakenews \
    --temp_path models/temperature.json \
    --thresh_path models/optimal_threshold.json \
    --lang_filter en --use_lora --lora_r 32 --epochs 3 --max_len 320
```

---

## 9. Frontend Architecture (Neo-Glass Intelligence Canvas)

The SPA ([`frontend/index.html`](frontend/index.html), [`frontend/style.css`](frontend/style.css), [`frontend/script.js`](frontend/script.js)) uses zero heavy frameworks and strictly enforces Content Security Policy (zero inline `onclick` handlers, SRI hashes on external icon CSS):

- **Design System:** Obsidian Dark Glass (`#08090d`, `backdrop-filter: blur(16px)`) and Frosted Light Slate (`#f8fafc`), persisted via `localStorage`.
- **Verdict Semantics:** `REAL` (Emerald `#10b981`), `FAKE` (Crimson `#f43f5e`), `MIXED` (Amber `#f59e0b`), `UNVERIFIED` (Cool Slate `#64748b`).
- **Workbench Features:**
  - Collapsible sidebar with instant session search, pinned investigations, delete confirmation, and live **Engine Telemetry Dock** (`GET /api/model-status`).
  - **Concurrent Multi-Conversation Execution:** Start a verification in one thread and immediately switch to or open another chat without freezing or dropping WebSocket streams.
  - **Adaptive AI Verification Synthesis:** Displays natural, context-aware explanations alongside SVG confidence rings, per-claim stance tables, sensationalist phrase highlights, clickable credible source badges, and Visual Forensics cards.
  - Drag-and-drop image upload, live progress stepper with instant **Stop** button, Agree/Disagree feedback modal, and one-click HTML report export.

---

## 10. Security Hardening & Anti-Poisoning Retraining

FNDS is engineered with defense-in-depth verified by dedicated security regression tests (`tests/test_security.py`):

- **SSRF Defense (`sanitizer.py` & `retriever.py`):** Blocks loopback, RFC-1918 private, link-local, metadata (`169.254.169.254`, `metadata.google.internal`), decimal/hex/octal IP bypasses, embedded credentials, non-HTTP schemes (`file://`, `gopher://`, `javascript:`), HTTPS→HTTP downgrade redirects, binary content types, and fail-closed DNS resolution. Playwright intercepts and blocks private-IP routes and heavy media requests.
- **LLM Prompt-Injection & Secret Redaction:** Wraps all untrusted scraped web/OCR text inside nonce-tagged XML boundaries with closing-tag neutralization, caps extracted claims/entities, hashes cached API client keys, and redacts bearer tokens / keys from all logs.
- **Upload & HTTP Hardening:** Strict magic-byte verification (rejects corrupt/spoofed files), automatic JPEG EXIF metadata stripping, cross-session shared-image delete protection, strict CSP & security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`), CSRF origin verification on mutating requests, and WebSocket payload caps (`64 KB`).
- **Safe Model Loading & Anti-Poisoning (`ml_engine.py`, `retrain.py`):** Enforces `.safetensors` (blocks unsafe pickle deserialization), hides host OS paths from API payloads, scores user feedback across 5 genuineness criteria with per-session batch caps, and gates retraining behind the frozen `1,998`-sample golden holdout accuracy check with atomic backup/swap.
- **Git Privacy Hygiene:** `.gitignore`, `.dockerignore`, and an automated `.git/hooks/pre-commit` hook prevent accidental commits of `.env`, `fnds.db`, raw model weights, or API keys.

---

## 11. Automated Testing & CI/CD

Run the full automated verification suite (**434 passing tests across 12 suites**, plus 2 optional Playwright browser E2E smoke tests):

```bash
./venv/bin/pytest -q
```

| Test Module                         | Coverage Area                                                                                                        |
| :---------------------------------- | :------------------------------------------------------------------------------------------------------------------- |
| `tests/test_ml_engine.py`         | Dual-encoder loading, temperature scaling, language weighting, clickbait/style heuristics, graceful degradation      |
| `tests/test_fusion.py`            | All 6 Cascading Decision Tree cases, Bayesian reinforcement, visual override, anti-whitewashing & NaN safety         |
| `tests/test_retriever.py`         | Live search grounding, Trafilatura/Playwright scraping, credibility scoring, AI factual knowledge fallback           |
| `tests/test_extractor.py`         | Multi-claim parsing, Vision OCR, JSON repair, provider circuit breakers, 8 adaptive synthesis tone profiles          |
| `tests/test_retrain.py`           | 5-criteria anti-poisoning feedback filter, holdout validation gate, atomic backup/swap                               |
| `tests/test_main.py`              | All REST & WebSocket endpoints, rate limiting, MIME validation, live cancel flow, HTML report export                 |
| `tests/test_database.py`          | SQLite WAL concurrency, session/message/feedback CRUD, cascade cleanup with path-traversal guard                     |
| `tests/test_cache.py`             | SHA-256 cache keying, TTL expiration, model-version cache invalidation                                               |
| `tests/test_sanitizer.py`         | Input sanitization, XSS/SQLi neutralization, public URL allowlisting                                                 |
| `tests/test_security.py`          | SSRF bypass matrix, prompt-injection nonce wrapping, secret redaction, CSP/SRI, auth/CSRF, host permissions          |
| `tests/test_audit_regressions.py` | End-to-end audit regressions: fusion guardrails, Jaccard dedup, feedback conflict checks, CSP, WS/IP caps, UI markup |
| `tests/test_frontend_e2e.py`      | Playwright browser UI smoke tests: dark-mode no-FOUC, progress bar geometry, modal focus trap, mobile drawer         |

**GitHub Actions CI (`.github/workflows/ci.yml`):** Automatically runs on every push/PR to `main`/`master` with Python `3.12`, CPU PyTorch, full `py_compile` syntax validation across all 14 Python modules, and `pytest -q` offline (zero API keys required).

---

## 12. Project Directory Structure

```text
FNDS/
├── main.py                           # FastAPI app, REST endpoints, WebSocket pipeline & security middleware
├── ml_engine.py                      # 915.25M Dual-Encoder RoBERTa + XLM-RoBERTa engine & calibration
├── extractor.py                      # Multi-claim parsing, Vision OCR forensics & 8-tone adaptive AI synthesis
├── retriever.py                      # Live web search grounding, deep scraping & AI knowledge fallback
├── credibility.py                    # 3-tier news domain credibility engine
├── fusion.py                         # 6-case Cascading Bayesian Decision Tree & anti-whitewashing guard
├── retrain.py                        # Holdout-gated anti-poisoning background retraining engine
├── database.py                       # SQLite WAL persistence layer (sessions, messages, feedback)
├── cache.py                          # SHA-256 claim cache with 24h TTL
├── sanitizer.py                      # SSRF, XSS, SQLi, MIME & prompt-injection defense utilities
├── eval.py                           # Reproducible local holdout benchmark CLI
├── check_apis.py                     # Cloud LLM provider connectivity & health diagnostic CLI
├── frontend/                         # Neo-Glass Intelligence Canvas SPA (index.html, theme-init.js, script.js, style.css)
├── models/                           # Active V5 Option A Ensemble (gitignored binaries)
│   ├── roberta_fakenews/             # V5 RoBERTa-Large (355.36M, safetensors)
│   ├── xlm_roberta_fakenews/         # V5 XLM-RoBERTa-Large (559.89M, safetensors)
│   ├── ensemble_config.json          # Language-aware weighting (75/25 EN, 0/100 Indic)
│   ├── temperature.json              # Primary L-BFGS temperature scaling (T = 0.7441)
│   ├── optimal_threshold.json        # Primary F1-tuned decision threshold (tau = 0.50)
│   ├── eval_report.json              # Local MPS FP16 benchmark report (n = 1,998)
│   └── holdout_eval.jsonl            # Frozen 1,998-sample unseen holdout & retrain anchor
├── training_scripts_backup/          # V5 Colab L4 notebook, dataset builder & universal LoRA trainer
├── tests/                            # 12 automated pytest suites (434 passing tests + 2 Playwright E2E)
├── .github/workflows/ci.yml          # GitHub Actions CI pipeline
├── Dockerfile                        # Hardened non-root production container
├── .env.example                      # Safe configuration template
├── run.sh / run.bat                  # 1-Click local launchers (macOS/Linux & Windows)
├── requirements.txt                  # Runtime dependencies
├── requirements-train.txt            # Fine-tuning & calibration dependencies
├── requirements-dev.txt              # Pytest & development dependencies
└── uploads/                          # Runtime uploaded media (gitignored)
```

---

## 13. Troubleshooting

| Issue                                                                     | Solution                                                                                                                                              |
| :------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------- |
| **LLM synthesis falls back or returns slow responses**              | Run `python check_apis.py` to inspect Groq, Gemini, and OpenCode Zen status. Ensure unused keys in `.env` are left blank (no placeholder values). |
| **Playwright URL scraping logs "Executable doesn't exist"**         | Run `playwright install chromium` inside your activated `venv`. Trafilatura continues working as a lightweight fallback automatically.            |
| **Out-of-memory on 8 GB RAM machines**                              | Set `FNDS_DISABLE_ENSEMBLE=1` in `.env` to serve only the primary `355.36M` RoBERTa-Large model (~1.4 GB RAM instead of ~3.5 GB).               |
| **`POST /api/retrain` returns `403` when bound to `0.0.0.0`** | Set a strong `ADMIN_API_KEY` in `.env` and pass it via `Authorization: Bearer <key>` or `X-Admin-Key`.                                        |
| **Port `8000` already in use**                                    | Set `PORT=8001` in `.env` or stop the existing process before running `python main.py`.                                                         |

---

## 14. Development Milestones & License

- **Phases 1–3 (Core Platform & UI):** SQLite WAL schema, FastAPI + WebSocket real-time streaming with heartbeat/cancel, sliding-window rate limiter, 5-criteria feedback genuineness scoring, and Neo-Glass SPA.
- **Phases 4–7 (Hybrid Intelligence):** Multimodal claim/image extraction, SHA-256 caching, live search grounding + deep scraping + AI knowledge fallback, dual-encoder ML inference, 6-case Bayesian fusion, and anti-poisoning retraining.
- **Phases 8–11 (V5 Option A Upgrade, Security & Natural Synthesis):**
  - Evolved from single V2 `RoBERTa-Large` (355M, 7 original corpora) → V4 → **V5 Option A `915.25M` Dual-Encoder Ensemble** trained on Google Colab Pro L4 GPU (`96.55%` holdout accuracy, `0.0195` ECE, 13 datasets total across V2–V5).
  - Migrated to 100% free-tier cloud LLM/Vision stack (`Groq` + `Gemini` + `OpenCode Zen`), added **8 adaptive natural-tone synthesis profiles**, multi-conversation concurrency, full OWASP/SSRF/CSP security hardening, Docker + GitHub CI, and **434 passing automated tests** (+ 2 optional Playwright UI smoke tests).

---

*Original project assets preserved. All rights reserved.*
