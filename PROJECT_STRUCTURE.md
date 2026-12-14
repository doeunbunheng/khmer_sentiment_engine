# Khmer Sentiment Engine — Project Structure & What Was Completed

A machine-learning system that reads Khmer, English, and mixed (code-switched)
customer comments and tells a business: sentiment (positive / negative /
neutral), what it is about (5 business aspects + 8 emotions), an honest
"not sure" flag when confidence is low, and an AI chat assistant that explains
the results in plain language.

---

## 1. Project structure

```
D:\Update_Project_Internship
├── README.md                  # full documentation (executive summary + supervisor reference)
├── PROJECT_STRUCTURE.md       # this file
├── AGENTS.md                  # dev notes (Windows/Khmer UTF-8 quirks)
├── config.yaml                # data / model / aspect / db / thresholds config
├── requirements.txt           # pinned Python dependencies
├── pytest.ini                 # test config
├── .env                       # secrets (gitignored): DB, API_SECRET, YOUTUBE_API_KEY, ...
├── .env.example               # documented template of all env keys
├── api/Dockerfile             # FastAPI, authentication and database access
├── model/Dockerfile           # internal sentiment and aspect inference
├── app/Dockerfile             # Streamlit dashboard
├── .dockerignore              # shared build context exclusions
├── docker-compose.yml         # web, API, model and PostgreSQL
│
├── src/                       # core engine (importable package)
│   ├── api.py                 # FastAPI server: /auth, /predict, /predict/correct, /corrections, /feedback
│   ├── predict.py             # main predict_sentiment() pipeline + predict_and_save()
│   ├── common/
│   │   ├── config.py          # config.yaml loader
│   │   ├── security.py        # HMAC tokens, login lockout, hashing
│   │   ├── db.py              # PostgreSQL access (users, feedback, corrections)
│   │   └── collect.py         # shared CSV writer + row parsers for collectors
│   ├── collectors/            # data collection
│   │   └── youtube.py         # YouTube Data API: link→ID, video info, comments, quota budget
│   ├── models/
│   │   ├── local_model.py     # xlm-roberta 3-class v2 (production)
│   │   ├── aspects.py         # aspect + emotion multi-label model
│   │   ├── hf_api.py          # cloud fallback (Hugging Face)
│   │   └── translate_baseline.py  # old translate+classify baseline (kept for comparison)
│   ├── preprocessing/
│   │   ├── clean.py           # Khmer text cleaning
│   │   ├── segment.py         # Khmer word segmentation
│   │   ├── language_detect.py # khmer / english / mixed detection
│   │   └── anonymize.py       # PII removal for feedback storage
│   └── db/
│       └── schema.sql         # users, feedback, corrections tables + demo admin seed
│
├── app/                       # Streamlit dashboard (user-facing)
│   ├── dashboard.py           # entry point: login + navigation + CSS
│   ├── api_client.py          # HTTP client for the FastAPI server
│   ├── ai_agent.py            # AI chat explainer logic (offline / local / Gemini / GPT)
│   ├── unseen_eval.py         # dataset eval logic (pure, unit-tested)
│   ├── dashboard_utils.py     # session helpers
│   └── app_pages/
│       ├── predict.py             # "Analyze a comment" (with correction buttons)
│       ├── unseen_test.py         # "Test data" (upload / paste / built-in datasets)
│       ├── youtube_analyzer.py    # "Analyze YouTube comments"
│       ├── chat_agent.py          # "Ask the AI agent" (discusses last result)
│       ├── corrections.py         # "Corrections Dashboard" (admin only)
│       └── feedback.py            # "Feedback" (admin only)
│
├── scripts/                   # one-off / CLI tools
│   ├── prepare_splits.py          # labeled CSV → train/val/test (80/10/10 stratified)
│   ├── train_3class.py            # fine-tune xlm-roberta 3-class
│   ├── evaluate_final.py          # final model metrics on splits
│   ├── evaluate_external.py       # kh-polarity benchmark eval
│   ├── evaluate_baseline.py       # old baseline comparison
│   ├── stack_phase3.py            # stacking ensemble experiment (no gain, documented)
│   ├── check_calibration.py       # confidence calibration check
│   ├── api_test_unseen.py         # send rows through live API
│   ├── compare_en_direct_vs_translate.py
│   ├── predict_demo.py            # predict from file / stdin (safe Khmer input)
│   ├── preflight_check.py         # environment pre-flight gate
│   ├── collect_youtube_comments.py    # CLI: search topics → comments → CSV
│   ├── collect_maps_reviews.py        # CLI: places → reviews → CSV
│   ├── download_khmer_datasets.py     # Download datasets from HuggingFace
│   ├── balance_dataset.py             # Balance dataset for training
│   └── retrain_balanced.py            # Retrain model with balanced data
│
├── data/
│   ├── labeled/
│   │   └── external_processed.csv   # 18,771 labeled Khmer comments
│   ├── splits/                      # train.csv 15,016 · val.csv 1,877 · test.csv 1,878
│   ├── external_kh_polarity.csv     # 9,882 news/politics benchmark
│   ├── external_splits/             # train_mix / val_mix / test_ext (989 held-out)
│   ├── external/                    # v3 training data
│   │   ├── food.csv                 # 25,668 food reviews (Khmer-Profanity)
│   │   ├── news_reasoning.csv       # 10,004 news comments (khmerpolarity_reasoning)
│   │   ├── service.csv              # 4,111 transport reviews (bookmebus-reviews)
│   │   ├── combined_khmer.csv       # 39,783 merged
│   │   └── balanced_khmer.csv       # 30,000 balanced (10K per class)
│   └── raw/                         # collected data (gitignored)
│       ├── youtube_comments.csv     # collected comments
│       └── youtube_<video_id>.csv   # per-video collections from the dashboard
│
├── models/                    # trained models (gitignored)
│   ├── khmer-sentiment-3class/      # v1 (for comparison)
│   ├── khmer-sentiment-3class-v2/   # v2 — PRODUCTION (0.8333 in-domain)
│   ├── khmer-sentiment-3class-v3/   # v3 — balanced retrain (0.8662 accuracy)
│   └── khmer-aspects-multilabel/    # aspects + emotions
│
├── tests/                     # 233+ tests, all passing
│   ├── test_collectors.py     # collectors: CSV schema, UTF-8, dedupe, URL parsing
│   └── test_*.py              # api, auth, predict, aspects, clean, segment, splits,
│                              # dashboard, ai_agent, db, language, anonymize, hf_api, scripts
│
├── reports/                   # JSON evaluation results per experiment
├── docs/                      # week logs + consent policy
├── logs/                      # api / streamlit runtime logs
└── .streamlit/                # dashboard theme
```

---

## 2. What was completed — step by step

### Weeks 1–6 (before this week)
| Week | Completed |
|---|---|
| 1 | Collected & cleaned **18,771 labeled Khmer comments**; stratified train/val/test splits |
| 2 | Sentiment detection (Khmer/English/mixed) with automatic cloud fallback — 35/35 tests |
| 3 | PostgreSQL + secure login/register + anonymized feedback with consent — 52/52 tests |
| 4 | Fine-tuned own 3-class model (`xlm-roberta-base`, on this PC's GPU): 0.6821 → **0.8211**; honestly documented that a stacking ensemble gave no gain — 53/53 tests |
| 5 | Aspect analysis (5 aspects + 8 emotions); tested on truly unseen news/politics data → found real weakness (0.4165) → retrained mixed-domain **v2 model (0.8241 on unseen)**; FastAPI server + security + Docker — 144/144 tests |
| 6 | Complete Streamlit dashboard: login, live analysis, test your own data, **AI chat agent** (offline / local PC AI / one-click Gemini-GPT), admin feedback — 178/178 tests |
| 6b | AI agent upgraded to work on **any dataset** (discovers topics itself, provider switching) — **233/233 tests** |

### Week 7 — this session (all verified working)
| # | Completed | Files | Verified |
|---|---|---|---|
| 1 | **YouTube comment collector** — free official YouTube Data API v3, quota budget guard, dedupe, UTF-8 CSV | `src/collectors/youtube.py`, `scripts/collect_youtube_comments.py`, `src/common/collect.py` | Live: 537 comments (323 Khmer), 418 units used |
| 2 | **Google Maps reviews collector** (Places API) — ready, needs billing enabled to run | `scripts/collect_maps_reviews.py` | Ready (skipped — free-only decision) |
| 3 | **Dashboard page "Analyze YouTube comments"** — paste link → collect comments → run engine → charts, per-comment table, downloads | `app/app_pages/youtube_analyzer.py` | Live: 100 comments → 35/31/34 distribution, 0 errors |
| 4 | **Linked to the AI agent** — YouTube result auto-loads as the dataset the agent discusses, with an auto-typed first question | `youtube_analyzer.py` + existing `chat_agent.py` (fixed `type: "dataset"` context) | Live: agent answered correctly |
| 5 | **Env keys** — `YOUTUBE_API_KEY` + `GOOGLE_PLACES_API_KEY` slots | `.env`, `.env.example` | Key activated (2 APIs restricted) |
| 6 | **Tests** — 10 new tests (CSV schema, UTF-8 Khmer, dedupe, URL parsing, quota budget) | `tests/test_collectors.py` | |

### Week 8 — this session (all verified working)
| # | Completed | Files | Verified |
|---|---|---|---|
| 1 | **Correction feature** — users can correct model predictions via 👍👎😐 buttons | `src/api.py`, `src/common/db.py`, `app/api_client.py`, `app/app_pages/predict.py` | API + UI tested |
| 2 | **Corrections Dashboard** — admin view of correction stats, per-class breakdown, filterable history | `app/app_pages/corrections.py`, `app/dashboard.py` | Working |
| 3 | **Database schema update** — `feedback_corrections` table, `v_correction_stats` view, indexes, grants | `src/db/schema.sql` | Migrated |
| 4 | **Model warm-up** — pre-load model on API startup for faster first prediction | `src/api.py` | Working |
| 5 | **Unseen test page fix** — Run button UX, auto-truncation for long text (>2000 chars) | `app/app_pages/unseen_test.py`, `app/unseen_eval.py` | Working |
| 6 | **Dataset download script** — download public Khmer datasets from HuggingFace | `scripts/download_khmer_datasets.py` | 39,783 rows downloaded |
| 7 | **Dataset balance script** — balance dataset for fair training | `scripts/balance_dataset.py` | 30,000 balanced rows |
| 8 | **Model retrain** — v3 retrained with balanced data | `scripts/retrain_balanced.py`, `models/khmer-sentiment-3class-v3/` | 86.6% accuracy |

---

## 3. Key numbers

| Metric | v2 (Production) | v3 (New) |
|---|---|---|
| Model | xlm-roberta-base 3-class v2 | xlm-roberta-base 3-class v3 |
| In-domain accuracy (1,878 rows) | **0.8333** | **0.8662** |
| Unseen data accuracy (989 rows) | **0.8241** | TBD (needs testing) |
| Training data | 22,921 rows (food + news) | 25,500 rows (food + news + service, balanced) |
| Live API vs offline parity | 989/989 rows identical | TBD |
| Tests | 233/233 passing | 233/233 passing |

---

## 4. Training datasets

| # | Dataset | Rows | Domain | Source |
|---|---------|------|--------|--------|
| 1 | [5oni7a/Khmer-Profanity](https://huggingface.co/datasets/5oni7a/Khmer-Profanity) | 25,668 | Food reviews | HuggingFace |
| 2 | [rinabuoy/khmerpolarity_reasoning](https://huggingface.co/datasets/rinabuoy/khmerpolarity_reasoning) | 10,004 | News/politics | HuggingFace |
| 3 | [kornwtp/bookmebus-reviews-khm-classification](https://huggingface.co/datasets/kornwtp/bookmebus-reviews-khm-classification) | 4,111 | Transport/service | HuggingFace |

**Total: 39,783 rows → Balanced to 30,000 rows (10K per class)**

---

## 5. How to run

```bash
# 1. API server
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# 2. Dashboard
python -m streamlit run app/dashboard.py

# 3. Log in: demo_admin / password

# 4. Download datasets
python scripts/download_khmer_datasets.py --all

# 5. Balance dataset
python scripts/balance_dataset.py --method combined --target 10000

# 6. Retrain model
python scripts/retrain_balanced.py

# 7. Collect YouTube comments
python scripts/collect_youtube_comments.py --query "khmer news" --max-videos 5
```

---

## 6. Free-only data plan (no billing, no credit card)

| Source | Free | Card | Status |
|---|---|---|---|
| YouTube comments (Data API) | Yes, forever | No | ✅ Working |
| HuggingFace datasets | Yes, forever | No | ✅ Working (39,783 rows) |
| Telegram channels (telethon) | Yes | No | Not built yet (optional) |
| Facebook comments | Trial | No | Just test for some extension |
| Google Maps reviews | $200/month free credit | Yes (for billing) | Ready but not activated |

---

## 7. Next steps (planned)

| Priority | Task | Status |
|---|---|---|
| High | Test v3 model on unseen data | Pending |
| High | Deploy v3 to production | Pending |
| Medium | Collect e-commerce dataset (Facebook/TikTok shop reviews) | Pending |
| Medium | Collect education dataset (school/university reviews) | Pending |
| Low | Scrape Google Maps reviews from Cambodian businesses | Pending |
| Low | Add more service domain data | Pending |
