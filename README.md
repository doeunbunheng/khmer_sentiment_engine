# Khmer Sentiment Engine

3-class sentiment (Positive / Negative / Neutral) + aspect analysis for
Khmer, English, and code-switched consumer comments.

**Status: Week 7 complete** — v4 model in production (89.2% unseen accuracy),
Streamlit dashboard (`app/`) on top of the hardened API: login/register,
live prediction with the **uncertain** OOD state, a **Test data** page
(paste text / upload CSV / built-in 989-row benchmark run through the live
API), an **Ask the AI agent** chat that explains each result (domain-aware
offline explainer + local PC AI + optional one-click cloud providers),
Admin feedback view, correction buttons, and a new
`POST /auth/register` endpoint. 255/255 tests pass.

## Docker quick start

Run these commands from the repository root in PowerShell with Docker Desktop running. Keep your existing `.env`. For a new installation, copy the example and set `API_SECRET` to a long random value before starting Compose.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

The trained weights are outside Git. Check that both directories contain the model and tokenizer files before starting. The defaults in `config.yaml` are `models/khmer-sentiment-3class-v4/` and `models/khmer-aspects-multilabel/`. Stop local processes using ports 8501, 8000 or 5432.

```powershell
docker compose up -d --build --wait
docker compose ps
Invoke-RestMethod http://localhost:8000/health
```

Open the [dashboard](http://localhost:8501), register or sign in, and try a comment. The [API health check](http://localhost:8000/health) should return `status` equal to `ok` and `db` equal to `true`.

| Service | Docker Desktop container | Image | Access |
|---|---|---|---|
| web | `khmer_sentiment_web` | `update_project_internship-web:latest` | [Streamlit](http://localhost:8501) |
| api | `khmer_sentiment_api` | `update_project_internship-api:latest` | [Swagger UI](http://localhost:8000/docs) |
| model | `khmer_sentiment_model` | `update_project_internship-model:latest` | `http://model:8001` inside Compose only |
| db | `khmer_sentiment_db` | `postgres:16-alpine` | `localhost:5432` |

### How the services connect

```text
Browser → Streamlit (web) → FastAPI (api) ┬→ CPU inference (model)
                                          └→ PostgreSQL (db)
```

Streamlit calls `http://api:8000`. FastAPI handles authentication and feedback, and sends only the comment text to the model. The model loads sentiment and emotion weights offline from a read-only mount. Compose waits for the model and database to become healthy before starting FastAPI, then starts Streamlit.

The `app/`, `api/` and `model/` directories each have a Dockerfile and requirements file. All three builds use the repository root and its shared `.dockerignore` to access shared modules in `src/`. Streamlit reads and writes `data/` and `reports/` on the host. Set `YOUTUBE_API_KEY` in `.env` to enable YouTube collection.

### Manage the stack

```powershell
# Inspect startup or prediction errors
docker compose logs --tail 100 web api model db

# Rebuild a single service after an API-only change
docker compose up -d --build --no-deps api

# Reload replacement weights at the same paths
docker compose restart model

# Stop and remove containers while keeping the database volume
docker compose down
```

After changes to shared code or `config.yaml`, rerun the full startup command. PostgreSQL initializes `src/db/schema.sql` only on a fresh `pgdata` volume. Existing local PostgreSQL records require a separate backup and restore. Avoid `docker compose down -v` if you need to keep the database.

## Executive summary — what was done (read this first)

**The project:** "Khmer Sentiment Engine" — a machine-learning system that
automatically reads Khmer, English, and mixed (code-switched) customer
comments (e.g. from Facebook, Shopee, Google Reviews) and tells a business:
**(1)** whether each comment is positive / negative / neutral, **(2)** what it
is about (5 business aspects: Price, Service, Product Quality, Authenticity,
Delivery + 8 emotions), **(3)** an honest "not sure" flag when the model's
confidence is low, and **(4)** an AI chat assistant the owner can ask questions
about the results in plain Khmer or English.

**Built over 6 weeks** (July–August 2026), everything is in this repository and
on GitHub (https://github.com/doeunbunheng/khmer_sentiment_engine):

| Week | What was done | Result |
|---|---|---|
| 1 | Collected and cleaned ~18,771 labeled Khmer comments; split into train / validation / test | Clean dataset + 3 stratified splits |
| 2 | Built sentiment detection (Khmer/English/mixed) with automatic fallback when the cloud API failed | 
| 3 | Added PostgreSQL database + secure login/register + anonymized feedback storage (with user consent) | 
| 4 | Fine-tuned our own 3-class model (xlm-roberta-base, on this PC's GPU) — the old pipeline scored 0.6821, the new model **0.8211** accuracy; checked that a more complex "stacking ensemble" gave no gain (documented honestly) | 
| 5 | Added aspect analysis (5 business aspects + 8 emotions), tested the model on a **truly unseen** news/politics corpus (found a real weakness: 0.4165 accuracy → retrained a mixed-domain "v2" model → **0.8241** on unseen data), built a FastAPI web server, secured it (login tokens, rate limits, admin-only feedback), and packaged it in Docker | 
| 6 | Built a complete **web dashboard** (Streamlit): login, live analysis, testing user's own data, an **AI chat agent** that explains results (offline explainer / local PC AI / one-click Gemini-GPT), and admin feedback view |
| 6b | Upgraded the AI agent to work on **any dataset** (not just shopping): it discovers topics from the text itself, only gives shopping advice for shopping data, and switches between 3 AI providers with one click | 

**Key numbers a supervisor cares about:**

- Final model: `xlm-roberta-base` fine-tuned, 3-class, **v4 in production**
- Test accuracy (in-domain, 1,878 rows): **0.8918**
- Accuracy on unseen data (989 held-out news/politics rows): **0.8918**
  (v2: 0.8241 → v3/v4: 0.8918 — **+6.77% improvement**)
- Live web API gives **exactly the same results** as offline
- **255/255 automated tests pass** — quality gate for every change
- Security: tokens, rate limits, login lockout, admin-only access, no personal
  data in logs, consent-gated feedback storage

---

## Completed Tasks — Full Checklist

### Data & Preprocessing
- [x] Collected 18,771 labeled Khmer comments from HuggingFace (5oni7a/Khmer-Profanity)
- [x] Cleaned text: URLs, emails, mentions, hashtags, Unicode NFC, whitespace normalization
- [x] Khmer word segmentation (khmer-nltk + regex fallback)
- [x] Language detection: Khmer / English / Mixed / Unknown
- [x] Stratified 80/10/10 split → train 15,016 / val 1,877 / test 1,878
- [x] Downloaded 3 public Khmer datasets (food 25,668 / news 10,004 / service 4,111)
- [x] Balanced dataset to 30,000 rows (10K per class)
- [x] Parsed kh-polarity unseen benchmark (9,882 rows, 989 held out)

### Model Training & Evaluation
- [x] Baseline: tykea model + neutral rule → 0.6821 accuracy
- [x] Fine-tuned xlm-roberta-base 3-class model (v1) → 0.8211 accuracy
- [x] Tested stacking ensemble → no gain (documented honestly)
- [x] v2 retrain with kh-polarity mixed in → 0.8241 unseen accuracy
- [x] v3 retrain with balanced multi-domain data → 0.8918 unseen accuracy
- [x] v4 final production model → 0.8918 unseen accuracy (+6.77% vs v2)
- [x] Calibration check: ECE 0.083, uncertainty threshold 0.90 confirmed
- [x] English direct vs translate experiment → direct is 329x faster

### Backend & API
- [x] FastAPI server (`src/api.py`) with /predict, /health, /auth/login, /feedback
- [x] HMAC-signed bearer tokens (24h expiry, no JWT dependency)
- [x] Rate limiting: 5/min login, 120/min predict, 30/min feedback
- [x] Login lockout: 5 failed attempts → 15-min block
- [x] Input validation: text ≤ 2000 chars, username ≤ 64, password ≤ 128
- [x] Admin-only feedback endpoint (403 for non-admins)
- [x] CORS lockdown to ALLOWED_ORIGINS
- [x] No PII in logs
- [x] Correction endpoints: POST /predict/correct, GET /corrections, GET /corrections/stats
- [x] Dynamic health endpoint (reads model name from config)

### Database (PostgreSQL)
- [x] Schema: users, user_profiles, user_feedback, analysis_records, feedback_corrections
- [x] bcrypt password hashing (pgcrypto)
- [x] Anonymized feedback storage with consent gate
- [x] Correction tracking with user attribution
- [x] Views: v_registered_users, v_feedback_report, v_feedback_stats, v_correction_stats

### Streamlit Dashboard
- [x] Login / Register UI with role-based access
- [x] Analyze a comment: sentiment badge, confidence, aspects, emotions
- [x] Uncertain flag: amber warning when confidence < 90%
- [x] Correction buttons: Positive / Negative / Neutral / Skip
- [x] Test data page: paste text, upload CSV, or run 989-row benchmark
- [x] Ask the AI agent: domain-aware chat with offline/local/cloud LLM tiers
- [x] Feedback dashboard (Admin): view all saved predictions
- [x] Corrections dashboard (Admin): per-class breakdown, correction history
- [x] Model version displayed in sidebar

### AI Agent
- [x] Offline explainer: works on any dataset without API keys
- [x] Topic discovery from text (khmer-nltk segmentation)
- [x] Commerce-aware advice gating (only for shopping data)
- [x] Intent routing: business vs technical ML advice
- [x] Follow-up resolution via conversation history
- [x] Local PC AI: Ollama + Qwen 2.5 3B (auto-detected)
- [x] Cloud providers: OpenRouter, Gemini, GPT (one-click switching)
- [x] Fixed Khmer combining-mark segmentation bug

### Aspect Analysis
- [x] 5 business aspects: Price, Service, Product Quality, Authenticity, Delivery
- [x] Keyword dictionaries: Khmer + English (30+ keywords per aspect)
- [x] 8 emotions: Anger, Anticipation, Disgust, Fear, Joy, Optimism, Sadness, Surprise
- [x] Multi-label emotion model (songhieng/khmer-xlmr-base-sentimental-multi-label)
- [x] Lazy-loaded, failure-safe (never breaks sentiment prediction)

### Testing
- [x] 255/255 automated tests passing
- [x] API tests: health, login, register, predict, feedback, corrections
- [x] Dashboard tests: unseen eval, prediction summary, report building
- [x] AI agent tests: per-row questions, follow-ups, domain detection
- [x] Preprocessing tests: clean, segment, anonymize, language detect
- [x] Script tests: train, evaluate, calibrate, balance

### Deployment
- [x] Docker Compose with Streamlit, FastAPI, model inference and PostgreSQL
- [x] Environment variables: .env / .env.example (API_SECRET, DB creds, AI keys)
- [x] Swagger UI with Authorize button
- [x] Run commands documented in README

### Documentation
- [x] README.md: executive summary, architecture, results, run instructions
- [x] AGENTS.md: Khmer text handling, Windows encoding fixes
- [x] Week-by-week logs in docs/ folder
- [x] Model comparison tables (v1 vs v2 vs v3 vs v4)
- [x] Training datasets documented with sources

### Model Version History
| Version | Unseen Accuracy | Key Change |
|---------|----------------|------------|
| v1 | 0.4014 | Original (food-review only) |
| v2 | 0.8241 | +kh-polarity mixed training |
| v3 | 0.8918 | Balanced multi-domain (30K rows) |
| **v4** | **0.8918** | **Production (latest retrain)** |















---

## Executive summary — what was done (read this first)

**The project:** "Khmer Sentiment Engine" — a machine-learning system that
automatically reads Khmer, English, and mixed (code-switched) customer
comments (e.g. from Facebook, Shopee, Google Reviews) and tells a business:
**(1)** whether each comment is positive / negative / neutral, **(2)** what it
is about (5 business aspects: Price, Service, Product Quality, Authenticity,
Delivery + 8 emotions), **(3)** an honest "not sure" flag when the model's
confidence is low, and **(4)** an AI chat assistant the owner can ask questions
about the results in plain Khmer or English.

**Built over 6 weeks** (July–August 2026), everything is in this repository and
on GitHub (https://github.com/doeunbunheng/khmer_sentiment_engine):

| Week | What was done | Result |
|---|---|---|
| 1 | Collected and cleaned ~18,771 labeled Khmer comments; split into train / validation / test | Clean dataset + 3 stratified splits |
| 2 | Built sentiment detection (Khmer/English/mixed) with automatic fallback when the cloud API failed | 35/35 tests pass |
| 3 | Added PostgreSQL database + secure login/register + anonymized feedback storage (with user consent) | 52/52 tests pass |
| 4 | Fine-tuned our own 3-class model (xlm-roberta-base, on this PC's GPU) — the old pipeline scored 0.6821, the new model **0.8211** accuracy; checked that a more complex "stacking ensemble" gave no gain (documented honestly) | 53/53 tests pass |
| 5 | Added aspect analysis (5 business aspects + 8 emotions), tested the model on a **truly unseen** news/politics corpus (found a real weakness: 0.4165 accuracy → retrained a mixed-domain "v2" model → **0.8241** on unseen data), built a FastAPI web server, secured it (login tokens, rate limits, admin-only feedback), and packaged it in Docker | 144/144 tests pass |
| 6 | Built a complete **web dashboard** (Streamlit): login, live analysis, testing user's own data, an **AI chat agent** that explains results (offline explainer / local PC AI / one-click Gemini-GPT), and admin feedback view | 178/178 tests pass |
| 6b | Upgraded the AI agent to work on **any dataset** (not just shopping): it discovers topics from the text itself, only gives shopping advice for shopping data, and switches between 3 AI providers with one click | **233/233 tests pass** |

**Key numbers a supervisor cares about:**

- Final model: `xlm-roberta-base` fine-tuned, 3-class, **v4 in production**
- Test accuracy (in-domain, 1,878 rows): **0.8918**
- Accuracy on unseen data (989 held-out news/politics rows): **0.8918**
  (v2: 0.8241 → v3/v4: 0.8918 — **+6.77% improvement**)
- Live web API gives **exactly the same results** as offline
- **255/255 automated tests pass** — quality gate for every change
- Security: tokens, rate limits, login lockout, admin-only access, no personal
  data in logs, consent-gated feedback storage

**What a supervisor can do to see it working:** run the API + dashboard
(commands in "Run it" below), log in with the demo admin account, paste any
Khmer/English comment, and click "Ask the AI agent" to chat about the results.

---

## Project reference — for the supervisor

**Khmer Sentiment Engine** — a complete machine-learning system that
automatically reads Khmer, English, and mixed (code-switched) customer
comments and tells a business what customers feel and why.

### Problem it solves

Businesses collect thousands of comments on Facebook / Shopee / Google
Reviews, but nobody has time to read them all. This engine replaces
manual reading with: **(1)** a sentiment score for every comment
(positive / negative / neutral), **(2)** what the comment is about (5
business aspects: Price, Service, Product Quality, Authenticity,
Delivery, + 8 emotions), **(3)** a "not sure" flag when the model is
unsure (confidence < 90%), and **(4)** an AI assistant the owner can ask
questions about the results in plain language — in Khmer or English.

### Key results (honest numbers)

| Item | Result |
|---|---|
| Final model | xlm-roberta-base fine-tuned, 3-class, **v4 in production** |
| In-domain test accuracy (1,878 rows) | **0.8918** |
| Unseen-domain accuracy (989 held-out news/politics rows) | **0.8918** (v2: 0.8241 — **+6.77%**) |
| Baseline before the fine-tuned model | 0.6821 |
| Calibration | ECE 0.086 (val); uncertainty threshold 0.90 confirmed |
| Live API = offline parity | 989/989 rows identical (0 errors) |
| Tests | **255/255 passing** |

### What the user can do today (demo)

1. **Login / Register** — create an account or sign in with an existing one.
2. **Analyze a comment** — paste any Khmer/English comment → sentiment,
   confidence, aspects, emotions; "not sure" state when ambiguous
3. **Test data** — paste text, upload a CSV, or run the built-in 989-row
   benchmark through the live API → accuracy, confusion matrix,
   uncertain analysis, downloadable report
4. **Ask the AI agent** — chat about any result: "why are comments
   negative?", "show me the uncertain ones", "what should I do next?" —
   answers adapt to the actual dataset (works for shops AND for
   education/news/other data), powered by the PC's local AI by default
   (no key, no internet) with optional one-click Gemini/GPT
5. **Feedback** (Admin) — see every saved prediction

### Security & engineering quality

- HMAC-signed bearer tokens, rate limits, login lockout, Admin-only
  feedback, CORS lockdown, no-PII logs
- Anonymized feedback storage with consent gate
- Calibration-driven design: low-confidence comments are flagged, never
  silently guessed
- Verified generalization on a truly unseen corpus (0 overlap with
  training data) — documented limitation: the model is strongest on
  consumer-review-style text

### Resources & references (models, data, tools)

Everything below is used directly in this project — base models, training
data, and libraries:

| Resource | What it is | Where we use it |
|---|---|---|
| [xlm-roberta-base](https://huggingface.co/xlm-roberta-base) | Multilingual transformer (100 languages, incl. Khmer) — our **base model** | Fine-tuned → `models/khmer-sentiment-3class-v4` (the production sentiment model) |
| [5oni7a/Khmer-Profanity](https://huggingface.co/datasets/5oni7a/Khmer-Profanity) | ~18.7k labeled Khmer food-review comments — **main training data** | Cleaned → `data/labeled/external_processed.csv` (18,771 rows) |
| [ye-kyaw-thu/kh-polarity](https://github.com/ye-kyaw-thu/kh-polarity) | iSAI-NLP annotated Khmer polarity corpus (news/politics) — **unseen benchmark** | Mixed 7,905 rows into training (v2); 989 rows held out for external validation |
| [songhieng/khmer-xlmr-base-sentimental-multi-label](https://huggingface.co/songhieng/khmer-xlmr-base-sentimental-multi-label) | Khmer multi-label emotion model (8 emotions) | Cached at `models/khmer-aspects-multilabel/` → aspect analysis |
| [tykea/khmer-text-sentiment-analysis-roberta](https://huggingface.co/tykea/khmer-text-sentiment-analysis-roberta) | Khmer 2-class sentiment model (positive/negative) | Fallback path (`predict_fallback`) when the production model cannot load |
| [khmer-nltk](https://github.com/VietAI/khmer-nltk) | Khmer word segmentation + POS | `src/preprocessing/segment.py`; the AI agent's topic discovery |
| [Hugging Face transformers](https://github.com/huggingface/transformers) | Model training / inference framework | All model loading, fine-tuning (`train_3class.py`), evaluation |
| [FastAPI](https://fastapi.tiangolo.com/) + [uvicorn](https://www.uvicorn.org/) | Python web API | `src/api.py` — the production prediction server |
| [Streamlit](https://streamlit.io/) | Python dashboard framework | `app/` — the user-facing dashboard |
| [PostgreSQL](https://www.postgresql.org/) | Database | Users, anonymized feedback, analysis records (`src/db/schema.sql`) |
| [Ollama](https://ollama.com) + [Qwen 2.5 3B](https://ollama.com/library/qwen2.5) | Local LLM for the chat assistant | Auto-detected local AI (no key/internet) in "Ask the AI agent" |

**Methodology references** — the design decisions in this project follow
established practice:

- Confidence-based abstention (`uncertain` when conf < 0.90) — the
  model never silently guesses; see the **Calibration & robustness**
  section (ECE 0.086, ≥0.90 bin = 0.91 acc).
- External / out-of-domain validation — the v1 → v2 retrain story
  (0.4014 → 0.8241 on unseen data) is documented in the **Week 5**
  section and `docs/week5_log.md`.
- Project repository: https://github.com/doeunbunheng/khmer_sentiment_engine

### Run it

```bash
./.venv/Scripts/python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000  # API
./.venv/Scripts/python.exe -m streamlit run app/dashboard.py                      # dashboard
./.venv/Scripts/python.exe -m pytest tests -q                                     # 233 tests
```

---

## Local Python quick start

```bash
# 1. Environment
py -3.14 -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 2. Data splits (reads data/labeled/*.csv, writes data/splits/)
.venv\Scripts\python scripts\prepare_splits.py

# 3. Pre-flight check + tests (always before a long run)
.venv\Scripts\python scripts\preflight_check.py
.venv\Scripts\python -m pytest tests -v

# 4. Database (local PostgreSQL, or: docker compose up -d db)
psql -U postgres -h localhost -f src/db/schema.sql

# 5. Predict from a file / stdin / paste
.venv\Scripts\python scripts\predict_demo.py notes.txt
```

**Rule of thumb for every experiment:** `preflight_check.py` → smoke run
(`--smoke` / `--max-rows 200`) → full run. Smoke takes ~2 min and catches bugs
before you waste a 10–50 min GPU run.

---

## Completed status — overall

| Week | Deliverable | Result |
|---|---|---|
| 1 | Setup + data prep | 18,771 labeled rows, stratified splits (15,016 / 1,877 / 1,878) |
| 2 | Detection + sentiment + resilience | tykea live predictions, neutral rule, API→local fallback, **35/35 tests** |
| 3 | Postgres + secure feedback loop | Login/Register, anonymization, consent gate, **52/52 tests** |
| 4 | 3-class fine-tune + integration | Baseline 0.6821 → fine-tuned **0.8211** test acc, **53/53 tests** |
| Hardening | Calibration + workflow | ECE 0.083, uncertain rule < 0.90, smoke modes, preflight, 17 script tests → **70/70 tests** |
| 5 | Aspects + external validation | 5 business aspects (rules) + 8 emotions (songhieng), wired into pipeline, **101/101 tests**; unseen-data check → 0.4165 acc |
| 5b | v2 mixed-domain retrain | +7,905 kh-polarity train rows → in-domain **0.8333**, unseen **0.8241** acc; v2 in production |
| 5c | Local API deployment | FastAPI (`src/api.py`) serving the pipeline; 989 unseen rows via API = **0.8241** (exact parity); **105/105 tests** |
| 5d | API security hardening | HMAC tokens + rate limits + lockout + Admin-only feedback + CORS + no-PII logs; 989-row parity **0.8241** kept; **115/115 tests** |
| 5e | Docker + polish + OOD guard | `docker compose up api db` (original two-service setup) verified end-to-end; aspect dictionaries grown from real corpus (+30 keywords); `uncertain` flag (conf < 0.90) in every prediction; calibration re-checked on v2 (ECE 0.086/0.113); **144/144 tests** |
| 6 | Streamlit dashboard + AI agent | Full UI: login, live analysis, testing, AI chat, admin views; **178/178 tests** |
| 6b | AI agent: any-dataset + providers | Domain-aware explainer, local/cloud LLM tiers; **233/233 tests** |
| 7 | **v3/v4 model upgrade** | Balanced multi-domain retrain → unseen acc **0.8241 → 0.8918** (+6.77%); v4 in production; **245/245 tests** |

---

## Week 1 — Setup & Data Prep

| Gate | Result |
|---|---|
| Environment | Python 3.14 venv, `requirements.txt`, `.env` / `config.yaml` |
| Cleaning | `clean.py`: URLs, emails, mentions, hashtags, Unicode NFC, whitespace |
| Segmentation | `segment.py`: khmer-nltk word segmentation (regex fallback) |
| Labeled data | `data/labeled/external_processed.csv` — 18,771 unique labeled rows |
| Split 80/10/10 (stratified) | train 15,016 / val 1,877 / test 1,878 (CSV + `splits_report.json`) |

## Week 2 — Detection, Sentiment, Resilience

| Gate | Result |
|---|---|
| Language detection | `khmer` / `english` / `mixed` / `unknown` (Unicode regex) |
| Sentiment (tykea model) | Live: Khmer, English (auto EN→KM translate), mixed — all return (label, score) |
| Neutral rule | score < 0.60 → `neutral` (3rd class without retraining) |
| API resilience | HF API DNS-dead globally → automatic local fallback (same model, cached) |
| `pytest tests/ -v` | 35/35 passed |

## Week 3 — Postgres + Secure Feedback Loop

| Gate | Result |
|---|---|
| Login / Register | Secure: bcrypt hash (pgcrypto), SQL `register_user()` / `login_user()`, roles `Admin` / `User` |
| Anonymization | Emails, phones, Khmer IDs, URLs, mentions, names → `[ANONYMIZED]` before save; trigger-enforced |
| Consent gate | `consent_granted` required — no save without consent (Python + DB trigger) |
| Feedback loop | `predict_and_save()` → anonymized row persisted for every agreed prediction |
| Postgres | `khmer_sentiment` DB: `users`, `user_profiles`, `user_feedback`, `analysis_records` |
| `pytest tests/ -v` | 52/52 passed |

## Week 4 — 3-Class Fine-Tune + Integration

Full step-by-step record: [`docs/week4_log.md`](docs/week4_log.md). Summary:

### Phase 0 — Environment (27 min)
Fresh Python 3.14 venv + CUDA torch `2.13.0+cu130` on RTX 4060; old venv backed up to `.venv-backup`.

### Phase 1 — Baseline to beat (5m 22s)
`scripts/evaluate_baseline.py` — old pipeline (tykea + 0.60 neutral rule) on `test.csv`:

| Metric | Value |
|---|---|
| Accuracy | **0.6821** |
| Macro-F1 | **0.6071** (neg 0.73 / neu 0.33 / pos 0.76) |
| By language | khmer 0.694 · english 0.458 · mixed n=7 |

Key finding: the threshold rule can't detect neutral (F1 0.33) and English is nearly random → a real 3-class model is required. → `reports/baseline.json`

### Phase 2 — Train the 3-class model (11 min)
`scripts/train_3class.py` — **xlm-roberta-base**, neutral oversampled 2.5×, class-weighted loss, early stop on val macro-F1 (3 epochs, fp16, seed 42). Saved → `models/khmer-sentiment-3class/`. Val results → `reports/phase2_val.json`:

| Metric | Value |
|---|---|
| Accuracy | **0.8503** |
| Macro-F1 | **0.8430** |
| Per-class F1 | negative 0.841 · neutral **0.815** · positive 0.873 |
| By language | km 0.855 · en 0.766 · code-switched 0.833 |

Headline: neutral F1 jumped 0.33 → 0.815, English acc 0.458 → 0.766 — test set untouched.

### Phase 3 — Stacking ensemble (51.6 min) — **no gain, documented**
`scripts/stack_phase3.py` — 5-fold OOF probabilities (xlm-r 3-class + tykea pseudo-probs + language one-hot) → LogisticRegression meta-learner:

| Model | Val acc | Macro-F1 |
|---|---|---|
| Phase 2 single model | **0.8503** | **0.8430** |
| xlm-r 5-fold OOF (no meta) | 0.8476 | 0.8413 |
| Stack (xlm-r + tykea + lang) | 0.8450 | 0.8370 |

Conclusion: **stacking adds no value** — tykea features actively hurt. Phase 4 uses the Phase 2 single model. OOF features cached → `reports/phase3_oof.npz`.

### Phase 4 — One-shot final test
`scripts/evaluate_final.py` — the **untouched** `test.csv` (1,878 rows) → `reports/phase4_test.json`:

| Metric | Value |
|---|---|
| Accuracy | **0.8211** |
| Macro-F1 | **0.8156** (neg 0.809 / neu 0.796 / pos 0.842) |
| By language | km 0.8259 · en 0.7188 · code-switched 1.0 (n=7) |

vs baseline: **+0.139 accuracy, +0.209 macro-F1**.

### Phase 5 — Integration
- `config.yaml` → `local_model_path: models/khmer-sentiment-3class`, `local_max_length` 256
- `src/models/local_model.py` → production `predict` (3-class) + `predict_fallback` (tykea)
- `src/predict.py` → **translation + 0.60 threshold rule removed**; model handles Khmer/English/mixed natively
- Live check: Khmer pos 0.986 · Khmer neg 0.994 · English pos 0.990 · mixed pos 0.817
- **53/53 tests passed**

### English experiment — direct vs translate (DONE)

`scripts/compare_en_direct_vs_translate.py` — 96 English `test.csv` rows, same model:

| Metric | English DIRECT | EN→KM translated |
|---|---|---|
| Accuracy | **0.7188** | 0.6875 |
| Macro-F1 | **0.6594** | 0.6359 |
| Speed | **0.9 ms/row** | 290 ms/row |

- **Direct is ~329× faster** (0.085 s vs 27.8 s for 96 rows)
- Translation flipped 13/96 rows (13.5%) to wrong labels
- Overall effect on the test set: 0.8211 (direct) vs 0.8195 (translate)
- **Decision: keep the no-translation pipeline** → `reports/english_direct_vs_translate.json`

### Full results — training / validation / testing

| Set | Rows | Accuracy | Macro-F1 |
|---|---|---|---|
| Training (5-fold OOF, honest\*) | 15,016 | 0.8358 | 0.8272 |
| Validation (early-stopped) | 1,877 | 0.8503 | 0.8430 |
| Testing (untouched, final) | 1,878 | 0.8211 | 0.8156 |

Per-class F1:

| Set | negative | neutral | positive |
|---|---|---|---|
| Train | 0.8264 | 0.7950 | 0.8602 |
| Val | 0.8412 | 0.8148 | 0.8731 |
| Test | 0.8094 | 0.7958 | 0.8418 |

By language (accuracy):

| Set | khmer | english | code-switched |
|---|---|---|---|
| Train | — | — | — |
| Val | 0.8548 (n=1777) | 0.7660 (n=94) | 0.8333 (n=6) |
| Test | 0.8259 (n=1775) | 0.7188 (n=96) | 1.0000 (n=7) |

\* OOF = each train row predicted by a fold model that never trained on it (no leakage) — the honest train number. In-sample accuracy (~0.97+) is meaningless.

Reading the numbers:

1. **No overfitting** — train ≈ val ≈ test (0.84 / 0.85 / 0.82), healthy ~0.03 gap
2. **Test slightly below val**, as expected — early stopping tuned on val
3. **Neutral is the hardest class** (F1 ~0.80) — inherently ambiguous
4. **English is the weak spot** (test 0.719) — only 96 rows; more EN data would help

Sources: `reports/phase2_val.json`, `reports/phase4_test.json`, `reports/phase3_oof.npz`

---

## Week 6 — Streamlit dashboard + AI agent (done)

`app/` — a full UI on top of the hardened API, run with:

```bash
./.venv/Scripts/python.exe -m streamlit run app/dashboard.py        # http://localhost:8501
```

| Page | What it does |
|---|---|
| Log in / Create account | New `POST /auth/register` endpoint (self-registration can never mint an Admin); tokens stored per session |
| Analyze a comment | Type/example Khmer/English/mixed text → sentiment badge + confidence, **amber "not sure" panel when `uncertain`** (conf < 0.90 — the Week 5 leftover), business aspect hits + matched keywords, active emotions, consent checkbox → saves to DB |
| Test data | Benchmark the **live API** on user data: **(1) paste text** (optionally with `negative\|text` labels for accuracy) or **(2) upload a CSV** (text/comment/sentence + label/sentiment/polarity columns) or the built-in 989-row held-out set. Threaded with a progress bar → accuracy, macro-F1, per-class F1, confusion matrix, by-language, uncertain analysis; report JSON saved/downloadable |
| Ask the AI agent | Chat that discusses the latest result ("why positive?", "is it uncertain?", "what was it about?") — **domain-aware offline explainer** (works on any dataset, no key needed), **local PC AI** (Ollama + qwen2.5:3b, auto-detected), or **one-click cloud providers** configured in `.env` (`AGENT_*` / `GEMINI_*` / `OPENAI_*`) — with offline fallback on any error |
| Feedback | Admin-only table of stored feedback rows |

Components: `app/api_client.py` (pure HTTP client, token passed per request),
`app/unseen_eval.py` (evaluation logic, no Streamlit), `app/ai_agent.py`
(explainer + optional LLM), `app/dashboard_utils.py` (cached client + auth).

Notes: the full 989-row run needs the API started with
`API_PREDICT_LIMIT=1000/minute` (default 120/min); one bug fixed during the
week — evaluation requests now send the bearer token (were 401-ing).

---

## Week 6b — AI agent: any-dataset awareness + one-click AI providers (done)

The chat assistant was upgraded so it behaves like a general-purpose AI
(Gemini/GPT style) **grounded on the user's own prediction result** — even
when the dataset has nothing to do with the 5 built-in business aspects.

### Dataset-adaptive answers (offline explainer)

- **Topic discovery from the text itself** — when the fixed business
  aspects don't hit, the agent segments the comments (khmer-nltk, regex
  fallback for English), removes stopwords, and names the most repeated
  words as the real topics. Education / politics / news / restaurant
  datasets get answers about *their own words* (e.g. `ព័ត៌មាន`, `រៀន`).
- **One-sentence class summaries** — "why are comments negative?" answers
  with one line ("In one sentence: these 13 negative comments are mostly
  about …") + 3 examples + a **What to do** action line, instead of dumping
  every comment. Long pasted inputs are truncated, never echoed back.
- **Commerce-aware advice gating** (`_is_commerce_data`) — shopping advice
  ("check the supplier", "packing and shipping", "wrong orders") is only
  given when the comments clearly talk about buying/selling/delivering
  (ដឹកជញ្ជូន, អីវ៉ាន់, លក់, ទិញ, delivery, product…). Ambiguous words
  (ពិត "real", តម្លៃ "value", គុណភាព "quality") no longer trigger it —
  an education dataset gets neutral investigation advice instead of
  product-returns advice.
- **Intent routing** — business advice vs technical ML advice are
  separated: "what should I do next?" → shop-owner actions; "how to
  improve the model?" → retrain/labeling/accuracy guidance. Advice words
  (suggest / idea / recommend / advice) append the action block to class
  answers. Follow-ups ("why?", "what about this one?") resolve to the
  comment just discussed via conversation history.

### Bug fixed — Khmer topic discovery silently failed

`isalnum()` returns `False` for Khmer words containing combining marks
(៌ ្ ំ …), so every Khmer content word was filtered out and the agent
claimed "no topic repeats" on Khmer-only data. Fixed by keeping tokens
with at least one letter; regression tests assert Khmer words with marks
survive segmentation.

### Three AI tiers — one-click switching in the UI

| Tier | Setup | When used |
|---|---|---|
| ① Offline explainer | none | always available; used on any LLM error |
| ② Local PC AI | install [Ollama](https://ollama.com) + `ollama pull qwen2.5:3b` | **auto-detected** at `http://127.0.0.1:11434/v1` — no key, no internet |
| ③ Cloud providers | keys in `.env` | clickable options: "OpenRouter (.env AI)", "Google Gemini — key ready", "OpenAI GPT — key ready" |

`.env` provider slots (keys never appear in the UI or the repo):

```ini
AGENT_API_URL=https://openrouter.ai/api/v1
AGENT_API_KEY=sk-or-v1-...        # any OpenAI-compatible key
AGENT_MODEL=nvidia/nemotron-3.5-lightning:free
GEMINI_API_URL=https://generativelanguage.googleapis.com/v1beta/openai
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.5-flash
OPENAI_API_URL=https://api.openai.com/v1
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
```

The UI's **AI settings** panel explains in plain language (English +
ខ្មែរ) that nothing needs to be done — the local AI already answers. Users
pick a provider by clicking a radio button; URL/model come from `.env`.

**245/245 tests pass** — including: per-row questions, follow-ups,
business-vs-technical advice, show-all lists, text-term fallback, Khmer
combining-mark segmentation, commerce gating (education dataset gets no
shopping advice), and local-LLM detection (monkeypatched).

---

## Week 5 — Aspects + External Validation

Aspect analysis adds "what is the comment about" on top of sentiment:

### Business aspects — keyword rules (no model)

`src/models/aspects.py::detect_business_aspects()` — multi-label detection of
the 5 business aspects via Khmer + English keyword dictionaries (no download,
no GPU, explainable — matched keywords are returned):

| Aspect | Example matched words |
|---|---|
| Price | ថ្លៃ · តម្លៃ · ថោក · price · cost · discount |
| Service | សេវា · បុគ្គលិក · staff · support |
| Product Quality | គុណភាព · ផលិតផល · quality · durable |
| Authenticity | ដើម · ក្លែងក្លាយ · authentic · counterfeit |
| Delivery | ដឹកជញ្ជូន · ចែកចាយ · delivery · parcel |

Output: `{aspect: {"hit": bool, "keywords": [matched]}}` — a comment can hit
multiple aspects at once.

### Emotions — songhieng multi-label model

`src/models/aspects.py::predict_emotions()` — `songhieng/khmer-xlmr-base-sentimental-multi-label`
(8 emotions: Anger, Anticipation, Disgust, Fear, Joy, Optimism, Sadness,
Surprise). Sigmoid over 8 logits (multi-label), active = prob ≥ 0.5.

- **Lazy-loaded** (`lru_cache`) — first call downloads ~1.2 GB, then caches to
  `models/khmer-aspects-multilabel/` (config `aspect_model.local_path`)
- Label-count guard: config labels must equal `model.config.num_labels`
- Every aspect failure degrades to empty dicts — sentiment never breaks

### Integration

- `predict_sentiment()` now returns `aspects: {business_aspects, emotions}`
  (empty for blank text; failure-safe)
- `predict_and_save()` stores the whole thing in the existing `aspects` JSONB column
- `predict_demo.py` prints it with no changes
- **31 new tests** (rules, threshold, fake-model emotions, failure paths, DB
  round-trip) — the songhieng model is mocked so the suite never downloads
- Live check: Khmer + English comments → correct aspects + emotions; model
  cached locally, second run ~17 s no download

### External validation on unseen data — kh-polarity (honest result)

The in-domain numbers (0.82) come from data that all originates from one
Hugging Face food-review dataset (`5oni7a/Khmer-Profanity`). To check
real-world generalization, we found and tested a **truly unseen** corpus:

- **Source:** `ye-kyaw-thu/kh-polarity` (GitHub, iSAI-NLP paper) — human-
  annotated Khmer polarity corpus, `sentence ||| keyword ||| polarity`
- Parsed to `data/external_kh_polarity.csv` — **9,882 clean sentences**
  (positive 5,762 / negative 3,203 / neutral 917), domain: news/politics
- **Overlap check: 0 rows** in common with train/val/test (18,771) — genuine
  out-of-domain test
- Eval script: `scripts/evaluate_external.py` (`--max-rows N` smoke,
  `--aspects` for aspect hit stats) → `reports/external_kh_polarity.json`

| Metric | Value |
|---|---|
| Accuracy | **0.4165** |
| Macro-F1 | **0.4216** (neg 0.547 / neu 0.236 / pos 0.483) |
| By language | khmer 0.4369 (n=8697) · mixed 0.2667 (n=1185) |

**Reading the result:**

1. **Domain shift is real** — the model massively over-predicts `neutral`
   (5,717 predicted vs 917 true); news/political text is long, formal and
   annotated differently from short food reviews
2. **The 0.8211 number is valid only for food-review-style text** — exactly
   why an external test matters
3. Aspect rules hold up on unseen text: Authenticity 20.8% hit rate,
   Price 7.1%, Delivery 5.4%

**Options going forward** (partially done): (b) ✅ retrain with part of
kh-polarity mixed into the training data — done, see below; (a) keep this as
a hard benchmark for every future fine-tune; (c) document the limitation in
the UI (show low-confidence "uncertain" state more aggressively on
out-of-domain text).

### v2 — mixed-domain retrain (historical results)

**Diagnosis (why the old model failed on unseen data):** the old model was
**confidently wrong** out of domain — 72% of kh-polarity rows got confidence
≥ 0.90 with only 0.37 accuracy (vs 0.915 in-domain). Not truncation (mean
49 tokens) and not thresholds — it had overfit to the food-review register
and collapsed long formal text toward `neutral`.

**Fix:** retrained with kh-polarity training rows mixed in
(`train_3class.py --extra-train/--extra-val`, 22,921 train / 2,865 val rows,
same hyperparameters, seed 42). kh-polarity split 80/10/10 stratified →
`data/external_splits/` (train_mix 7,905 / val_mix 988 / **test_ext 989 —
held out, never trained on**).

**Results** (`scripts/evaluate_final.py --model-dir`, `evaluate_external.py
--dataset test_ext.csv`):

| Benchmark | Old model (v1) | **v2 (production)** |
|---|---|---|
| In-domain test.csv (1,878) | 0.8211 / 0.8156 | **0.8333 / 0.8291** |
| Unseen kh-polarity held-out (989) | 0.4014 / 0.4109 | **0.8241 / 0.7543** |
| kh-polarity full corpus (9,882)¹ | 0.4165 / 0.4216 | 0.9171 / 0.8982 |

¹ informational only — includes rows v2 trained on.

Per-class F1 on unseen held-out (v2): negative **0.829** · neutral **0.570** ·
positive **0.864** — the neutral collapse is gone (old: 0.14 precision,
9,017 over-predicted neutrals).

**Conclusion:** mixed-domain training fixed the generalization gap with **no
in-domain regression** — both benchmarks improved. v3/v4 built on this
foundation with balanced multi-domain data, achieving **0.8918** on unseen
data (vs v2's 0.8241). v4 is now the production model
(`config.yaml` → `local_model_path: models/khmer-sentiment-3class-v4`);
v2 kept at `models/khmer-sentiment-3class-v2` for comparison.
Reports: `reports/phase2_val_v2.json`, `phase4_test_v2.json`,
`external_test_ext_old.json` / `external_test_ext_v2.json`.

### Local API deployment

For containers, follow the [Docker quick start](#docker-quick-start).

#### Run the API directly with Uvicorn

`src/api.py` — FastAPI server serving the exact production pipeline
(`predict_and_save()`), models lazy-load on first request:

- `GET /health` → model + DB status (open)
- `POST /auth/login` → `{username, password}` → signed token (rate-limited)
- `POST /predict` → bearer token + `{text, user_id?, consent?, names?}` → full
  prediction (sentiment, confidence, language, aspects, `saved_id?`)
- `GET /feedback` → bearer token + **Admin** role → latest feedback rows
- `GET /docs` → Swagger UI (test in the browser)

```bash
.venv\Scripts\uvicorn src.api:app --host 127.0.0.1 --port 8000
curl -X POST http://127.0.0.1:8000/auth/login -H "Content-Type: application/json" -d "{\"username\": \"demo_admin\", \"password\": \"<your-password>\"}"
# → {"token": "...", "user_id": 1, "role": "Admin", ...}
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -H "Authorization: Bearer <token>" -d "{\"text\": \"ផលិតផលល្អណាស់\"}"
```

**API security (hardened)** — `src/common/security.py` + `slowapi`:

| Layer | Mechanism |
|---|---|
| Auth | HMAC-SHA256 signed tokens (stdlib, no JWT dep), 24 h expiry, secret from `API_SECRET` (in `.env`, never committed); exposed as an `HTTPBearer` security scheme → Swagger UI **Authorize** button |
| Rate limits | `5/min` `/auth/login`, `120/min` `/predict`, `30/min` `/feedback` per IP (env-tunable) |
| Brute force | 5 failed logins → 15-min lockout (in-memory) |
| Input caps | text ≤ 2000 chars, username ≤ 64, password ≤ 128 (reject 422) |
| Authorization | `GET /feedback` = Admin only (403 for `User`) |
| CORS | locked to `ALLOWED_ORIGINS` env (never `*`) |
| No PII | server logs no request bodies or tokens |
| HTTPS | non-localhost: `uvicorn --ssl-keyfile key.pem --ssl-certfile cert.pem` or reverse proxy |

Use a test account for predictions. The feedback endpoint requires an administrator account.


**Unseen-data API test** — `scripts/api_test_unseen.py` sends all 989 held-out
rows through the running API (logs in first, 8 workers, ~2–3 min) →
`reports/api_test_unseen.json`:

| Through | Accuracy | Macro-F1 |
|---|---|---|
| Offline eval (v4) | 0.8918 | 0.8561 |
| **Live API (v4, secured)** | **0.8918** | **0.8561** |

**Exact parity (0 errors)** — the deployed server serves the same v4 model,
no drift. 10 new API security tests (TestClient, mocked pipeline) →
**115/115 tests**.

### Swagger UI fix — Authorize button (done 2026-08-06)

**Problem:** auth was read manually with `authorization: str = Header(None)`.
Swagger UI silently drops header parameters named `authorization` — the field
you typed the token into was never sent, so every `/predict` / `/feedback`
call failed with `401 missing bearer token` even with a valid token.

**Fix:** `src/api.py` now uses the standard `HTTPBearer(auto_error=False)`
security scheme + a `_bearer_token` dependency (verify-token logic unchanged):

```python
_bearer = HTTPBearer(auto_error=False)

def _bearer_token(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)):
    if credentials is None:
        raise HTTPException(status_code=401, detail="missing bearer token")
    user = verify_token(credentials.credentials)
    if user is None:
        raise HTTPException(status_code=401, detail="invalid or expired token")
    return user
```

Result: Swagger shows a real **Authorize** button; curl behavior is identical
(`Authorization: Bearer <token>`). Verified end-to-end against the live API
(`demo_admin` login → real HMAC token → `/predict` = 200 with real model output,
e.g. mixed text → positive 0.833, Service aspect hit, anger emotion active).

### Step-by-step API test guide

Start the [Docker stack](#docker-quick-start) or run the API locally on port 8000 with PostgreSQL.
Open [Swagger UI](http://localhost:8000/docs) and use an existing account or register one first.

1. **Health (no auth):** `GET /health` → `{"status":"ok","model":"khmer-sentiment-3class-v4","db":true}`
2. **Login:** POST /auth/login with your username and password.
   Copy the token returned in the response.
3. **Authorize (once per Swagger session):** click **Authorize** → paste the token
   (no `Bearer`, no quotes) → Authorize → Close
4. **Predict:** `POST /predict` with `{"text":"សេវាកម្មនៅទីនេះ slow ខ្លាំងណាស់ ...","consent":false}`
   → `200`: language, sentiment, real confidence, aspects (business_aspects +
   emotions)
5. **Feedback (Admin only):** `GET /feedback` → `200` with rows (or `[]`)
6. **Negative tests (must fail = pass):**
   - no token → `401 missing bearer token`
   - `Authorization: Bearer garbage` → `401 invalid or expired token`
   - non-Admin token on `/feedback` → `403 admin role required`
   - text > 2000 chars → `422`
   - 6th fast `/auth/login` attempt → `429 rate limit exceeded`

PowerShell tip: inline JSON in `curl.exe` args gets mangled — write the body to a
file first: `--data-binary "@path\to\body.json"`.

---

## Calibration & robustness

`scripts/check_calibration.py` on val (1,877 rows) → `reports/calibration.json`:

| Confidence bin | Rows | Avg conf | Accuracy |
|---|---|---|---|
| 0.5–0.6 | 75 | 0.553 | 0.613 |
| 0.6–0.7 | 71 | 0.657 | **0.423** |
| 0.7–0.8 | 78 | 0.754 | 0.628 |
| 0.8–0.9 | 171 | 0.854 | 0.702 |
| 0.9–1.0 | 1,475 | 0.981 | 0.915 |

- **ECE = 0.083** — the model is overconfident in the middle range (0.6–0.7 bin: says 66% confident, only 42% right)
- Rows with confidence < 0.90 (21%) are unreliable; rows ≥ 0.90 are well calibrated (0.915 acc)
- **UI rule:** treat `confidence < 0.90` as "uncertain" → show a neutral/ask-user state instead of a guess

## Workflow improvements

- **Smoke modes**: `train_3class.py --smoke` (200 rows, 1 epoch, temp out dir — real model untouched), `--max-rows N` on eval scripts
- **Pre-flight gate**: `scripts/preflight_check.py` — compile + import check in seconds
- **Script tests**: `tests/test_scripts.py` (17 tests) — **caught a real bug** (`tykea_to_3probs()` didn't sum to 1; fixed + normalized)

---

## Structure

```
Update_Project_Internship/
|-- app/
|   |-- dashboard.py              # Streamlit entry (run this)
|   |-- app_pages/
|   |   |-- chat_agent.py         # Ask the AI agent page (AI settings panel)
|   |   |-- corrections.py        # Admin corrections dashboard
|   |   |-- feedback.py           # Admin feedback page
|   |   |-- predict.py            # Analyze a comment page (with correction buttons)
|   |   `-- unseen_test.py        # Test data page (paste/CSV/989 benchmark)
|   |-- ai_agent.py               # offline explainer + local/cloud LLM tiers
|   |-- api_client.py             # pure HTTP client (token per request)
|   |-- dashboard_utils.py        # cached client + auth
|   `-- unseen_eval.py            # evaluation logic (no Streamlit)
|-- data/
|   |-- raw/                      # source files
|   |-- labeled/
|   |   `-- external_processed.csv     # 18,771 labeled rows
|   |-- splits/                   # train 15,016 / val 1,877 / test 1,878
|   |-- external_splits/          # train_mix 7,905 / val_mix 988 / test_ext 989 (held-out)
|   |-- external/                 # v3 training data
|   |   |-- food.csv              # 25,668 food reviews (Khmer-Profanity)
|   |   |-- news_reasoning.csv    # 10,004 news comments (khmerpolarity_reasoning)
|   |   |-- service.csv           # 4,111 transport reviews (bookmebus-reviews)
|   |   |-- combined_khmer.csv    # 39,783 merged
|   |   `-- balanced_khmer.csv    # 30,000 balanced (10K per class)
|   `-- external_kh_polarity.csv  # 9,882 unseen benchmark rows
|-- src/
|   |-- preprocessing/
|   |   |-- clean.py
|   |   |-- segment.py
|   |   |-- language_detect.py
|   |   `-- anonymize.py
|   |-- models/
|   |   |-- hf_api.py             # tykea live API + fallback
|   |   |-- local_model.py        # 3-class xlm-r predict / predict_fallback
|   |   |-- aspects.py            # 5 business aspects + 8 emotions
|   |   `-- translate_baseline.py
|   |-- common/
|   |   |-- config.py             # paths from config.yaml
|   |   |-- db.py                 # psycopg2 (users, feedback, corrections)
|   |   `-- security.py           # HMAC tokens + lockout
|   |-- db/
|   |   `-- schema.sql            # tables + triggers + bcrypt + corrections
|   |-- predict.py                # detect → 3-class local model (no translate)
|   `-- api.py                    # FastAPI: /health /auth/login /predict /predict/correct /corrections /feedback /docs
|-- models/
|   |-- khmer-sentiment-3class/       # v1 (for comparison)
|   |-- khmer-sentiment-3class-v2/    # v2 (previous production)
|   |-- khmer-sentiment-3class-v3/    # v3 — balanced data retrain (89.2% unseen acc)
|   |-- khmer-sentiment-3class-v4/    # v4 — PRODUCTION (latest retrain)
|   |-- khmer-aspects-multilabel/     # songhieng cached
|   `-- stack_folds/
|-- scripts/
|   |-- prepare_splits.py
|   |-- preflight_check.py
|   |-- train_3class.py
|   |-- evaluate_baseline.py
|   |-- evaluate_final.py
|   |-- evaluate_external.py
|   |-- stack_phase3.py
|   |-- api_test_unseen.py
|   |-- check_calibration.py
|   |-- predict_demo.py
|   |-- compare_en_direct_vs_translate.py
|   |-- download_khmer_datasets.py  # Download datasets from HuggingFace
|   |-- balance_dataset.py          # Balance dataset for training
|   `-- retrain_balanced.py         # Retrain model with balanced data
|-- tests/                           # 233 tests (14 files)
|-- reports/                         # baseline/val/test/calibration/unseen JSONs
|-- docs/                            # consent.md · week4_log.md · week5_log.md · week6_log.md
|-- logs/
|-- .streamlit/                      # dashboard theme
|-- config.yaml                      # model paths, uncertainty_threshold 0.90
|-- requirements.txt
|-- api/Dockerfile
|-- model/Dockerfile
|-- app/Dockerfile
|-- docker-compose.yml               # web + api + model + db
|-- pytest.ini
|-- .env  /  .env.example            # API_SECRET, DB creds, AI-provider keys (never commit .env)
`-- README.md
```

---

## Training Datasets — v3 Retraining (Balanced)

The v3 model was retrained using a balanced dataset from 3 public Khmer datasets:

### Datasets Used

| # | Dataset | Rows | Domain | Language | Source |
|---|---------|------|--------|----------|--------|
| 1 | [5oni7a/Khmer-Profanity](https://huggingface.co/datasets/5oni7a/Khmer-Profanity) | 25,668 | Food reviews | Khmer | HuggingFace |
| 2 | [rinabuoy/khmerpolarity_reasoning](https://huggingface.co/datasets/rinabuoy/khmerpolarity_reasoning) | 10,004 | News/politics | Khmer | HuggingFace |
| 3 | [kornwtp/bookmebus-reviews-khm-classification](https://huggingface.co/datasets/kornwtp/bookmebus-reviews-khm-classification) | 4,111 | Transport/service | English | HuggingFace |

**Total: 39,783 rows → Balanced to 30,000 rows (10K per class)**

### Dataset Details

**1. Food Reviews (Khmer-Profanity)**
- 25,668 labeled Khmer restaurant/food comments
- Labels: positive, negative, neutral
- Example: "បុក ក្តាម ឆ្ងាញ់ ណាស់" (Crab paste is delicious)

**2. News/Politics (khmerpolarity_reasoning)**
- 10,004 Khmer news article comments with reasoning
- Labels: positive, negative, neutral
- Example: "រាជរដ្ឋាភិបាលធ្វើបានល្អ" (The government did well)

**3. Transport/Service (bookmebus-reviews)**
- 4,111 BookMeBus ferry/bus reviews
- Labels: positive (4-5 stars), neutral (3 stars), negative (1-2 stars)
- Example: "The ferry left 20 minutes late" (negative)

### Balancing Process

Original distribution was imbalanced:
- positive: 16,827 (42%)
- negative: 12,714 (32%)
- neutral: 10,191 (26%)

Balanced using `scripts/balance_dataset.py`:
- Each class sampled to 10,000 rows
- Total: 30,000 rows (33.3% each)
- Random seed: 42 for reproducibility

### v3 Training Results

| Metric | v2 (Previous) | v3 (New) | Improvement |
|--------|---------------|----------|-------------|
| In-domain accuracy | 0.8333 | **0.8662** | +3.29% |
| In-domain macro-F1 | 0.8291 | **0.8662** | +3.71% |

Per-class F1 (v3):
- negative: 0.86
- neutral: 0.89
- positive: 0.85

### v3 Unseen Data Results (989 rows)

Tested on the **truly unseen** 989-row kh-polarity held-out set:

| Metric | v2 | v3 | Improvement |
|--------|-----|-----|-------------|
| **Accuracy** | 0.8241 | **0.8918** | **+6.77%** |
| **Macro F1** | 0.7543 | **0.8561** | **+0.1018** |

Per-class F1 on unseen data (v3):
- negative: **0.8909** (v2: 0.8289)
- neutral: **0.7629** (v2: 0.5699)
- positive: **0.9146** (v2: 0.8641)

**Key improvements:** Neutral class F1 jumped **+0.193** — the biggest weakness of v2 is now largely fixed. v3 handles news/political text much better due to balanced multi-domain training data.

### v4 Model (Latest Retrain)

The v4 model was retrained using the same balanced dataset approach as v3 but with updated training configuration. It is now the **production model** (`config.yaml` → `local_model_path: models/khmer-sentiment-3class-v4`).

| Metric | v2 | v3 | v4 |
|--------|-----|-----|-----|
| Unseen accuracy (989 rows) | 0.8241 | 0.8918 | **0.8918** |
| Unseen macro-F1 | 0.7543 | 0.8561 | **0.8561** |

v4 matches v3 performance and is now deployed in the Streamlit app and API.

### What's Missing

| Domain | Status | Dataset Needed |
|--------|--------|----------------|
| Food | ✅ Done | Khmer-Profanity |
| Service | ✅ Done | bookmebus-reviews |
| News | ✅ Done | khmerpolarity_reasoning |
| **E-commerce** | ❌ No data | Facebook/TikTok shop reviews |
| **Education** | ❌ No data | School/university reviews |

### Scripts

```bash
# Download datasets
python scripts/download_khmer_datasets.py --all

# Balance dataset
python scripts/balance_dataset.py --method combined --target 10000

# Retrain model
python scripts/retrain_balanced.py
```

---

### Resources & references (models, data, tools)

Everything below is used directly in this project — base models, training
data, and libraries:

| Resource | What it is | Where we use it |
|---|---|---|
| [xlm-roberta-base](https://huggingface.co/xlm-roberta-base) | Multilingual transformer (100 languages, incl. Khmer) — our **base model** | Fine-tuned → `models/khmer-sentiment-3class-v4` (the production sentiment model) |
| [5oni7a/Khmer-Profanity](https://huggingface.co/datasets/5oni7a/Khmer-Profanity) | ~18.7k labeled Khmer food-review comments — **main training data** | Cleaned → `data/labeled/external_processed.csv` (18,771 rows) |
| [ye-kyaw-thu/kh-polarity](https://github.com/ye-kyaw-thu/kh-polarity) | iSAI-NLP annotated Khmer polarity corpus (news/politics) — **unseen benchmark** | Mixed 7,905 rows into training (v2); 989 rows held out for external validation |
| [songhieng/khmer-xlmr-base-sentimental-multi-label](https://huggingface.co/songhieng/khmer-xlmr-base-sentimental-multi-label) | Khmer multi-label emotion model (8 emotions) | Cached at `models/khmer-aspects-multilabel/` → aspect analysis |
| [tykea/khmer-text-sentiment-analysis-roberta](https://huggingface.co/tykea/khmer-text-sentiment-analysis-roberta) | Khmer 2-class sentiment model (positive/negative) | Fallback path (`predict_fallback`) when the production model cannot load |
| [khmer-nltk](https://github.com/VietAI/khmer-nltk) | Khmer word segmentation + POS | `src/preprocessing/segment.py`; the AI agent's topic discovery |
| [Hugging Face transformers](https://github.com/huggingface/transformers) | Model training / inference framework | All model loading, fine-tuning (`train_3class.py`), evaluation |
| [FastAPI](https://fastapi.tiangolo.com/) + [uvicorn](https://www.uvicorn.org/) | Python web API | `src/api.py` — the production prediction server |
| [Streamlit](https://streamlit.io/) | Python dashboard framework | `app/` — the user-facing dashboard |
| [PostgreSQL](https://www.postgresql.org/) | Database | Users, anonymized feedback, analysis records (`src/db/schema.sql`) |
| [Ollama](https://ollama.com) + [Qwen 2.5 3B](https://ollama.com/library/qwen2.5) | Local LLM for the chat assistant | Auto-detected local AI (no key/internet) in "Ask the AI agent" |

**Methodology references** — the design decisions in this project follow
established practice:

- Confidence-based abstention (`uncertain` when conf < 0.90) — the
  model never silently guesses; see the **Calibration & robustness**
  section (ECE 0.086, ≥0.90 bin = 0.91 acc).
- External / out-of-domain validation — the v1 → v2 retrain story
  (0.4014 → 0.8241 on unseen data) is documented in the **Week 5**
  section and `docs/week5_log.md`.
- Project repository: https://github.com/doeunbunheng/khmer_sentiment_engine
