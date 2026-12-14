# Khmer Sentiment Engine

Classify Khmer, English, and mixed-language comments as **positive**, **neutral**, or **negative**. Each prediction includes a confidence score, an uncertainty flag, business aspects, and detected emotions.

Use the Streamlit dashboard to review individual comments, evaluate a CSV, or correct a prediction. Applications can call the same prediction pipeline through FastAPI.

[Quick start](#quick-start) · [Dashboard](#dashboard) · [Architecture](#architecture) · [API](#api) · [Development](#development) · [Training](#training) · [Evaluation](#evaluation) · [Troubleshooting](#troubleshooting)

## Quick start

You need Docker Desktop or Docker Engine with Compose v2, plus the two model directories below. Run the commands from the repository root in PowerShell.

### 1. Prepare the models

**The trained weights are not included in Git.** Obtain the fine-tuned v4 checkpoint from the project maintainer. For emotion detection, use the [Khmer XLM-R multi-label checkpoint](https://huggingface.co/songhieng/khmer-xlmr-base-sentimental-multi-label). Each directory needs the model configuration, weights, and tokenizer files.

```text
models/
├── khmer-sentiment-3class-v4/
└── khmer-aspects-multilabel/
```

These paths come from `model.local_model_path` and `aspect_model.local_path` in [config.yaml](config.yaml). The model container loads both checkpoints offline from a read-only mount. It cannot download missing files at startup.

### 2. Configure the environment

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` before starting the stack. Keep it out of version control.

| Variable | Purpose |
| --- | --- |
| `API_SECRET` | Required. Set a long, random secret for signing access tokens. |
| `DB_NAME`, `DB_USER`, `DB_PASSWORD` | PostgreSQL database and credentials. Set a unique password before the first startup. |
| `API_TOKEN_TTL` | Token lifetime in seconds. Defaults to 86,400 (24 hours). |
| `API_LOGIN_LIMIT`, `API_PREDICT_LIMIT` | Default limits per IP are 5 logins and 120 predictions per minute. |
| `YOUTUBE_API_KEY` | Optional. Enables YouTube comment collection in the dashboard. |

### 3. Start the services

```powershell
docker compose up -d --build --wait
docker compose ps
Invoke-RestMethod http://localhost:8000/health
```

The API should return `status` equal to `ok` and `db` equal to `true`. Open the [dashboard](http://localhost:8501), register an account, and try a comment such as **សេវាកម្មល្អណាស់!**. A successful prediction also confirms that the API can reach the model.

## Dashboard

Use **Analyze a comment** to inspect a single prediction. For example, a comment such as **សេវាកម្មល្អ but delivery was slow** contains two different opinions. Review the matched aspect keywords alongside the overall label before deciding whether to submit a correction.

| Task | Where to start |
| --- | --- |
| Evaluate a dataset | Open **Test data** and paste comments, upload a UTF-8 CSV, or choose a built-in dataset. Include reference labels to calculate accuracy and macro F1. |
| Investigate errors | Review the confusion matrix and per-language metrics. Download the JSON report to compare runs. |
| Explain a result | Open **Ask the AI agent** after a prediction or dataset run. The offline explainer works without an API key. |
| Collect YouTube comments | Set `YOUTUBE_API_KEY` and recreate the web container. The dashboard saves collected CSV files under `data/raw/`. |
| Review feedback | Sign in as an administrator to inspect saved feedback and corrections. |

For a labeled upload, use the following CSV format. Leave out the `label` column when you only need predictions.

```csv
text,label
"សេវាកម្មល្អណាស់!",positive
"The order arrived on Monday.",neutral
"Delivery was too slow.",negative
```

The optional AI chat can send comments and conversation history to a configured provider. Use the offline explainer for sensitive data. When running Streamlit in Docker, `127.0.0.1` refers to the web container, so automatic detection of Ollama on the host may fail.

## Architecture

```mermaid
flowchart LR
    Browser --> Web[Streamlit]
    Web --> API[FastAPI]
    Client[API client] --> API
    API --> Model[CPU inference]
    API --> DB[(PostgreSQL)]
```

| Service | Container | Image | Address |
| --- | --- | --- | --- |
| `web` | `khmer_sentiment_web` | `update_project_internship-web:latest` | [Dashboard](http://localhost:8501) |
| `api` | `khmer_sentiment_api` | `update_project_internship-api:latest` | [API documentation](http://localhost:8000/docs) |
| `model` | `khmer_sentiment_model` | `update_project_internship-model:latest` | `http://model:8001` inside Compose only |
| `db` | `khmer_sentiment_db` | `postgres:16-alpine` | `localhost:5432` |

FastAPI handles authentication, rate limits, and database writes. It sends only the comment text to the model service. The model uses XLM-R for sentiment, keyword rules for business aspects, and a separate multi-label classifier for emotions.

The [Compose configuration](docker-compose.yml) waits for PostgreSQL and the model to become healthy before starting the API. Streamlit then connects to `http://api:8000`. The [dashboard](app/Dockerfile), [API](api/Dockerfile), and [model](model/Dockerfile) builds share the repository root and [.dockerignore](.dockerignore) so they can import code from `src/`.

### Data and persistence

- PostgreSQL stores accounts, analysis records, corrections, and feedback in the `pgdata` volume. The [schema](src/db/schema.sql) runs only when PostgreSQL initializes a fresh volume.
- The dashboard reads and writes the host's `data/` and `reports/` directories. Review uploaded data and generated reports before sharing them.
- Setting `consent` to `false` skips optional feedback storage. The API still attempts to record an anonymized analysis for authenticated predictions. See the [consent notes](docs/consent.md).

## API

Open [Swagger UI](http://localhost:8000/docs) for request schemas and interactive examples. New accounts receive the `User` role.

| Method | Endpoint | Access | Purpose |
| --- | --- | --- | --- |
| GET | `/health` | Public | Check API status, configured model, and database connectivity |
| POST | `/auth/register` | Public | Create an account |
| POST | `/auth/login` | Public | Obtain a bearer token |
| POST | `/predict` | User or admin | Analyze a comment of up to 2,000 characters |
| POST | `/predict/correct` | User or admin | Submit a corrected label for an analysis |
| GET | `/feedback` | Admin | Review feedback |
| GET | `/corrections` | Admin | List corrections |
| GET | `/corrections/stats` | Admin | Inspect correction statistics |

### Make a prediction

After registering, run this PowerShell example. Enter your application credentials when prompted.

```powershell
$api = 'http://localhost:8000'
$account = Get-Credential -Message 'Enter your Khmer Sentiment Engine credentials'
$login = @{
    username = $account.UserName
    password = $account.GetNetworkCredential().Password
} | ConvertTo-Json

$session = Invoke-RestMethod -Method Post -Uri "$api/auth/login" `
    -ContentType 'application/json; charset=utf-8' -Body $login

$body = @{ text = 'សេវាកម្មល្អណាស់!'; consent = $false } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$api/predict" `
    -Headers @{ Authorization = "Bearer $($session.token)" } `
    -ContentType 'application/json; charset=utf-8' -Body $body
```

Treat `uncertain: true` as a signal to review the prediction. The default threshold is 0.90. Empty input also returns an uncertain result. A neutral label with zero confidence can indicate an inference failure.

To correct a result, send its `analysis_id`, `original_label`, and `corrected_label` to `POST /predict/correct`. Corrections are stored for review and do not immediately change model weights.

## Development

For local development, use Python 3.11 and the root [requirements.txt](requirements.txt). The smaller service-specific requirements files are for Docker builds.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONIOENCODING = 'utf-8'
python -m pip install -r requirements.txt httpx
python -m pytest -q
```

To run the application outside Docker, start only the database with `docker compose up -d db`. Stop any containerized API and dashboard already using ports 8000 and 8501. Run each command below in a separate terminal with the virtual environment activated.

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
python -m streamlit run app/dashboard.py
```

With `MODEL_URL` unset, the local API loads the models in-process. For a standalone prediction from a UTF-8 text file, run `python scripts/predict_demo.py notes.txt`.

## Training

The balanced training workflow starts with a labeled UTF-8 CSV at `data/external/combined_khmer.csv`. Use the three labels shown in the [dashboard example](#dashboard). Keep the external test set separate from the training data.

| Stage | Script | Output |
| --- | --- | --- |
| Balance classes | [balance_dataset.py](scripts/balance_dataset.py) | `data/external/balanced_khmer.csv` |
| Fine-tune the classifier | [retrain_balanced.py](scripts/retrain_balanced.py) | A checkpoint in the directory supplied with `--out-dir` |
| Evaluate a checkpoint | [evaluate_external.py](scripts/evaluate_external.py) | A JSON report under `reports/` |

Run a short training check before a full experiment. The smoke test uses a temporary directory. The full run writes to `models/sentiment-candidate` to preserve the deployed checkpoint.

```powershell
python scripts/balance_dataset.py --method combined --target 10000
python scripts/retrain_balanced.py --smoke
python scripts/retrain_balanced.py --out-dir models/sentiment-candidate
```

To evaluate the candidate, replace the `--model-dir` and `--report-name` values in the next section. To deploy it, update `model.local_model_path` in `config.yaml` and rebuild the stack. The configuration file is copied into both the API and model images.

## Evaluation

The following results come from saved offline reports for the same [989-row external test split](data/external_splits/test_ext.csv) derived from [kh-polarity](https://github.com/ye-kyaw-thu/kh-polarity).

| Checkpoint | Accuracy | Macro F1 |
| --- | ---: | ---: |
| [v2](reports/external_test_ext_v2.json) | 82.41% | 0.7543 |
| [v3](reports/external_test_ext_v3.json) | 89.18% | 0.8561 |

The default checkpoint is **v4**. The repository does not include a separate v4 report for this split. To generate one in the local Python environment, run the following command.

```powershell
python scripts/evaluate_external.py `
    --dataset data/external_splits/test_ext.csv `
    --model-dir models/khmer-sentiment-3class-v4 `
    --report-name external_test_ext_v4.json
```

For a live API evaluation, open **Test data** in the dashboard and select the same CSV. Check the number of failed requests before comparing the results with an offline report.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Model fails to start | Run `docker compose logs --tail 100 model`. Verify both checkpoint paths and tokenizer files. |
| API returns 503 during prediction | Check `docker compose ps` and the model logs. Port 8001 is internal to Compose. |
| Dashboard cannot reach the API | Use `http://api:8000` inside Compose and `http://localhost:8000` for a dashboard running on the host. |
| API returns 401 or 429 | Sign in again for an expired token. For a rate limit, wait before retrying. |
| PostgreSQL rejects new credentials | Check the credentials used when `pgdata` was initialized. Editing `.env` does not update an existing database user. |

After replacing weights at the same paths, run `docker compose restart model`. After changing shared code or configuration, rerun `docker compose up -d --build --wait`.

Use `docker compose down` to remove the containers and keep the database. **Adding `-v` deletes the database volume.**

## Further reading

- [Project structure and data flow](PROJECT_STRUCTURE.md)
- [Training notes](docs/week4_log.md) · [External validation](docs/week5_log.md) · [Dashboard development](docs/week6_log.md)
- [Previous README with the full experiment history](https://github.com/doeunbunheng/khmer_sentiment_engine/blob/be33249469a0e4817b31de97d61e1fc2dfac1bb4/README.md)
