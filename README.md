# Recon AI — 4-Way Bank Reconciliation POC

A runnable FastAPI proof of concept covering heterogeneous feed ingestion, schema discovery, natural-language matching configuration, four-way reconciliation, clustered investigation, sample data, and a lightweight UI.

## Features

- CSV, pipe-delimited TXT, Excel XLS/XLSX, and Parquet ingestion
- Canonical column mapping and URN extraction from clearing descriptions
- Minor-unit amount normalization (for example cents to currency)
- Bounded natural-language rules with guardrails
- Match/Unmatch classification and named reasons
- Source-row evidence with observed/reference values, field variances, and missing-field markers
- Clustered investigation with batch/window checks, evidence-based confidence, and mandatory human review flagging
- Model root-cause hypotheses, actions, and verification steps each cite validated source evidence IDs
- Exact source timestamps are rendered from deterministic evidence; generated claims cannot introduce date/time literals
- Optional Groq or OpenAI-compatible LLM enrichment
- Bounded concurrent model requests, rate-limit retries, deterministic fallback, and process-local provider metrics
- SQLite default; PostgreSQL supported through SQLAlchemy
- Docker Compose PostgreSQL deployment

## Quick start

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. Upload the four files in `data/`:

- Gateway: `gateway.csv`
- Core: `core.csv`
- GL: `gl.csv`
- Clearing: `clearing.csv`

The sample feeds include two transactions missing from the GL feed so the UI demonstrates multi-transaction exception clustering.

Evidence confidence is a transparent evidence-quality score, not the probability that a root-cause hypothesis is true. It combines record presence (20%), amount/timestamp completeness (10%), channel completeness (5%), within-tolerance source agreement (35%), cluster consistency (10%), and batch-identifier coverage (20%; set to full weight when batch data is not relevant). A single-transaction cluster has no cross-transaction corroboration and is labeled Low. Record presence is reported separately from channel-field completeness.

Optional Groq configuration: edit `.env` and set `GROQ_API_KEY` to your key. The app loads this file at startup; keep it private and restart the app after changing it.

```bash
export GROQ_API_KEY=your-groq-key
export GROQ_BASE_URL=https://api.groq.com/openai/v1
export GROQ_MODEL=openai/gpt-oss-20b
```

Groq's API is OpenAI-compatible. Get a key from Groq Console and use a currently available Groq chat model. The POC also accepts legacy `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL` variables. It retries HTTP 429 responses at most three times with exponential backoff and jitter, honoring `Retry-After` when supplied, and falls back to deterministic grounded analysis if the request still fails. At most three model requests run concurrently per process. Successful structured investigations are cached in memory (up to 128 entries) using transaction IDs, source-evidence hash, active rules, prompt version/hash, provider, and model; fallbacks are not cached and entries do not persist across restarts. The UI and `GET /api/model/metrics` expose process-local request, rate-limit, fallback, concurrency, and token-usage totals.

The demo includes assign, approve, reject, and resolve actions with persisted review state and append-only audit events; see `GET`/`POST /api/investigations/{id}/review`. Reviewer roles and investigation owners are selected from fixed demo lists; identities are not authenticated. Approve, reject, and resolve require a substantive audit note, events store UTC timestamps and old/new statuses, and invalid transitions are rejected. The UI disables actions that are invalid for the current status. This workflow is for demonstration only; production use requires authenticated identity, authorization, migrations, and operational audit controls.

## API examples

```bash
curl http://localhost:8000/api/health

curl -X POST http://localhost:8000/api/config/natural-language \
  -H 'Content-Type: application/json' \
  -d '{"text":"Allow a 1-day timing difference and up to 1.5% fee variance"}'

curl -X POST http://localhost:8000/api/reconcile \
  -F gateway=@data/gateway.csv \
  -F core=@data/core.csv \
  -F gl=@data/gl.csv \
  -F clearing=@data/clearing.csv
```

## PostgreSQL / Docker

```bash
docker compose up --build
```

The API uses PostgreSQL in this deployment. For a local custom PostgreSQL database:

```bash
export DATABASE_URL="postgresql+psycopg://user:password@localhost:5432/recon"
```

## Tests

```bash
pytest -q
```

## Architecture and trade-offs

See `ARCHITECTURE.md`. The POC is intentionally dependency-light and processes uploaded feeds in memory. Production deployments should replace this with object storage, partitioned jobs, a distributed queue, PostgreSQL partitions, and streaming ingestion.

## Interview demonstration flow

Use this sequence for a repeatable panel demo:

1. Start the POC and open `http://localhost:8000`.
2. Apply the prefilled natural-language rule or change it to a known bounded value, such as `Allow a 2-day timing difference and up to 2% fee variance`.
3. Upload `data/gateway.csv`, `data/core.csv`, `data/gl.csv`, and `data/clearing.csv`.
4. Point out the reconciliation summary, the match/unmatch reasons, and source evidence.
5. Inspect the missing-GL cluster. The sample data contains three missing-GL transactions (`100000000004`, `100000000007`, and `100000000008`) and demonstrates clustered treatment instead of one investigation per row.
6. Show that the evidence assessment is explicitly separated from root-cause confidence and that every model claim is constrained to source evidence IDs.
7. Demonstrate assign/approve/reject/resolve using the demo role selectors and an audit reason. Explain that identities are demo-only and are not authentication.
8. Open `/api/model/metrics` to show provider request, retry, cache, concurrency, token, and fallback telemetry.

For an API-only smoke run:

```bash
curl -X POST http://localhost:8000/api/config/natural-language \
  -H 'Content-Type: application/json' \
  -d '{"text":"Allow a 1-day timing difference and up to 1.5% fee variance"}'

curl -X POST http://localhost:8000/api/reconcile \
  -F gateway=@data/gateway.csv \
  -F core=@data/core.csv \
  -F gl=@data/gl.csv \
  -F clearing=@data/clearing.csv
```

The reconciliation response includes the full result set, evidence bundle, investigation clusters, and persisted investigation IDs for review actions.

## Deliverable coverage

- `ARCHITECTURE.md`: production architecture, matching stages, investigation scaling, guardrails, LLMOps, and trade-offs.
- `app/`: FastAPI application, ingestion/schema discovery, reconciliation engine, grounded agent, and persistence models.
- `data/`: repeatable CSV sample feeds.
- `templates/` and `static/`: lightweight panel-facing UI.
- `tests/test_poc.py`: normalization, matching, clustering, grounding, retry/cache behavior, and workflow coverage.

## Demonstration Video: https://www.loom.com/share/fb568a0eefb74fdc8c97f6573cb6c472
