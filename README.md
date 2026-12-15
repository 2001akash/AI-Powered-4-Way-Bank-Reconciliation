# Recon AI — 4-Way Bank Reconciliation POC

A runnable FastAPI proof of concept covering heterogeneous feed ingestion, schema discovery, natural-language matching configuration, four-way reconciliation, clustered investigation, sample data, and a lightweight UI.

## Features

- CSV, pipe-delimited TXT, Excel XLS/XLSX, and Parquet ingestion
- Canonical column mapping and URN extraction from clearing descriptions
- Minor-unit amount normalization (for example cents to currency)
- Bounded natural-language rules with guardrails
- Match/Unmatch classification and named reasons
- Clustered, evidence-grounded investigation with deterministic fallback
- Optional Groq or OpenAI-compatible LLM enrichment
- SQLite default; PostgreSQL supported through SQLAlchemy
- Docker Compose PostgreSQL deployment

## Quick start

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

Optional Groq configuration:

```bash
export GROQ_API_KEY=your-groq-key
export GROQ_BASE_URL=https://api.groq.com/openai/v1
export GROQ_MODEL=llama-3.3-70b-versatile
```

Groq's API is OpenAI-compatible. Get a key from Groq Console and use a currently available Groq chat model. The POC also accepts legacy `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL` variables. Without an API key, it uses deterministic grounded analysis.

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
