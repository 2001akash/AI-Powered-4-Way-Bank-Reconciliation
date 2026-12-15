# Recon AI Architecture

## Scope and production target

The POC reconciles four feeds and demonstrates ingestion, schema discovery, configurable matching, clustered investigation, persistence, and a web UI. The production target is 1 crore+ transactions per day.

## End-to-end architecture

```mermaid
flowchart LR
  F[Gateway, Core, GL, Clearing] --> I[Object Storage / Landing Zone]
  I --> V[Virus, Corruption & Schema Validation]
  V --> N[Canonicalization & PII Redaction]
  N --> Q[Distributed Match Job Queue]
  Q --> M[Partitioned Matching Engine]
  M --> R[(PostgreSQL / Analytical Store)]
  R --> C[Cluster & Investigation Agent]
  C --> H[Analyst HITL Review]
  H --> R
  R --> API[FastAPI APIs / UI]
```

- Ingest at least-once via signed uploads or scheduled SFTP/S3 events.
- Immutable raw feed retention, checksums, quarantine, and idempotency keys.
- Canonicalize feeds into an append-only transaction event store; partition by settlement date and URN hash.
- Run a rule-driven matching stage and persist all evidence as a full audit trail.
- Expose APIs and a read model for the UI and downstream BI.

## Matching engine

Production matching should be staged: exact URN/amount match, normalized URN/amount match, fee-aware match, time-window match, and exception classification. Use batched SQL and streaming frameworks at scale; PostgreSQL partitioning and indexes support a POC/medium scale, while Spark/Flink or dedicated workers support 1Cr+ daily transactions. Rules are data, not code.

## Scalable agentic investigation

Group by missing-source pattern, root-cause category, channel/bank, and variance bucket. Assign cluster IDs and use deterministic evidence extraction first. The LLM receives only a typed evidence bundle and must cite source rows and URN counts. Cache cluster findings, cap rows per prompt, and rerun after rule changes or analyst feedback.

## Guardrails, security, and HITL

- Allow only bounded numeric/timing rules and approved key fields.
- Reject empty, oversized, wrong-format, duplicate, and corrupted feeds.
- RBAC, TLS, secret manager, encryption at rest, masking, and immutable audit logs.
- Analysts approve/reject findings and override statuses with reason codes.
- No LLM action directly changes financial data.

## LLMOps, resilience, and evaluation

Store prompt/model/version, evidence, and output lineage. Deterministic fallback remains available. Circuit-breaker and timeout external calls; cache stable cluster investigations. Evaluate schema mapping accuracy, recall/precision against golden matches, false-positive rate, cluster coverage, groundedness, and analyst correction rate. Golden datasets and canary feeds run in CI.

## POC trade-offs

SQLite and in-process background logic keep setup lightweight. PostgreSQL is supported through `DATABASE_URL`. Production requires Kubernetes or managed workers, object storage, and a distributed event pipeline.
