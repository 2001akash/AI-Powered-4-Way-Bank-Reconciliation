from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import random
import re
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from math import isfinite
from pathlib import Path
from threading import Lock

import httpx
import pandas as pd
from dotenv import load_dotenv

from app.matching import BATCH_ID_FIELDS, DEFAULT_CONFIG

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

MAX_RATE_LIMIT_RETRIES = 3
MAX_CACHED_INVESTIGATIONS = 128
MAX_CONCURRENT_MODEL_REQUESTS = 3
INVESTIGATION_PROMPT_VERSION = "2026-12-15-v2"
_INVESTIGATION_CACHE = OrderedDict()
_INVESTIGATION_CACHE_LOCK = asyncio.Lock()
_MODEL_REQUEST_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_MODEL_REQUESTS)
_MODEL_METRICS_LOCK = Lock()
_MODEL_METRICS = {
    "request_attempts": 0,
    "successful_investigations": 0,
    "deterministic_fallbacks": 0,
    "rate_limit_responses": 0,
    "rate_limit_retries": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    "active_requests": 0,
    "max_observed_concurrent_requests": 0,
    "last_http_status": None,
    "last_rate_limit_retry_after": None,
    "usage_by_model": {},
}


def _record_request_attempt(status_code: int | None, retry_after: str | None = None) -> None:
    with _MODEL_METRICS_LOCK:
        _MODEL_METRICS["request_attempts"] += 1
        _MODEL_METRICS["last_http_status"] = status_code
        if status_code == 429:
            _MODEL_METRICS["rate_limit_responses"] += 1
            _MODEL_METRICS["last_rate_limit_retry_after"] = retry_after


def _record_rate_limit_retry() -> None:
    with _MODEL_METRICS_LOCK:
        _MODEL_METRICS["rate_limit_retries"] += 1


def _record_fallback() -> None:
    with _MODEL_METRICS_LOCK:
        _MODEL_METRICS["deterministic_fallbacks"] += 1


def _record_active_request(delta: int) -> None:
    with _MODEL_METRICS_LOCK:
        _MODEL_METRICS["active_requests"] += delta
        _MODEL_METRICS["max_observed_concurrent_requests"] = max(
            _MODEL_METRICS["max_observed_concurrent_requests"],
            _MODEL_METRICS["active_requests"],
        )


def _normalize_provider_usage(usage: object) -> dict[str, int]:
    if not isinstance(usage, dict):
        return {}
    aliases = {
        "prompt_tokens": ("prompt_tokens", "input_tokens"),
        "completion_tokens": ("completion_tokens", "output_tokens"),
        "total_tokens": ("total_tokens",),
    }
    counts = {}
    for output_name, input_names in aliases.items():
        value = next((usage[name] for name in input_names if name in usage), None)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            counts[output_name] = value
    return counts


def _provider_rate_limit_headers(response: httpx.Response) -> dict[str, str]:
    headers = getattr(response, "headers", {})
    header_names = (
        "retry-after",
        "x-ratelimit-limit-requests",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-reset-requests",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-tokens",
    )
    return {
        name: str(headers[name])[:80]
        for name in header_names
        if name in headers
    }


def _record_provider_usage(model: str, usage: dict[str, int]) -> None:
    with _MODEL_METRICS_LOCK:
        model_usage = _MODEL_METRICS["usage_by_model"].setdefault(
            model,
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )
        for token_type in ("prompt_tokens", "completion_tokens", "total_tokens"):
            token_count = usage.get(token_type, 0)
            _MODEL_METRICS[token_type] += token_count
            model_usage[token_type] += token_count


def _record_successful_investigation() -> None:
    with _MODEL_METRICS_LOCK:
        _MODEL_METRICS["successful_investigations"] += 1


def get_model_metrics() -> dict:
    with _MODEL_METRICS_LOCK:
        metrics = {
            key: value
            for key, value in _MODEL_METRICS.items()
            if key != "usage_by_model"
        }
        metrics["usage_by_model"] = {
            model: dict(usage)
            for model, usage in _MODEL_METRICS["usage_by_model"].items()
        }
        metrics["max_concurrent_model_requests"] = MAX_CONCURRENT_MODEL_REQUESTS
        rate_limit_responses = metrics["rate_limit_responses"]
        request_attempts = metrics["request_attempts"]
        rate_limit_ratio = rate_limit_responses / request_attempts if request_attempts else 0.0
        metrics["rate_limit_ratio"] = round(rate_limit_ratio, 3)
        metrics["rate_limit_alert"] = rate_limit_responses >= 3 and rate_limit_ratio >= 0.5
    return metrics


def _retry_delay(retry_after: str | None, attempt: int) -> float:
    if retry_after:
        try:
            seconds = float(retry_after)
            if isfinite(seconds):
                return max(0.0, seconds)
        except ValueError:
            try:
                retry_time = parsedate_to_datetime(retry_after)
                if retry_time.tzinfo is None:
                    retry_time = retry_time.replace(tzinfo=timezone.utc)
                return max(0.0, (retry_time - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return (2 ** attempt) + random.random()


async def _post_with_rate_limit_retries(
    client: httpx.AsyncClient,
    url: str,
    headers: dict,
    payload: dict,
) -> tuple[httpx.Response, int]:
    retries = 0
    while True:
        try:
            response = await client.post(url, headers=headers, json=payload)
        except httpx.RequestError:
            _record_request_attempt(None)
            raise
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            _record_request_attempt(
                exc.response.status_code,
                exc.response.headers.get("Retry-After"),
            )
            if exc.response.status_code != 429 or retries >= MAX_RATE_LIMIT_RETRIES:
                raise
            delay = _retry_delay(exc.response.headers.get("Retry-After"), retries)
            await asyncio.sleep(delay)
            retries += 1
            _record_rate_limit_retry()
        else:
            _record_request_attempt(getattr(response, "status_code", 200))
            return response, retries


def _investigation_cache_key(
    base_url: str,
    model: str,
    api_key: str,
    rows: list[dict],
    config: dict,
    prompt: str,
    analysis: dict,
) -> str:
    evidence_version = [
        {
            "urn": str(row["urn"]),
            "evidence": sorted(
                row.get("evidence", []),
                key=lambda item: item.get("evidence_id", ""),
            ),
        }
        for row in sorted(rows, key=lambda item: str(item["urn"]))
    ]
    payload = json.dumps(
        {
            "schema": INVESTIGATION_PROMPT_VERSION,
            "base_url": base_url,
            "model": model,
            "provider_identity": hashlib.sha256(api_key.encode("utf-8")).hexdigest(),
            "transaction_ids": sorted(str(row["urn"]) for row in rows),
            "evidence_version": hashlib.sha256(
                json.dumps(evidence_version, sort_keys=True, ensure_ascii=True).encode("utf-8")
            ).hexdigest(),
            "active_matching_rules": config,
            "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "analysis": analysis,
        },
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _has_channel(record: dict | None) -> bool:
    if record is None:
        return False
    channel = record.get("channel")
    return channel is not None and not pd.isna(channel) and bool(str(channel).strip())


def cluster_results(results: list[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for row in results:
        if row["status"] == "Match":
            continue
        reasons = "+".join(row["reasons"]) if row["reasons"] else "Unknown discrepancy"
        row_reasons = row["reasons"]
        pattern = (
            "fee" if "Fee variance exceeds tolerance" in row_reasons
            else "amount" if "Amount variance exceeds tolerance" in row_reasons
            else "timing" if "Timing variance exceeds tolerance" in row_reasons
            else "missing_source" if any(reason.startswith("Missing source:") for reason in row_reasons)
            else "unknown"
        )
        grouped[(pattern, reasons)].append(row)

    clusters = {}
    for (pattern, reasons), rows in grouped.items():
        channels = set()
        for row in rows:
            row_channels = {
                str(record.get("channel", "")).strip()
                for record in row["sources"].values()
                if _has_channel(record)
            }
            channels.update(row_channels or {"Unknown"})
        channels = sorted(channels)
        channel = ", ".join(channels) or "unknown"
        key = f"{pattern}|{channel}|{reasons}"
        clusters[key] = rows
    return clusters


def batch_level_analysis(rows: list[dict], pattern: str) -> dict | None:
    if pattern != "missing_source":
        return None

    batch_records = []
    missing_sources = set()
    rows_with_batch = set()
    timestamps_by_urn = defaultdict(list)
    for row in rows:
        for reason in row.get("reasons", []):
            if reason.startswith("Missing source:"):
                missing_sources.update(
                    source.strip() for source in reason.partition(":")[2].split(",") if source.strip()
                )
        for item in row.get("evidence", []):
            if item.get("field") in BATCH_ID_FIELDS and item.get("observed_value") is not None:
                batch_records.append(item)
                rows_with_batch.add(row["urn"])
            elif item.get("field") == "timestamp":
                timestamps_by_urn[row["urn"]].append(pd.Timestamp(item["observed_value"]))

    coverage = len(rows_with_batch) / len(rows) if rows else 0.0
    batch_values = {str(item["observed_value"]) for item in batch_records}
    missing_feed_label = ", ".join(sorted(missing_sources)) or "source"
    if not batch_records:
        assessment = (
            f"All {len(rows)} transactions share a missing {missing_feed_label} record, but no batch identifiers "
            "or ingestion logs were supplied. The data cannot establish whether this is one upstream "
            "batch failure or independent missing postings."
        )
    elif coverage < 1:
        assessment = (
            f"Batch identifiers are present for {len(rows_with_batch)} of {len(rows)} transactions only. "
            "The supplied data is insufficient to confirm a shared batch failure."
        )
    elif len(batch_values) == 1:
        assessment = (
            "The same batch identifier is recorded for all affected transactions. A shared batch issue "
            "is plausible, but ingestion logs are still needed to verify the cause."
        )
    else:
        assessment = (
            "Different batch identifiers are recorded across affected transactions; investigate the "
            "missing postings by batch rather than assuming one shared failure."
        )

    transaction_windows = []
    for urn, timestamps in timestamps_by_urn.items():
        if not timestamps:
            continue
        earliest = min(timestamps)
        latest = max(timestamps)
        transaction_windows.append({
            "urn": urn,
            "earliest": earliest.isoformat(),
            "latest": latest.isoformat(),
            "elapsed_hours": round((latest - earliest).total_seconds() / 3600, 2),
        })
    parsed_timestamps = [timestamp for timestamps in timestamps_by_urn.values() for timestamp in timestamps]
    processing_window = None
    if parsed_timestamps:
        earliest = min(parsed_timestamps)
        latest = max(parsed_timestamps)
        processing_window = {
            "earliest": earliest.isoformat(),
            "latest": latest.isoformat(),
            "elapsed_hours": round((latest - earliest).total_seconds() / 3600, 2),
            "transactions": transaction_windows,
        }

    return {
        "batch_identifier_coverage": round(coverage, 2),
        "batch_identifiers": [
            {
                "urn": item["urn"],
                "source": item["source"],
                "field": item["field"],
                "value": item["observed_value"],
            }
            for item in batch_records
        ],
        "ingestion_logs_available": False,
        "processing_window": processing_window,
        "assessment": assessment,
    }


def calculate_confidence(rows: list[dict], pattern: str, config: dict, batch_analysis: dict | None) -> dict:
    source_coverage = []
    channel_coverage = []
    expected_fields = 0
    observed_fields = set()
    consistency_signatures = []
    agreement_checks = []

    for row in rows:
        sources = row.get("sources", {})
        present = [name for name, record in sources.items() if record is not None]
        source_coverage.append(len(present) / max(len(sources), 1))
        available_channels = [
            record.get("channel")
            for record in sources.values()
            if _has_channel(record)
        ]
        channel_coverage.append(len(available_channels) / len(present) if present else 0.0)
        expected_fields += len(present) * 2
        for item in row.get("evidence", []):
            if item.get("field") in {"amount", "timestamp"}:
                observed_fields.add((row["urn"], item["source"], item["field"]))
        consistency_signatures.append(tuple(row.get("reasons", [])))

        evidence_by_field = defaultdict(int)
        for item in row.get("evidence", []):
            evidence_by_field[item.get("field")] += 1
        checks = (
            ("amount", "amount_max_diff", config["amount_tolerance"]),
            ("fee", "fee_diff_pct", config["fee_variance_pct"]),
            ("timestamp", "timing_hours", config["timing_tolerance_hours"]),
        )
        for field, variance_name, tolerance in checks:
            if evidence_by_field[field] > 1 and variance_name in row.get("variance", {}):
                agreement_checks.append(row["variance"][variance_name] <= tolerance)

    source_score = sum(source_coverage) / len(source_coverage) if source_coverage else 0.0
    channel_score = sum(channel_coverage) / len(channel_coverage) if channel_coverage else 0.0
    field_score = len(observed_fields) / expected_fields if expected_fields else 0.0
    agreement_score = (
        sum(agreement_checks) / len(agreement_checks)
        if agreement_checks else 0.0
    )
    most_common_signature = max(
        (consistency_signatures.count(signature) for signature in set(consistency_signatures)),
        default=0,
    )
    consistency_score = most_common_signature / len(rows) if len(rows) > 1 else 0.0
    batch_score = (
        batch_analysis["batch_identifier_coverage"]
        if pattern == "missing_source" and batch_analysis
        else 1.0
    )
    score = (
        0.20 * source_score
        + 0.10 * field_score
        + 0.05 * channel_score
        + 0.35 * agreement_score
        + 0.10 * consistency_score
        + 0.20 * batch_score
    )
    corroborated = len(rows) > 1
    level = (
        "high" if corroborated and score >= 0.8
        else "medium" if corroborated and score >= 0.6
        else "low"
    )
    return {
        "confidence": level,
        "confidence_score": round(score, 2),
        "confidence_basis": {
            "source_coverage": round(source_score, 2),
            "amount_and_timestamp_completeness": round(field_score, 2),
            "channel_completeness": round(channel_score, 2),
            "within_tolerance_source_agreement": round(agreement_score, 2),
            "cluster_consistency": round(consistency_score, 2),
            "batch_identifier_coverage": round(batch_score, 2),
            "comparison_checks": len(agreement_checks),
            "transaction_count": len(rows),
            "cross_transaction_corroboration": corroborated,
            "score_interpretation": "Evidence quality score, not probability that a root-cause hypothesis is true.",
        },
    }


def build_validation_facts(
    rows: list[dict],
    config: dict,
    channel_availability: str,
    batch_analysis: dict | None,
) -> list[dict]:
    statements = []
    variance_checks = (
        ("amount_max_diff", "amount", config["amount_tolerance"]),
        ("fee_diff_pct", "fee", config["fee_variance_pct"]),
        ("timing_hours", "timing", config["timing_tolerance_hours"]),
    )
    for row in rows:
        urn = row["urn"]
        for reason in row.get("reasons", []):
            if reason.startswith("Missing source:"):
                missing = reason.partition(":")[2].strip()
                statements.append(f"URN {urn}: no matching row was found in source feed(s): {missing}.")
            elif reason.startswith("Missing amount:"):
                missing = reason.partition(":")[2].strip()
                statements.append(f"URN {urn}: amount data is unavailable in source feed(s): {missing}.")
        for variance_name, label, tolerance in variance_checks:
            if variance_name not in row.get("variance", {}):
                continue
            observed = row["variance"][variance_name]
            relation = "exceeds" if observed > tolerance else "is within"
            unit = "%" if label == "fee" else " hours" if label == "timing" else ""
            statements.append(
                f"URN {urn}: observed {label} variance is {observed:g}{unit}; "
                f"configured tolerance is {tolerance:g}{unit}; it {relation} tolerance."
            )
        if channel_availability != "available":
            statements.append(f"URN {urn}: channel is unavailable in source data.")

    if batch_analysis:
        statements.append(batch_analysis["assessment"])

    return [
        {"fact_id": f"F{index:03}", "statement": statement}
        for index, statement in enumerate(dict.fromkeys(statements), start=1)
    ]


def deterministic_analysis(cluster_key: str, rows: list[dict], config: dict) -> dict:
    pattern, channel, reasons = cluster_key.split("|", 2)
    evidence = []
    for row in rows[:10]:
        for item in row.get("evidence", []):
            evidence.append(item)
            if len(evidence) >= 200:
                break
    temporal_evidence = [
        item
        for row in rows
        for item in row.get("evidence", [])
        if item.get("field") == "timestamp"
    ][:200]
    actions = {
        "missing_source": ["Confirm upstream file completeness", "Reprocess the missing feed and verify batch acknowledgements"],
        "fee": ["Reconcile fee settlement schedule", "Escalate abnormal interchange/acquirer deductions"],
        "amount": ["Trace amount units and currency conversion", "Verify duplicate, reversal, or chargeback posting"],
        "timing": ["Review T+1 cutoff and timezone normalization", "Retain original timestamps for audit"],
    }
    batch_analysis = batch_level_analysis(rows, pattern)
    confidence = calculate_confidence(rows, pattern, config, batch_analysis)
    record_presence = {
        row["urn"]: {name: record is not None for name, record in row.get("sources", {}).items()}
        for row in rows
    }
    channel_completeness = {
        row["urn"]: {
            name: _has_channel(record)
            for name, record in row.get("sources", {}).items()
        }
        for row in rows
    }
    channel_names = {item.strip() for item in channel.split(",")}
    if "Unknown" in channel_names and len(channel_names) == 1:
        channel_availability = "unavailable_in_source_data"
        channel_display = "Unknown"
    elif "Unknown" in channel_names:
        channel_availability = "partially_unavailable_in_source_data"
        channel_display = channel
    else:
        channel_availability = "available"
        channel_display = channel
    facts = build_validation_facts(rows, config, channel_availability, batch_analysis)
    if batch_analysis:
        root_cause = batch_analysis["assessment"]
    else:
        root_cause = f"Clustered by {pattern} variance on channel {channel_display}. {reasons}."
    return {
        "cluster_key": cluster_key,
        "affected_transaction_count": len(rows),
        "root_cause_hypothesis": root_cause,
        "facts": facts,
        "evidence": evidence,
        "temporal_evidence": temporal_evidence,
        "record_presence": record_presence,
        "channel_completeness": channel_completeness,
        "channel_availability": channel_availability,
        "batch_analysis": batch_analysis,
        "configured_tolerances": {
            "amount_tolerance": config["amount_tolerance"],
            "fee_variance_pct": config["fee_variance_pct"],
            "timing_tolerance_hours": config["timing_tolerance_hours"],
        },
        "corrective_action_plan": actions.get(pattern, ["Validate source mappings", "Escalate to source owners"]),
        **confidence,
        "requires_human_review": True,
        "grounding": "Deterministic source-presence and variance evidence; no external records used.",
        "analysis_mode": "deterministic",
        "model": None,
    }


def _contains_timestamp_literal(value: str) -> bool:
    patterns = (
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
        r"Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?\b",
        r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
        r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\s+\d{4})?\b",
        r"\b(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s*(?:UTC|GMT))?\b",
    )
    return any(re.search(pattern, value, flags=re.IGNORECASE) for pattern in patterns)


def parse_model_response(
    text: str,
    valid_evidence_ids: set[str],
    valid_fact_ids: set[str],
) -> dict:
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.IGNORECASE)
    try:
        response = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError("Model response was not valid JSON") from exc

    if not isinstance(response, dict):
        raise ValueError("Model response must be a JSON object")
    expected_fields = {
        "fact_refs",
        "root_cause_hypothesis",
        "root_cause_evidence_refs",
        "recommended_actions",
        "verification_steps",
    }
    if set(response) != expected_fields:
        raise ValueError("Model response did not match the investigation schema")
    root_cause = response.get("root_cause_hypothesis")
    fact_refs = response.get("fact_refs")
    root_evidence_refs = response.get("root_cause_evidence_refs")
    actions = response.get("recommended_actions")
    verification_steps = response.get("verification_steps")

    def valid_refs(refs: object) -> bool:
        return (
            isinstance(refs, list)
            and bool(refs)
            and all(isinstance(item, str) and item in valid_evidence_ids for item in refs)
        )

    def valid_claims(claims: object, text_field: str) -> bool:
        return isinstance(claims, list) and all(
            isinstance(claim, dict)
            and set(claim) == {text_field, "evidence_refs"}
            and isinstance(claim.get(text_field), str)
            and bool(claim[text_field].strip())
            and not _contains_timestamp_literal(claim[text_field])
            and valid_refs(claim.get("evidence_refs"))
            for claim in claims
        )

    if (
        not isinstance(root_cause, str)
        or not root_cause.strip()
        or _contains_timestamp_literal(root_cause)
        or not isinstance(fact_refs, list)
        or not fact_refs
        or not all(isinstance(item, str) and item in valid_fact_ids for item in fact_refs)
        or not valid_refs(root_evidence_refs)
        or not valid_claims(actions, "action")
        or not valid_claims(verification_steps, "step")
    ):
        raise ValueError("Model response did not match the investigation schema")

    evidence_refs = list(dict.fromkeys(
        root_evidence_refs
        + [
            evidence_id
            for claim in actions + verification_steps
            for evidence_id in claim["evidence_refs"]
        ]
    ))
    return {
        "root_cause_hypothesis": root_cause.strip(),
        "fact_refs": fact_refs,
        "root_cause_evidence_refs": root_evidence_refs,
        "evidence_refs": evidence_refs,
        "recommended_actions": actions,
        "verification_steps": verification_steps,
    }


async def investigate(clusters: dict[str, list[dict]], config: dict | None = None) -> list[dict]:
    config = {**DEFAULT_CONFIG, **(config or {})}
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("GROQ_BASE_URL", os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")).rstrip("/")
    model = os.getenv("GROQ_MODEL", os.getenv("OPENAI_MODEL", "llama-3.3-70b-versatile"))
    results = []
    async with httpx.AsyncClient(timeout=20) as client:
        for key, rows in clusters.items():
            deterministic = deterministic_analysis(key, rows, config)
            if not api_key:
                deterministic["llm_status"] = "No API key configured"
                deterministic["provider_call_made"] = False
                results.append(deterministic)
                continue
            prompt = (
                "You are a cautious bank reconciliation investigator. Do not copy the deterministic baseline. "
                "Separate confirmed facts from root-cause hypotheses and verification steps. Use only the supplied "
                "source-derived evidence objects. Compare measured variances with configured tolerances and cite "
                "fact_id and evidence_id values. Never invent transactions, amounts, channels, batches, or ingestion events. "
                "Do not include literal dates or clock times in generated claims; cite timestamp evidence IDs instead. "
                "The application renders the observed timestamps directly from source evidence. "
                "For a missing-source cluster, assess whether the supplied batch identifiers and processing window "
                "support one shared failure or leave independent missing postings equally possible. If channel is "
                "unavailable, say so. A root cause must remain explicitly unverified until verification steps pass. "
                "Return only JSON with exactly: fact_refs (non-empty array of supplied fact_id values only), "
                "root_cause_hypothesis (string), root_cause_evidence_refs (non-empty array of supplied evidence_id "
                "values only), recommended_actions (array of objects with action (string) and non-empty evidence_refs), "
                "verification_steps (array of objects with step (string) and non-empty evidence_refs). Every generated "
                "claim must cite evidence that exists in the supplied evidence objects. The application computes "
                "evidence confidence and enforces human review; do not make up either.\n"
                "Grounded investigation data:\n"
                + json.dumps(deterministic, ensure_ascii=True)
            )
            cache_key = _investigation_cache_key(
                base_url, model, api_key, rows, config, prompt, deterministic
            )
            async with _INVESTIGATION_CACHE_LOCK:
                cached = _INVESTIGATION_CACHE.get(cache_key)
                if cached is not None:
                    _INVESTIGATION_CACHE.move_to_end(cache_key)
            if cached is not None:
                deterministic.update(copy.deepcopy(cached))
                deterministic["cache_hit"] = True
                deterministic["llm_retries"] = 0
                deterministic["provider_call_made"] = False
                deterministic["provider_usage"] = {}
                deterministic["provider_rate_limits"] = {}
                results.append(deterministic)
                continue
            try:
                async with _MODEL_REQUEST_SEMAPHORE:
                    _record_active_request(1)
                    try:
                        response, retries = await _post_with_rate_limit_retries(
                            client,
                            f"{base_url}/chat/completions",
                            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                            payload={
                                "model": model,
                                "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0.1,
                            },
                        )
                    finally:
                        _record_active_request(-1)
                response_payload = response.json()
                provider_usage = _normalize_provider_usage(response_payload.get("usage"))
                _record_provider_usage(model, provider_usage)
                text = response_payload["choices"][0]["message"]["content"]
                valid_evidence_ids = {item["evidence_id"] for item in deterministic["evidence"]}
                valid_fact_ids = {item["fact_id"] for item in deterministic["facts"]}
                model_analysis = parse_model_response(text, valid_evidence_ids, valid_fact_ids)
                model_analysis["facts"] = [
                    item
                    for item in deterministic["facts"]
                    if item["fact_id"] in model_analysis["fact_refs"]
                ]
                model_analysis["evidence"] = [
                    item
                    for item in deterministic["evidence"]
                    if item["evidence_id"] in model_analysis["evidence_refs"]
                ]
                model_analysis["confidence"] = deterministic["confidence"]
                model_analysis["confidence_score"] = deterministic["confidence_score"]
                model_analysis["confidence_basis"] = deterministic["confidence_basis"]
                model_analysis["requires_human_review"] = True
                deterministic["llm_output"] = json.dumps(model_analysis, ensure_ascii=True)
                deterministic["analysis_mode"] = "model_api"
                deterministic["model"] = model
                deterministic["grounding"] = "Model-assisted analysis using supplied reconciliation evidence."
                deterministic["llm_retries"] = retries
                deterministic["cache_hit"] = False
                deterministic["provider_call_made"] = True
                deterministic["provider_usage"] = provider_usage
                deterministic["provider_rate_limits"] = _provider_rate_limit_headers(response)
                _record_successful_investigation()
                cache_value = {
                    field: copy.deepcopy(deterministic[field])
                    for field in (
                        "llm_output",
                        "analysis_mode",
                        "model",
                        "grounding",
                    )
                }
                async with _INVESTIGATION_CACHE_LOCK:
                    _INVESTIGATION_CACHE[cache_key] = cache_value
                    _INVESTIGATION_CACHE.move_to_end(cache_key)
                    while len(_INVESTIGATION_CACHE) > MAX_CACHED_INVESTIGATIONS:
                        _INVESTIGATION_CACHE.popitem(last=False)
            except httpx.HTTPStatusError as exc:
                _record_fallback()
                status_code = exc.response.status_code
                provider_code = None
                try:
                    error = exc.response.json().get("error")
                    if isinstance(error, dict) and isinstance(error.get("code"), str):
                        provider_code = re.sub(r"[^A-Za-z0-9_.-]", "", error["code"])[:80]
                except ValueError:
                    pass
                explanations = {
                    400: "request or model rejected",
                    401: "invalid or missing API key",
                    403: "API key lacks permission",
                    404: "endpoint or model not found",
                    429: "rate limit or quota exceeded after retries",
                }
                explanation = explanations.get(status_code, "provider returned an HTTP error")
                deterministic["analysis_mode"] = "deterministic_fallback"
                deterministic["model"] = model
                deterministic["llm_retries"] = MAX_RATE_LIMIT_RETRIES if status_code == 429 else 0
                deterministic["cache_hit"] = False
                deterministic["provider_call_made"] = True
                code_detail = f"; provider code {provider_code}" if provider_code else ""
                deterministic["llm_status"] = (
                    f"fallback_used: HTTP {status_code} ({explanation}{code_detail})"
                )
            except ValueError:
                _record_fallback()
                deterministic["analysis_mode"] = "deterministic_fallback"
                deterministic["model"] = model
                deterministic["cache_hit"] = False
                deterministic["provider_call_made"] = True
                deterministic["llm_status"] = "fallback_used: Invalid model response schema"
            except Exception as exc:
                _record_fallback()
                deterministic["analysis_mode"] = "deterministic_fallback"
                deterministic["model"] = model
                deterministic["cache_hit"] = False
                deterministic["provider_call_made"] = True
                deterministic["llm_status"] = f"fallback_used: {type(exc).__name__}"
            results.append(deterministic)
    return results
