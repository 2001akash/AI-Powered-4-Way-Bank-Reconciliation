from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv

from app.matching import BATCH_ID_FIELDS, DEFAULT_CONFIG

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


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
                if record and record.get("channel")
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
    expected_fields = 0
    observed_fields = set()
    consistency_signatures = []
    agreement_checks = []

    for row in rows:
        sources = row.get("sources", {})
        present = [name for name, record in sources.items() if record is not None]
        source_coverage.append(len(present) / max(len(sources), 1))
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
    field_score = len(observed_fields) / expected_fields if expected_fields else 0.0
    agreement_score = (
        sum(agreement_checks) / len(agreement_checks)
        if agreement_checks else 0.0
    )
    most_common_signature = max(
        (consistency_signatures.count(signature) for signature in set(consistency_signatures)),
        default=0,
    )
    consistency_score = most_common_signature / len(rows) if rows else 0.0
    batch_score = (
        batch_analysis["batch_identifier_coverage"]
        if pattern == "missing_source" and batch_analysis
        else 1.0
    )
    score = (
        0.20 * source_score
        + 0.10 * field_score
        + 0.40 * agreement_score
        + 0.10 * consistency_score
        + 0.20 * batch_score
    )
    level = "high" if score >= 0.8 else "medium" if score >= 0.6 else "low"
    return {
        "confidence": level,
        "confidence_score": round(score, 2),
        "confidence_basis": {
            "source_coverage": round(source_score, 2),
            "amount_and_timestamp_completeness": round(field_score, 2),
            "within_tolerance_source_agreement": round(agreement_score, 2),
            "cluster_consistency": round(consistency_score, 2),
            "batch_identifier_coverage": round(batch_score, 2),
            "comparison_checks": len(agreement_checks),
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
    actions = {
        "missing_source": ["Confirm upstream file completeness", "Reprocess the missing feed and verify batch acknowledgements"],
        "fee": ["Reconcile fee settlement schedule", "Escalate abnormal interchange/acquirer deductions"],
        "amount": ["Trace amount units and currency conversion", "Verify duplicate, reversal, or chargeback posting"],
        "timing": ["Review T+1 cutoff and timezone normalization", "Retain original timestamps for audit"],
    }
    batch_analysis = batch_level_analysis(rows, pattern)
    confidence = calculate_confidence(rows, pattern, config, batch_analysis)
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
    root_cause = response.get("root_cause_hypothesis")
    fact_refs = response.get("fact_refs")
    evidence_refs = response.get("evidence_refs")
    actions = response.get("recommended_actions")
    verification_steps = response.get("verification_steps")
    if (
        not isinstance(root_cause, str)
        or not root_cause.strip()
        or not isinstance(fact_refs, list)
        or not fact_refs
        or not all(isinstance(item, str) and item in valid_fact_ids for item in fact_refs)
        or not isinstance(evidence_refs, list)
        or not evidence_refs
        or not all(isinstance(item, str) and item in valid_evidence_ids for item in evidence_refs)
        or not isinstance(actions, list)
        or not all(isinstance(item, str) and item.strip() for item in actions)
        or not isinstance(verification_steps, list)
        or not all(isinstance(item, str) and item.strip() for item in verification_steps)
    ):
        raise ValueError("Model response did not match the investigation schema")

    return {
        "root_cause_hypothesis": root_cause.strip(),
        "fact_refs": fact_refs,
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
                results.append(deterministic)
                continue
            prompt = (
                "You are a cautious bank reconciliation investigator. Do not copy the deterministic baseline. "
                "Separate confirmed facts from root-cause hypotheses and verification steps. Use only the supplied "
                "source-derived evidence objects. Compare measured variances with configured tolerances and cite "
                "fact_id and evidence_id values. Never invent transactions, amounts, channels, batches, or ingestion events. "
                "For a missing-source cluster, assess whether the supplied batch identifiers and processing window "
                "support one shared failure or leave independent missing postings equally possible. If channel is "
                "unavailable, say so. A root cause must remain explicitly unverified until verification steps pass. "
                "Return only JSON with exactly: fact_refs (non-empty array of supplied fact_id values only), "
                "root_cause_hypothesis (string), "
                "evidence_refs (non-empty array of supplied evidence_id values only), recommended_actions (array "
                "of strings), verification_steps (array of strings). The application computes evidence confidence "
                "and enforces human review; do not make up either.\n"
                "Grounded investigation data:\n"
                + json.dumps(deterministic, ensure_ascii=True)
            )
            try:
                response = await client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1},
                )
                response.raise_for_status()
                text = response.json()["choices"][0]["message"]["content"]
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
            except httpx.HTTPStatusError as exc:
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
                    429: "rate limit or quota exceeded",
                }
                explanation = explanations.get(status_code, "provider returned an HTTP error")
                deterministic["analysis_mode"] = "deterministic_fallback"
                deterministic["model"] = model
                code_detail = f"; provider code {provider_code}" if provider_code else ""
                deterministic["llm_status"] = (
                    f"fallback_used: HTTP {status_code} ({explanation}{code_detail})"
                )
            except ValueError:
                deterministic["analysis_mode"] = "deterministic_fallback"
                deterministic["model"] = model
                deterministic["llm_status"] = "fallback_used: Invalid model response schema"
            except Exception as exc:
                deterministic["analysis_mode"] = "deterministic_fallback"
                deterministic["model"] = model
                deterministic["llm_status"] = f"fallback_used: {type(exc).__name__}"
            results.append(deterministic)
    return results
