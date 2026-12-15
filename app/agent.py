from __future__ import annotations

import os
import json
import re
from collections import defaultdict
from pathlib import Path

import httpx
from dotenv import load_dotenv
from app.matching import DEFAULT_CONFIG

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
        channels = sorted({
            str(record.get("channel", "")).strip()
            for row in rows
            for record in row["sources"].values()
            if record and record.get("channel")
        })
        channel = ", ".join(channels) or "unknown"
        key = f"{pattern}|{channel}|{reasons}"
        clusters[key] = rows
    return clusters


def deterministic_analysis(cluster_key: str, rows: list[dict], config: dict) -> dict:
    pattern, channel, reasons = cluster_key.split("|", 2)
    evidence = [
        {
            "urn": row["urn"],
            "channel": next(
                (record.get("channel") for record in row["sources"].values() if record and record.get("channel")),
                None,
            ),
            "reasons": row["reasons"],
            "variance": row["variance"],
            "sources_present": [name for name, value in row["sources"].items() if value is not None],
        }
        for row in rows[:10]
    ]
    actions = {
        "missing_source": ["Confirm upstream file completeness", "Reprocess the missing feed and verify batch acknowledgements"],
        "fee": ["Reconcile fee settlement schedule", "Escalate abnormal interchange/acquirer deductions"],
        "amount": ["Trace amount units and currency conversion", "Verify duplicate, reversal, or chargeback posting"],
        "timing": ["Review T+1 cutoff and timezone normalization", "Retain original timestamps for audit"],
    }
    return {
        "cluster_key": cluster_key,
        "affected_transaction_count": len(rows),
        "root_cause_hypothesis": f"Clustered by {pattern} variance on channel {channel}. {reasons}.",
        "evidence": evidence,
        "configured_tolerances": {
            "amount_tolerance": config["amount_tolerance"],
            "fee_variance_pct": config["fee_variance_pct"],
            "timing_tolerance_hours": config["timing_tolerance_hours"],
        },
        "corrective_action_plan": actions.get(pattern, ["Validate source mappings", "Escalate to source owners"]),
        "confidence": "medium" if len(rows) < 100 else "high",
        "requires_human_review": True,
        "grounding": "Deterministic source-presence and variance evidence; no external records used.",
        "analysis_mode": "deterministic",
        "model": None,
    }


def parse_model_response(text: str) -> dict:
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.IGNORECASE)
    try:
        response = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError("Model response was not valid JSON") from exc

    if not isinstance(response, dict):
        raise ValueError("Model response must be a JSON object")
    root_cause = response.get("root_cause_hypothesis")
    evidence = response.get("evidence")
    actions = response.get("recommended_actions")
    if (
        not isinstance(root_cause, str)
        or not root_cause.strip()
        or not isinstance(evidence, list)
        or not all(isinstance(item, str) for item in evidence)
        or not isinstance(actions, list)
        or not all(isinstance(item, str) for item in actions)
    ):
        raise ValueError("Model response did not match the investigation schema")

    confidence = response.get("confidence")
    if confidence not in {"low", "medium", "high"}:
        confidence = "medium"
    return {
        "root_cause_hypothesis": root_cause.strip(),
        "evidence": evidence,
        "recommended_actions": actions,
        "confidence": confidence,
        "requires_human_review": True,
    }


async def investigate(clusters: dict[str, list[dict]], config: dict | None = None) -> list[dict]:
    config = dict(DEFAULT_CONFIG if config is None else config)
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
                "You are a cautious bank reconciliation investigator. Analyze the provided exception evidence "
                "rather than copying the deterministic baseline. Compare every observed variance with its "
                "configured tolerance and state which thresholds were breached. For missing sources, identify "
                "the absent feed and group-level pattern. Explain plausible causes only as unverified hypotheses; "
                "never assert a cause that the evidence cannot prove. Evidence items must cite URNs and measured "
                "values. Recommend specific checks that could confirm or reject each hypothesis. Always require "
                "human review for financial exceptions. Return only a JSON object with exactly these fields: "
                "root_cause_hypothesis (string), evidence (array of strings), recommended_actions (array of strings), "
                "confidence (low, medium, or high), and requires_human_review (boolean, always true).\n"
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
                model_analysis = parse_model_response(text)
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
