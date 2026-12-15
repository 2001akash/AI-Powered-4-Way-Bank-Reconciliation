from __future__ import annotations

import os
from collections import defaultdict

import httpx


def cluster_results(results: list[dict]) -> dict[str, list[dict]]:
    clusters = defaultdict(list)
    for row in results:
        if row["status"] == "Match":
            continue
        reasons = "+".join(row["reasons"]) if row["reasons"] else "Unknown discrepancy"
        channel = next((str(r.get("channel", "unknown")) for r in row["sources"].values() if r), "unknown")
        variance = row["variance"]
        pattern = "fee" if "fee_diff_pct" in variance else "amount" if "amount_max_diff" in variance else "timing" if "timing_hours" in variance else "missing_source"
        key = f"{pattern}|{channel}|{reasons}"
        clusters[key].append(row)
    return dict(clusters)


def deterministic_analysis(cluster_key: str, rows: list[dict]) -> dict:
    pattern, channel, reasons = cluster_key.split("|", 2)
    evidence = [
        {"urn": r["urn"], "variance": r["variance"], "sources_present": [k for k, v in r["sources"].items() if v is not None]}
        for r in rows[:10]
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
        "corrective_action_plan": actions.get(pattern, ["Validate source mappings", "Escalate to source owners"]),
        "confidence": "medium" if len(rows) < 100 else "high",
        "grounding": "Deterministic source-presence and variance evidence; no external records used.",
    }


async def investigate(clusters: dict[str, list[dict]]) -> list[dict]:
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("GROQ_BASE_URL", os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")).rstrip("/")
    model = os.getenv("GROQ_MODEL", os.getenv("OPENAI_MODEL", "llama-3.3-70b-versatile"))
    results = []
    async with httpx.AsyncClient(timeout=20) as client:
        for key, rows in clusters.items():
            deterministic = deterministic_analysis(key, rows)
            if not api_key:
                results.append(deterministic)
                continue
            prompt = (
                "You are a bank reconciliation investigator. Using only the supplied grounded evidence, "
                "produce JSON with root_cause_hypothesis, evidence, corrective_action_plan, and confidence. "
                "Do not invent missing data.\nEvidence: " + str(deterministic)
            )
            try:
                response = await client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1},
                )
                response.raise_for_status()
                text = response.json()["choices"][0]["message"]["content"]
                deterministic["llm_output"] = text
            except Exception as exc:
                deterministic["llm_status"] = f"fallback_used: {type(exc).__name__}"
            results.append(deterministic)
    return results
