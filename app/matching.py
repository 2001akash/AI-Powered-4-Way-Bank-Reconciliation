from __future__ import annotations

import re

import pandas as pd

DEFAULT_CONFIG = {
    "key_fields": ["urn"],
    "amount_tolerance": 0.01,
    "fee_variance_pct": 1.5,
    "timing_tolerance_hours": 24,
    "require_all_four_sources": False,
}

MAX_GUARDS = {
    "amount_tolerance": 100.0,
    "fee_variance_pct": 100.0,
    "timing_tolerance_hours": 168,
}

BATCH_ID_FIELDS = (
    "batch",
    "batch_id",
    "batch_number",
    "batch_ref",
    "batch_reference",
    "file_id",
    "settlement_batch",
    "settlement_batch_id",
    "settlement_batch_number",
)


def _build_evidence(urn: str, sources: dict) -> list[dict]:
    evidence = []
    for source, record in sources.items():
        if record is None:
            evidence.append({
                "evidence_id": f"{urn}:{source}:record_presence",
                "urn": urn,
                "source": source,
                "field": "record_presence",
                "observed_value": "missing",
                "reference_value": "feed has no row for this URN",
            })
            continue

        row_number = record.get("row_number")
        for field in ("channel",):
            value = str(record.get(field) or "").strip()
            evidence.append({
                "evidence_id": f"{urn}:{source}:{field}",
                "urn": urn,
                "source": source,
                "row_number": row_number,
                "field": field,
                "observed_value": value or None,
                "availability": "available" if value else "unavailable_in_source_data",
            })
        for field in BATCH_ID_FIELDS:
            value = record.get(field)
            if value is not None and pd.notna(value) and str(value).strip():
                evidence.append({
                    "evidence_id": f"{urn}:{source}:{field}",
                    "urn": urn,
                    "source": source,
                    "row_number": row_number,
                    "field": field,
                    "observed_value": str(value).strip(),
                })

    for field in ("amount", "fee", "timestamp"):
        samples = []
        for source, record in sources.items():
            if record is None:
                continue
            value = record.get(field)
            if value is None or pd.isna(value):
                continue
            if field == "timestamp":
                value = pd.Timestamp(value).isoformat()
            else:
                value = float(value)
            samples.append((source, value, record.get("row_number")))

        if not samples:
            continue
        reference_source, reference_value, _ = samples[0]
        for source, value, row_number in samples:
            item = {
                "evidence_id": f"{urn}:{source}:{field}",
                "urn": urn,
                "source": source,
                "row_number": row_number,
                "field": field,
                "observed_value": value,
            }
            if len(samples) > 1:
                item["reference_source"] = reference_source
                item["reference_value"] = reference_value
                if field == "timestamp":
                    item["variance_hours"] = round(
                        (pd.Timestamp(value) - pd.Timestamp(reference_value)).total_seconds() / 3600,
                        2,
                    )
                else:
                    item["variance"] = round(value - reference_value, 2)
            evidence.append(item)
    return evidence


def parse_natural_language(text: str) -> dict:
    text = text.lower().strip()
    if not text:
        raise ValueError("Rule text cannot be empty")
    if len(text) > 500:
        raise ValueError("Rule text exceeds 500 characters")

    config = dict(DEFAULT_CONFIG)
    timing = re.search(r"(\d+(?:\.\d+)?)\s*(day|hour)", text)
    if timing:
        value = float(timing.group(1))
        config["timing_tolerance_hours"] = int(value * 24 if timing.group(2) == "day" else value)

    fee = re.search(r"(\d+(?:\.\d+)?)\s*%.*?(fee|processing|variance)", text)
    if not fee:
        fee = re.search(r"(fee|processing).*?(\d+(?:\.\d+)?)\s*%", text)
    if fee:
        values = re.findall(r"\d+(?:\.\d+)?", fee.group(0))
        if values:
            config["fee_variance_pct"] = float(values[0])

    amount = re.search(r"amount.{0,20}(\d+(?:\.\d+)?)", text)
    if amount:
        config["amount_tolerance"] = float(amount.group(1))

    if "all four" in text or "4-way" in text:
        config["require_all_four_sources"] = True

    return validate_config(config)

def validate_config(config: dict) -> dict:
    clean = dict(DEFAULT_CONFIG)
    clean.update(config or {})
    clean["amount_tolerance"] = min(max(float(clean["amount_tolerance"]), 0), MAX_GUARDS["amount_tolerance"])
    clean["fee_variance_pct"] = min(max(float(clean["fee_variance_pct"]), 0), MAX_GUARDS["fee_variance_pct"])
    clean["timing_tolerance_hours"] = int(min(max(int(clean["timing_tolerance_hours"]), 0), MAX_GUARDS["timing_tolerance_hours"]))
    clean["require_all_four_sources"] = bool(clean["require_all_four_sources"])
    clean["key_fields"] = [x for x in clean["key_fields"] if x in ("urn", "description")][:2] or ["urn"]
    return clean

def reconcile(feeds: dict[str, pd.DataFrame], config: dict) -> list[dict]:
    config = validate_config(config)
    urns = set()
    for df in feeds.values():
        urns.update(str(x).strip() for x in df["urn"].dropna() if str(x).strip())

    results = []
    for urn in sorted(urns):
        sources = {}
        reasons = []
        variance = {}
        for source_name, df in feeds.items():
            rows = df[df["urn"] == urn]
            sources[source_name] = None if rows.empty else rows.iloc[0].to_dict()

        present = [name for name, record in sources.items() if record is not None]
        missing = [name for name, record in sources.items() if record is None]
        if missing:
            reasons.append("Missing source: " + ", ".join(missing))

        missing_amount = [
            name for name, record in sources.items()
            if record is not None and pd.isna(record.get("amount"))
        ]
        if missing_amount:
            reasons.append("Missing amount: " + ", ".join(missing_amount))

        amounts = [
            float(record["amount"])
            for record in sources.values()
            if record is not None and not pd.isna(record.get("amount"))
        ]
        if len(amounts) > 1:
            max_amount_diff = max(amounts) - min(amounts)
            variance["amount_max_diff"] = round(max_amount_diff, 2)
            if max_amount_diff > config["amount_tolerance"]:
                reasons.append("Amount variance exceeds tolerance")

        fees = [
            float(r["fee"])
            for r in sources.values()
            if r is not None and r.get("fee") is not None and pd.notna(r["fee"])
        ]
        if len(fees) > 1:
            base_fee = max(fees)
            fee_diff_pct = 0 if base_fee == 0 else abs(base_fee - min(fees)) / abs(base_fee) * 100
            variance["fee_diff_pct"] = round(fee_diff_pct, 2)
            if fee_diff_pct > config["fee_variance_pct"]:
                reasons.append("Fee variance exceeds tolerance")

        timestamps = [r["timestamp"] for r in sources.values() if r is not None and pd.notna(r.get("timestamp"))]
        if len(timestamps) > 1:
            normalized = [pd.Timestamp(x) for x in timestamps]
            timing_hours = (max(normalized) - min(normalized)).total_seconds() / 3600
            variance["timing_hours"] = round(timing_hours, 2)
            if timing_hours > config["timing_tolerance_hours"]:
                reasons.append("Timing variance exceeds tolerance")

        if len(present) == 4 and not reasons:
            status = "Match"
        else:
            status = "Unmatch"
        if config["require_all_four_sources"] and len(present) != 4:
            status = "Unmatch"

        evidence = _build_evidence(urn, sources)
        for record in sources.values():
            if record:
                record.pop("timestamp", None)
        results.append({
            "urn": urn,
            "status": status,
            "reasons": reasons,
            "sources": sources,
            "variance": variance,
            "evidence": evidence,
        })
    return results
