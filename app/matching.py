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

        amounts = [float(r["amount"]) for r in sources.values() if r is not None]
        if amounts:
            base = amounts[0]
            max_amount_diff = max(abs(x - base) for x in amounts)
            variance["amount_max_diff"] = round(max_amount_diff, 2)
            if max_amount_diff > config["amount_tolerance"]:
                reasons.append("Amount variance exceeds tolerance")

        fees = [
            float(r["fee"])
            for r in sources.values()
            if r is not None and r.get("fee") is not None and pd.notna(r["fee"])
        ]
        if fees:
            base_fee = max(fees)
            fee_diff_pct = 0 if base_fee == 0 else abs(base_fee - min(fees)) / abs(base_fee) * 100
            variance["fee_diff_pct"] = round(fee_diff_pct, 2)
            if fee_diff_pct > config["fee_variance_pct"]:
                reasons.append("Fee variance exceeds tolerance")

        timestamps = [r["timestamp"] for r in sources.values() if r is not None and pd.notna(r.get("timestamp"))]
        if timestamps:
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

        for record in sources.values():
            if record:
                record.pop("timestamp", None)
        results.append({"urn": urn, "status": status, "reasons": reasons, "sources": sources, "variance": variance})
    return results
