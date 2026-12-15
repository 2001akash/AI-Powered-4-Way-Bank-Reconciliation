import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from app.ingestion import normalize, schema_discovery
from app.matching import parse_natural_language, reconcile


def test_minor_unit_normalization():
    df = normalize(pd.DataFrame([{"urn":"123456789012","amount":12550,"timestamp":"2026-12-15 10:00:00"}]))
    assert df.iloc[0]["amount"] == 125.5


def test_natural_language_guardrails():
    cfg = parse_natural_language("Allow a 2 day timing difference and 1.5% fee variance")
    assert cfg["timing_tolerance_hours"] == 48
    assert cfg["fee_variance_pct"] == 1.5


def test_reconcile_missing_source_and_match():
    feeds = {
        "gateway": normalize(pd.DataFrame([{"urn":"123456789012","amount":100,"timestamp":"2026-12-15 10:00:00"}])),
        "core": normalize(pd.DataFrame([{"urn":"123456789012","amount":100,"timestamp":"2026-12-15 10:00:00"}])),
        "gl": normalize(pd.DataFrame([{"urn":"123456789012","amount":100,"timestamp":"2026-12-15 10:00:00"}])),
        "clearing": normalize(pd.DataFrame([{"urn":"123456789012","amount":100,"timestamp":"2026-12-15 10:00:00"}])),
    }
    results = reconcile(feeds, {"timing_tolerance_hours":24,"amount_tolerance":.01,"fee_variance_pct":1.5})
    assert results[0]["status"] == "Match"


def test_schema_discovery():
    df = normalize(pd.DataFrame([{"description":"URN 123456789012","amount":"10.50"}]))
    discovery = schema_discovery(df)
    assert discovery["row_count"] == 1
