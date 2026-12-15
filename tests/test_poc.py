import asyncio
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest
from app.ingestion import normalize, read_file, schema_discovery
from app.matching import parse_natural_language, reconcile
from app.agent import (
    batch_level_analysis,
    calculate_confidence,
    cluster_results,
    deterministic_analysis,
    investigate,
    parse_model_response,
)


def test_minor_unit_normalization():
    df = normalize(pd.DataFrame([{"urn":"123456789012","amount":12550,"fee":210,"timestamp":"2026-12-15 10:00:00"}]))
    assert df.iloc[0]["amount"] == 125.5
    assert df.iloc[0]["fee"] == 2.1


def test_reconcile_ignores_sources_without_fee_data():
    feeds = {
        "gateway": normalize(pd.DataFrame([{"urn":"123456789012","amount":125.5,"fee":2.1}])),
        "core": normalize(pd.DataFrame([{"urn":"123456789012","amount":12550,"fee":210}])),
        "gl": normalize(pd.DataFrame([{"urn":"123456789012","amount":125.5,"fee":2.08}])),
        "clearing": normalize(pd.DataFrame([{"urn":"123456789012","amount":125.5}])),
    }

    result = reconcile(feeds, {"fee_variance_pct":1.5})[0]

    assert result["status"] == "Match"
    assert result["variance"]["fee_diff_pct"] == 0.95
    assert result["sources"]["clearing"]["fee"] is None
    amount_evidence = next(item for item in result["evidence"] if item["source"] == "core" and item["field"] == "amount")
    assert amount_evidence["observed_value"] == 125.5
    assert amount_evidence["reference_source"] == "gateway"


def test_missing_amount_is_not_fabricated_as_zero():
    feeds = {
        "gateway": normalize(pd.DataFrame([{"urn":"123456789012","amount":100,"timestamp":"2026-12-15 10:00:00"}])),
        "core": normalize(pd.DataFrame([{"urn":"123456789012","amount":100,"timestamp":"2026-12-15 10:00:00"}])),
        "gl": normalize(pd.DataFrame([{"urn":"123456789012","amount":100,"timestamp":"2026-12-15 10:00:00"}])),
        "clearing": normalize(pd.DataFrame([{"urn":"123456789012","timestamp":"2026-12-15 10:00:00"}])),
    }

    result = reconcile(feeds, {})[0]

    assert "Missing amount: clearing" in result["reasons"]
    assert not any(item["source"] == "clearing" and item["field"] == "amount" for item in result["evidence"])


def test_cluster_uses_reported_discrepancy_not_present_variances():
    result = {
        "status": "Unmatch",
        "reasons": ["Missing source: gateway, core, clearing"],
        "sources": {"gl": {"channel": ""}},
        "variance": {"amount_max_diff": 0, "fee_diff_pct": 0, "timing_hours": 0},
    }

    clusters = cluster_results([result])

    assert next(iter(clusters)).startswith("missing_source|")


def test_cluster_groups_same_missing_feed_across_channels():
    rows = [
        {
            "status": "Unmatch",
            "reasons": ["Missing source: gl"],
            "sources": {"gateway": {"channel": "POS"}},
            "variance": {},
        },
        {
            "status": "Unmatch",
            "reasons": ["Missing source: gl"],
            "sources": {"gateway": {"channel": "Mobile"}},
            "variance": {},
        },
    ]

    clusters = cluster_results(rows)
    key, grouped_rows = next(iter(clusters.items()))

    assert key.startswith("missing_source|Mobile, POS|")
    assert len(grouped_rows) == 2


def test_unknown_channel_is_flagged_instead_of_inferred():
    feeds = {
        "gateway": normalize(pd.DataFrame(columns=["urn", "amount", "timestamp"])),
        "core": normalize(pd.DataFrame(columns=["urn", "amount", "timestamp"])),
        "gl": normalize(pd.DataFrame([{
            "urn": "123456789012",
            "amount": 100,
            "timestamp": "2026-12-15 10:00:00",
        }])),
        "clearing": normalize(pd.DataFrame(columns=["urn", "amount", "timestamp"])),
    }

    row = reconcile(feeds, {})[0]
    key, rows = next(iter(cluster_results([row]).items()))
    finding = deterministic_analysis(key, rows, {
        "amount_tolerance": 0.01,
        "fee_variance_pct": 1.5,
        "timing_tolerance_hours": 24,
    })

    assert "|Unknown|" in key
    assert row["variance"] == {}
    assert finding["channel_availability"] == "unavailable_in_source_data"
    assert any("channel is unavailable" in fact["statement"] for fact in finding["facts"])


def test_model_response_cannot_cite_unprovided_evidence():
    response = json.dumps({
        "fact_refs": ["F001"],
        "root_cause_hypothesis": "Possible batch omission",
        "evidence_refs": ["invented-evidence"],
        "recommended_actions": ["Check batch logs"],
        "verification_steps": ["Compare ingestion acknowledgements"],
    })

    with pytest.raises(ValueError, match="investigation schema"):
        parse_model_response(response, {"E001"}, {"F001"})


def test_sample_feeds_demonstrate_grouped_missing_gl_exceptions():
    data_dir = Path(__file__).resolve().parents[1] / "data"
    feeds = {
        name: normalize(read_file(f"{name}.csv", (data_dir / f"{name}.csv").read_bytes()))
        for name in ("gateway", "core", "gl", "clearing")
    }

    results = reconcile(feeds, {"amount_tolerance": 0.01, "fee_variance_pct": 1.5, "timing_tolerance_hours": 24})
    clusters = cluster_results(results)
    missing_gl = next(rows for key, rows in clusters.items() if key.endswith("Missing source: gl") and "POS" in key)

    assert len(results) == 8
    assert {row["urn"] for row in missing_gl} == {
        "100000000004",
        "100000000007",
        "100000000008",
    }
    batch = batch_level_analysis(missing_gl, "missing_source")
    assert batch["batch_identifier_coverage"] == 0
    assert "cannot establish whether this is one upstream batch failure" in batch["assessment"]
    assert batch["processing_window"] is not None
    assert all(row["evidence"] for row in missing_gl)


def test_investigation_reports_deterministic_mode_without_api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    finding = asyncio.run(investigate({"amount|POS|test": []}))[0]

    assert finding["analysis_mode"] == "deterministic"
    assert finding["llm_status"] == "No API key configured"
    assert finding["model"] is None


def test_investigation_reports_model_api_mode_on_success(monkeypatch):
    requests = []
    sample_row = {
        "urn": "123456789012",
        "status": "Unmatch",
        "reasons": ["Amount variance exceeds tolerance"],
        "sources": {"gateway": {"channel": "POS"}, "core": {"channel": "POS"}},
        "variance": {"amount_max_diff": 0.5},
        "evidence": [{
            "evidence_id": "123456789012:core:amount",
            "urn": "123456789012",
            "source": "core",
            "field": "amount",
            "observed_value": 100.5,
            "reference_source": "gateway",
            "reference_value": 100.0,
            "variance": 0.5,
        }],
    }

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "choices": [{
                    "message": {
                        "content": (
                            "```json\n"
                            '{"fact_refs":["F001"],'
                            '"root_cause_hypothesis":"Possible amount posting mismatch",'
                            '"evidence_refs":["123456789012:core:amount"],'
                            '"recommended_actions":["Compare source postings"],'
                            '"verification_steps":["Verify the original ledger entry"]}'
                            "\n```"
                        )
                    }
                }]
            }

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            requests.append(kwargs)
            return Response()

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    monkeypatch.setattr("app.agent.httpx.AsyncClient", lambda **kwargs: Client())

    finding = asyncio.run(investigate(
        {"amount|POS|test": [sample_row]},
        {"amount_tolerance": 0.01, "fee_variance_pct": 1.5, "timing_tolerance_hours": 24},
    ))[0]

    assert finding["analysis_mode"] == "model_api"
    assert finding["model"] == "test-model"
    model_output = json.loads(finding["llm_output"])
    assert model_output["root_cause_hypothesis"] == "Possible amount posting mismatch"
    assert model_output["facts"][0]["statement"] == (
        "URN 123456789012: observed amount variance is 0.5; configured tolerance is 0.01; it exceeds tolerance."
    )
    assert model_output["evidence"][0]["evidence_id"] == "123456789012:core:amount"
    assert model_output["requires_human_review"] is True
    assert model_output["confidence_score"] == finding["confidence_score"]
    prompt = requests[0]["json"]["messages"][0]["content"]
    assert "Compare measured variances with configured tolerances" in prompt
    assert '"timing_tolerance_hours": 24' in prompt


def test_deterministic_confidence_uses_completeness_and_agreement():
    rows = [{
        "urn": "123456789012",
        "reasons": ["Missing source: gl"],
        "sources": {
            "gateway": {"amount": 100, "timestamp": "t"},
            "core": {"amount": 100, "timestamp": "t"},
            "gl": None,
            "clearing": {"amount": 100, "timestamp": "t"},
        },
        "variance": {"amount_max_diff": 0, "timing_hours": 0},
        "evidence": [
        {
            "evidence_id": "a",
            "source": name,
            "field": field,
            "observed_value": "2026-12-15T10:00:00+00:00" if field == "timestamp" else 100,
        }
            for name in ("gateway", "core", "clearing")
            for field in ("amount", "timestamp")
        ],
    }]

    finding = deterministic_analysis(
        "missing_source|POS|Missing source: gl",
        rows,
        {"amount_tolerance": 0.01, "fee_variance_pct": 1.5, "timing_tolerance_hours": 24},
    )

    assert finding["confidence"] == "medium"
    assert finding["confidence_basis"]["source_coverage"] == 0.75
    assert finding["confidence_basis"]["batch_identifier_coverage"] == 0


def test_source_disagreement_reduces_evidence_confidence():
    row = {
        "urn": "123456789012",
        "reasons": ["Amount variance exceeds tolerance", "Timing variance exceeds tolerance"],
        "sources": {name: {"channel": "POS"} for name in ("gateway", "core", "gl", "clearing")},
        "variance": {"amount_max_diff": 0.5, "timing_hours": 24.5},
        "evidence": [
            {"source": name, "field": field, "observed_value": "value"}
            for name in ("gateway", "core", "gl", "clearing")
            for field in ("amount", "timestamp")
        ],
    }
    config = {"amount_tolerance": 0.01, "fee_variance_pct": 1.5, "timing_tolerance_hours": 24}

    confidence = calculate_confidence([row], "amount", config, None)

    assert confidence["confidence_basis"]["within_tolerance_source_agreement"] == 0
    assert confidence["confidence_score"] == 0.6
    assert confidence["confidence"] == "medium"


def test_investigation_reports_http_status_on_model_failure(monkeypatch):
    import httpx

    class Response:
        def raise_for_status(self):
            request = httpx.Request("POST", "https://example.test/chat/completions")
            response = httpx.Response(
                404,
                request=request,
                json={"error": {"code": "model_not_found"}},
            )
            raise httpx.HTTPStatusError("Not found", request=request, response=response)

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return Response()

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr("app.agent.httpx.AsyncClient", lambda **kwargs: Client())

    finding = asyncio.run(investigate({"amount|POS|test": []}))[0]

    assert finding["analysis_mode"] == "deterministic_fallback"
    assert finding["llm_status"] == (
        "fallback_used: HTTP 404 (endpoint or model not found; provider code model_not_found)"
    )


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
