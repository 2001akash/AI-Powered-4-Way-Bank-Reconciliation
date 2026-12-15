import asyncio
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from app.ingestion import normalize, read_file, schema_discovery
from app.matching import parse_natural_language, reconcile
from app.agent import cluster_results, investigate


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
    assert {row["urn"] for row in missing_gl} == {"100000000007", "100000000008"}


def test_investigation_reports_deterministic_mode_without_api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    finding = asyncio.run(investigate({"amount|POS|test": []}))[0]

    assert finding["analysis_mode"] == "deterministic"
    assert finding["llm_status"] == "No API key configured"
    assert finding["model"] is None


def test_investigation_reports_model_api_mode_on_success(monkeypatch):
    requests = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "choices": [{
                    "message": {
                        "content": (
                            "```json\n"
                            '{"root_cause_hypothesis":"Possible settlement cutoff mismatch",'
                            '"evidence":["URN 123: timing is 24.5 hours; limit is 24 hours"],'
                            '"recommended_actions":["Verify settlement cutoff"],'
                            '"confidence":"medium","requires_human_review":true}'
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
        {"amount|POS|test": []},
        {"amount_tolerance": 0.01, "fee_variance_pct": 1.5, "timing_tolerance_hours": 24},
    ))[0]

    assert finding["analysis_mode"] == "model_api"
    assert finding["model"] == "test-model"
    model_output = json.loads(finding["llm_output"])
    assert model_output["root_cause_hypothesis"] == "Possible settlement cutoff mismatch"
    assert model_output["requires_human_review"] is True
    prompt = requests[0]["json"]["messages"][0]["content"]
    assert "Compare every observed variance with its configured tolerance" in prompt
    assert '"timing_tolerance_hours": 24' in prompt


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
