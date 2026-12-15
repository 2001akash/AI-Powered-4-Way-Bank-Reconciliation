import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest
from app.ingestion import normalize, read_file, schema_discovery
from app.matching import parse_natural_language, reconcile
from app.agent import (
    MAX_CONCURRENT_MODEL_REQUESTS,
    _investigation_cache_key,
    _post_with_rate_limit_retries,
    _retry_delay,
    batch_level_analysis,
    calculate_confidence,
    cluster_results,
    deterministic_analysis,
    get_model_metrics,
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
        "root_cause_evidence_refs": ["invented-evidence"],
        "recommended_actions": [{
            "action": "Check batch logs",
            "evidence_refs": ["E001"],
        }],
        "verification_steps": [{
            "step": "Compare ingestion acknowledgements",
            "evidence_refs": ["E001"],
        }],
    })

    with pytest.raises(ValueError, match="investigation schema"):
        parse_model_response(response, {"E001"}, {"F001"})


def test_model_response_rejects_unverified_timestamp_literals():
    response = json.dumps({
        "fact_refs": ["F001"],
        "root_cause_hypothesis": "Possible settlement timing mismatch",
        "root_cause_evidence_refs": ["E001"],
        "recommended_actions": [{
            "action": "Inspect the posting",
            "evidence_refs": ["E001"],
        }],
        "verification_steps": [{
            "step": "Verify the 2026-12-20T00:00:00+00:00 posting",
            "evidence_refs": ["E001"],
        }],
    })

    with pytest.raises(ValueError, match="investigation schema"):
        parse_model_response(response, {"E001"}, {"F001"})


def test_each_model_claim_requires_valid_evidence_references():
    response = json.dumps({
        "fact_refs": ["F001"],
        "root_cause_hypothesis": "Possible batch omission",
        "root_cause_evidence_refs": ["E001"],
        "recommended_actions": [{
            "action": "Check the upstream batch",
            "evidence_refs": [],
        }],
        "verification_steps": [{
            "step": "Compare the feed acknowledgements",
            "evidence_refs": ["E001"],
        }],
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
    assert len(batch["processing_window"]["transactions"]) == 3
    assert all(row["evidence"] for row in missing_gl)


def test_batch_analysis_separates_shared_from_independent_batches():
    def row(urn, batch_id):
        return {
            "urn": urn,
            "reasons": ["Missing source: gl"],
            "evidence": [{
            "urn": urn,
                "source": "gateway",
                "field": "batch_id",
                "observed_value": batch_id,
            }],
        }

    shared = batch_level_analysis([row("1", "batch-A"), row("2", "batch-A")], "missing_source")
    separate = batch_level_analysis([row("1", "batch-A"), row("2", "batch-B")], "missing_source")

    assert "same batch identifier" in shared["assessment"]
    assert "Different batch identifiers" in separate["assessment"]
    assert shared["ingestion_logs_available"] is False


def test_investigation_reports_deterministic_mode_without_api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    finding = asyncio.run(investigate({"amount|POS|test": []}))[0]

    assert finding["analysis_mode"] == "deterministic"
    assert finding["llm_status"] == "No API key configured"
    assert finding["model"] is None


def test_investigation_reports_model_api_mode_on_success(monkeypatch):
    requests = []
    metrics_before = get_model_metrics()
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
        headers = {
            "x-ratelimit-remaining-requests": "8",
            "x-ratelimit-reset-requests": "2s",
        }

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
                            '"root_cause_evidence_refs":["123456789012:core:amount"],'
                            '"recommended_actions":[{"action":"Compare source postings",'
                            '"evidence_refs":["123456789012:core:amount"]}],'
                            '"verification_steps":[{"step":"Verify the original ledger entry",'
                            '"evidence_refs":["123456789012:core:amount"]}]}'
                            "\n```"
                        )
                    }
                }],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 7,
                    "total_tokens": 19,
                },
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
    assert model_output["root_cause_evidence_refs"] == ["123456789012:core:amount"]
    assert model_output["recommended_actions"][0]["evidence_refs"] == [
        "123456789012:core:amount"
    ]
    assert model_output["verification_steps"][0]["evidence_refs"] == [
        "123456789012:core:amount"
    ]
    assert model_output["requires_human_review"] is True
    assert model_output["confidence_score"] == finding["confidence_score"]
    assert finding["provider_usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 7,
        "total_tokens": 19,
    }
    assert finding["provider_call_made"] is True
    assert finding["provider_rate_limits"]["x-ratelimit-remaining-requests"] == "8"
    metrics_after = get_model_metrics()
    assert metrics_after["successful_investigations"] == (
        metrics_before["successful_investigations"] + 1
    )
    assert metrics_after["total_tokens"] == metrics_before["total_tokens"] + 19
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

    assert finding["confidence"] == "low"
    assert finding["confidence_basis"]["source_coverage"] == 0.75
    assert finding["confidence_basis"]["channel_completeness"] == 0
    assert finding["confidence_basis"]["batch_identifier_coverage"] == 0
    assert finding["record_presence"] == {
        "123456789012": {"gateway": True, "core": True, "gl": False, "clearing": True}
    }
    assert finding["channel_completeness"] == {
        "123456789012": {"gateway": False, "core": False, "gl": False, "clearing": False}
    }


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
    assert confidence["confidence_score"] == 0.55
    assert confidence["confidence"] == "low"
    assert confidence["confidence_basis"]["cross_transaction_corroboration"] is False


def test_record_presence_is_separate_from_channel_completeness():
    row = {
        "urn": "123456789013",
        "reasons": ["Amount variance exceeds tolerance"],
        "sources": {
            "gateway": {"channel": "POS"},
            "core": {"channel": "POS"},
            "gl": {"amount": 46.25, "channel": pd.NA},
            "clearing": {"amount": 45.75, "channel": float("nan")},
        },
        "variance": {"amount_max_diff": 0.5},
        "evidence": [],
    }

    finding = deterministic_analysis(
        "amount|POS|Amount variance exceeds tolerance",
        [row],
        {"amount_tolerance": 0.01, "fee_variance_pct": 1.5, "timing_tolerance_hours": 24},
    )

    assert all(finding["record_presence"]["123456789013"].values())
    assert finding["channel_completeness"]["123456789013"] == {
        "gateway": True,
        "core": True,
        "gl": False,
        "clearing": False,
    }


def test_rate_limit_retry_honors_retry_after(monkeypatch):
    import httpx

    metrics_before = get_model_metrics()
    request = httpx.Request("POST", "https://example.test/chat/completions")
    responses = [
        httpx.Response(429, request=request, headers={"Retry-After": "4"}),
        httpx.Response(200, request=request, json={"ok": True}),
    ]
    sleeps = []

    class Client:
        async def post(self, *args, **kwargs):
            return responses.pop(0)

    async def record_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("app.agent.asyncio.sleep", record_sleep)
    response, retries = asyncio.run(_post_with_rate_limit_retries(
        Client(),
        "https://example.test/chat/completions",
        {},
        {},
    ))

    assert response.status_code == 200
    assert retries == 1
    assert sleeps == [4.0]
    metrics_after = get_model_metrics()
    assert metrics_after["request_attempts"] == metrics_before["request_attempts"] + 2
    assert metrics_after["rate_limit_responses"] == metrics_before["rate_limit_responses"] + 1
    assert metrics_after["rate_limit_retries"] == metrics_before["rate_limit_retries"] + 1


def test_retry_delay_uses_exponential_jitter_and_http_date(monkeypatch):
    monkeypatch.setattr("app.agent.random.random", lambda: 0.25)
    assert [_retry_delay(None, attempt) for attempt in range(3)] == [1.25, 2.25, 4.25]

    retry_time = datetime.now(timezone.utc) + timedelta(seconds=30)
    delay = _retry_delay(format_datetime(retry_time, usegmt=True), 0)
    assert 0 < delay <= 30


def test_provider_metrics_alert_on_high_rate_limit_ratio():
    from app import agent

    with agent._MODEL_METRICS_LOCK:
        previous_attempts = agent._MODEL_METRICS["request_attempts"]
        previous_rate_limits = agent._MODEL_METRICS["rate_limit_responses"]
        agent._MODEL_METRICS["request_attempts"] = 15
        agent._MODEL_METRICS["rate_limit_responses"] = 11
    try:
        metrics = get_model_metrics()
    finally:
        with agent._MODEL_METRICS_LOCK:
            agent._MODEL_METRICS["request_attempts"] = previous_attempts
            agent._MODEL_METRICS["rate_limit_responses"] = previous_rate_limits

    assert metrics["rate_limit_ratio"] == 0.733
    assert metrics["rate_limit_alert"] is True


def test_rate_limit_exhaustion_keeps_deterministic_fallback(monkeypatch):
    import httpx

    requests = []

    class Response:
        def raise_for_status(self):
            request = httpx.Request("POST", "https://example.test/chat/completions")
            response = httpx.Response(
                429,
                request=request,
                headers={"Retry-After": "0"},
                json={"error": {"code": "rate_limit_exceeded"}},
            )
            raise httpx.HTTPStatusError("Rate limited", request=request, response=response)

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            requests.append(kwargs)
            return Response()

    async def skip_sleep(_delay):
        pass

    monkeypatch.setenv("GROQ_API_KEY", "rate-limit-test-key")
    monkeypatch.setenv("GROQ_BASE_URL", "https://rate-limit-test.example")
    monkeypatch.setattr("app.agent.httpx.AsyncClient", lambda **kwargs: Client())
    monkeypatch.setattr("app.agent.asyncio.sleep", skip_sleep)

    cluster = {"amount|POS|rate-limit-test": []}
    finding = asyncio.run(investigate(cluster))[0]
    repeated_finding = asyncio.run(investigate(cluster))[0]

    assert finding["analysis_mode"] == "deterministic_fallback"
    assert finding["llm_retries"] == 3
    assert "HTTP 429" in finding["llm_status"]
    assert repeated_finding["analysis_mode"] == "deterministic_fallback"
    assert len(requests) == 8


def test_successful_investigation_is_cached_until_evidence_changes(monkeypatch):
    requests = []
    sample_row = {
        "urn": "998877665544",
        "status": "Unmatch",
        "reasons": ["Amount variance exceeds tolerance"],
        "sources": {"gateway": {"channel": "POS"}, "core": {"channel": "POS"}},
        "variance": {"amount_max_diff": 0.5},
        "evidence": [{
            "evidence_id": "998877665544:core:amount",
            "urn": "998877665544",
            "source": "core",
            "field": "amount",
            "observed_value": 100.5,
            "reference_source": "gateway",
            "reference_value": 100.0,
            "variance": 0.5,
        }],
    }

    class Response:
        def __init__(self, content):
            self.content = content
            self.headers = {}

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "choices": [{"message": {"content": self.content}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            }

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            requests.append(kwargs)
            prompt = kwargs["json"]["messages"][0]["content"]
            supplied = json.loads(prompt.split("Grounded investigation data:\n", 1)[1])
            content = json.dumps({
                "fact_refs": [supplied["facts"][0]["fact_id"]],
                "root_cause_hypothesis": "Possible amount posting mismatch",
                "root_cause_evidence_refs": [supplied["evidence"][0]["evidence_id"]],
                "recommended_actions": [{
                    "action": "Compare source postings",
                    "evidence_refs": [supplied["evidence"][0]["evidence_id"]],
                }],
                "verification_steps": [{
                    "step": "Verify the original ledger entry",
                    "evidence_refs": [supplied["evidence"][0]["evidence_id"]],
                }],
            })
            return Response(content)

    monkeypatch.setenv("GROQ_API_KEY", "cache-test-key")
    monkeypatch.setenv("GROQ_BASE_URL", "https://cache-test.example")
    monkeypatch.setenv("GROQ_MODEL", "cache-test-model")
    monkeypatch.setattr("app.agent.httpx.AsyncClient", lambda **kwargs: Client())

    first = asyncio.run(investigate({"amount|POS|cache-test": [sample_row]}))[0]
    cached = asyncio.run(investigate({"amount|POS|cache-test": [sample_row]}))[0]
    changed_row = {
        **sample_row,
        "evidence": [{**sample_row["evidence"][0], "observed_value": 101.5}],
    }
    changed = asyncio.run(investigate({"amount|POS|cache-test": [changed_row]}))[0]
    changed_rules = asyncio.run(investigate(
        {"amount|POS|cache-test": [sample_row]},
        {"amount_tolerance": 0.02},
    ))[0]
    monkeypatch.setenv("GROQ_MODEL", "cache-test-model-v2")
    changed_model = asyncio.run(investigate({"amount|POS|cache-test": [sample_row]}))[0]

    assert first["cache_hit"] is False
    assert cached["cache_hit"] is True
    assert cached["llm_output"] == first["llm_output"]
    assert changed["cache_hit"] is False
    assert changed_rules["cache_hit"] is False
    assert changed_model["cache_hit"] is False
    assert len(requests) == 4
    assert cached["provider_usage"] == {}
    assert cached["provider_call_made"] is False


def test_cache_key_includes_transaction_evidence_rules_and_prompt(monkeypatch):
    rows = [{"urn": "tx-1", "evidence": [{"evidence_id": "tx-1:core:amount", "observed_value": 1}]}]
    config = {"key_fields": ["urn"], "amount_tolerance": 0.01}
    analysis = {"cluster_key": "amount|POS|variance"}

    def key(rows=rows, config=config, prompt="prompt-v1", model="model-v1"):
        return _investigation_cache_key(
            "https://provider.test",
            model,
            "api-key",
            rows,
            config,
            prompt,
            analysis,
        )

    baseline = key()
    assert key(rows=[{"urn": "tx-2", "evidence": rows[0]["evidence"]}]) != baseline
    assert key(rows=[{"urn": "tx-1", "evidence": [{"evidence_id": "tx-1:core:amount", "observed_value": 2}]}]) != baseline
    assert key(config={**config, "amount_tolerance": 0.02}) != baseline
    assert key(prompt="prompt-v2") != baseline
    assert key(model="model-v2") != baseline
    monkeypatch.setattr("app.agent.INVESTIGATION_PROMPT_VERSION", "prompt-schema-v3")
    assert key() != baseline


def test_investigation_reports_http_status_on_model_failure(monkeypatch):
    import httpx

    requests = []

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
            requests.append(kwargs)
            return Response()

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr("app.agent.httpx.AsyncClient", lambda **kwargs: Client())

    finding = asyncio.run(investigate({"amount|POS|test": []}))[0]

    assert finding["analysis_mode"] == "deterministic_fallback"
    assert finding["llm_status"] == (
        "fallback_used: HTTP 404 (endpoint or model not found; provider code model_not_found)"
    )
    assert len(requests) == 1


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


def test_review_workflow_persists_state_and_audit_history(monkeypatch):
    import httpx

    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    from app.database import SessionLocal
    from app.main import app
    from app.models import Investigation, Run

    db = SessionLocal()
    run = Run(config={}, summary={})
    db.add(run)
    db.flush()
    investigation = Investigation(
        run_id=run.id,
        cluster_key="missing_source|POS|Missing source: gl",
        finding={},
    )
    db.add(investigation)
    db.commit()
    investigation_id = investigation.id
    db.close()

    async def perform_review():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            invalid_reviewer = await client.post(
                f"/api/investigations/{investigation_id}/review",
                json={
                    "action": "assign",
                    "actor": "kl;'",
                    "assignee": "Settlement Operations Analyst",
                    "reason": "Route to the ledger operations team",
                },
            )
            invalid_assignee = await client.post(
                f"/api/investigations/{investigation_id}/review",
                json={
                    "action": "assign",
                    "actor": "Finance Operations Analyst",
                    "assignee": "kl;'",
                    "reason": "Route to the ledger operations team",
                },
            )
            invalid_reason = await client.post(
                f"/api/investigations/{investigation_id}/review",
                json={
                    "action": "reject",
                    "actor": "Finance Operations Analyst",
                    "reason": "njkml;..",
                },
            )
            assigned = await client.post(
                f"/api/investigations/{investigation_id}/review",
                json={
                    "action": "assign",
                    "actor": "Finance Operations Analyst",
                    "assignee": "Settlement Operations Analyst",
                    "reason": "Route to the ledger operations team",
                },
            )
            approved = await client.post(
                f"/api/investigations/{investigation_id}/review",
                json={
                    "action": "approve",
                    "actor": "Finance Operations Analyst",
                    "reason": "Evidence reviewed",
                },
            )
            resolved = await client.post(
                f"/api/investigations/{investigation_id}/review",
                json={
                    "action": "resolve",
                    "actor": "Finance Operations Analyst",
                    "reason": "Source posting corrected",
                },
            )
            invalid_transition = await client.post(
                f"/api/investigations/{investigation_id}/review",
                json={
                    "action": "approve",
                    "actor": "Finance Operations Analyst",
                    "reason": "Attempt to approve a resolved issue",
                },
            )
            history = await client.get(
                f"/api/investigations/{investigation_id}/review"
            )
            return (
                invalid_reviewer,
                invalid_assignee,
                invalid_reason,
                assigned,
                approved,
                resolved,
                invalid_transition,
                history,
            )

    (
        invalid_reviewer,
        invalid_assignee,
        invalid_reason,
        assigned,
        approved,
        resolved,
        invalid_transition,
        history,
    ) = asyncio.run(perform_review())

    assert invalid_reviewer.status_code == 422
    assert invalid_assignee.status_code == 422
    assert invalid_reason.status_code == 422
    assert assigned.status_code == 200
    assert assigned.json()["status"] == "assigned"
    assert assigned.json()["assigned_to"] == "Settlement Operations Analyst"
    assert approved.json()["status"] == "approved"
    assert resolved.json()["status"] == "resolved"
    assert invalid_transition.status_code == 409
    history_data = history.json()
    assert history_data["status"] == "resolved"
    assert [event["action"] for event in history_data["audit_events"]] == [
        "assign",
        "approve",
        "resolve",
    ]
    assert [event["previous_status"] for event in history_data["audit_events"]] == [
        "pending_review",
        "assigned",
        "approved",
    ]
    assert history_data["updated_at"].endswith("+00:00")
    assert all(event["created_at"].endswith("+00:00") for event in history_data["audit_events"])


def test_concurrent_investigations_respect_provider_limit(monkeypatch):
    observed_active = 0
    active = 0

    class Response:
        headers = {}

        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": self.content}}]}

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            nonlocal active, observed_active
            active += 1
            observed_active = max(observed_active, active)
            try:
                await asyncio.sleep(0.01)
                prompt = kwargs["json"]["messages"][0]["content"]
                supplied = json.loads(prompt.split("Grounded investigation data:\n", 1)[1])
                evidence_id = supplied["evidence"][0]["evidence_id"]
                return Response(json.dumps({
                    "fact_refs": [supplied["facts"][0]["fact_id"]],
                    "root_cause_hypothesis": "Possible source posting mismatch",
                    "root_cause_evidence_refs": [evidence_id],
                    "recommended_actions": [{
                        "action": "Compare the source postings",
                        "evidence_refs": [evidence_id],
                    }],
                    "verification_steps": [{
                        "step": "Verify the referenced ledger entry",
                        "evidence_refs": [evidence_id],
                    }],
                }))
            finally:
                active -= 1

    monkeypatch.setenv("GROQ_API_KEY", "concurrency-test-key")
    monkeypatch.setenv("GROQ_BASE_URL", "https://concurrency-test.example")
    monkeypatch.setattr("app.agent.httpx.AsyncClient", lambda **kwargs: Client())
    clusters = {}
    for index in range(MAX_CONCURRENT_MODEL_REQUESTS + 2):
        urn = str(800000000000 + index)
        evidence_id = f"{urn}:core:amount"
        row = {
            "urn": urn,
            "reasons": ["Amount variance exceeds tolerance"],
            "sources": {"gateway": {"channel": "POS"}, "core": {"channel": "POS"}},
            "variance": {"amount_max_diff": 0.5},
            "evidence": [{
                "evidence_id": evidence_id,
                "urn": urn,
                "source": "core",
                "field": "amount",
                "observed_value": 100.5,
                "reference_source": "gateway",
                "reference_value": 100.0,
                "variance": 0.5,
            }],
        }
        clusters[f"amount|POS|concurrency-{index}"] = [row]

    async def investigate_concurrently():
        return await asyncio.gather(
            *(investigate({key: rows}) for key, rows in clusters.items())
        )

    findings = asyncio.run(investigate_concurrently())

    assert len(findings) == MAX_CONCURRENT_MODEL_REQUESTS + 2
    assert all(result[0]["analysis_mode"] == "model_api" for result in findings)
    assert observed_active == MAX_CONCURRENT_MODEL_REQUESTS
    assert get_model_metrics()["max_observed_concurrent_requests"] <= MAX_CONCURRENT_MODEL_REQUESTS
