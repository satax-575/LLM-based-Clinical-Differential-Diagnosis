"""
tests/test_api.py

API & cloud-client tests using mocked pipeline state (no real HTTP/Redis calls).
Also tests Settings production safety gates, CloudLLMClient failover/streaming parsing,
and LLMClinicalNER validation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _mock_generator(mode: str = "cot"):
    gen = MagicMock()
    gen.mode = mode
    gen.provider = "mock"
    gen.model_id = "mock"
    gen.reasoner = MagicMock()
    gen.reasoner.parse_response.return_value = {
        "differential_diagnoses": [
            {
                "rank": 1,
                "diagnosis": "STEMI",
                "icd10": "I21.9",
                "likelihood": "high",
                "supporting_features": ["chest pain", "ST elevation"],
                "against_features": [],
                "next_steps": "ECG and Troponin",
            }
        ],
        "reasoning_steps": ["Step 1: Identified key symptoms."],
        "reasoning_summary": "High suspicion for STEMI.",
        "parse_success": True,
    }
    sample_result = {
        "case_id": "test_case_001",
        "mode": mode,
        "use_rag": False,
        "differential_diagnoses": gen.reasoner.parse_response.return_value["differential_diagnoses"],
        "reasoning_steps": ["Step 1: Identified key symptoms."],
        "reasoning_summary": "High suspicion for STEMI.",
        "parse_success": True,
        "generation_time_s": 0.05,
        "raw_response": "Step 1: Identified key symptoms.",
        "provider": "mock",
        "model_id": "mock",
    }
    gen.generate.return_value = sample_result
    gen.agenerate = AsyncMock(return_value=sample_result)

    async def _fake_stream(
        clinical_text,
        structured_entities=None,
        rag_context=None,
        demographics=None,
        chief_complaint=None,
    ):
        for chunk in ["Step 1: ", "STEMI"]:
            yield chunk

    gen.generate_stream = _fake_stream
    return gen


def _mock_cache():
    cache = MagicMock()
    cache.is_connected = True
    cache.get = AsyncMock(return_value=None)
    cache.set = AsyncMock(return_value=True)
    cache.flush = AsyncMock(return_value=0)
    cache.get_metrics.return_value = {"hits": 2, "misses": 8, "hit_rate": 0.2}
    return cache


def _make_mock_state(generator=None, cache=None):
    return {
        "settings": MagicMock(),
        "config": MagicMock(),
        "normalizer": MagicMock(normalize=lambda text: text),
        "llm_client": MagicMock(is_configured=True, primary_provider="mock", primary_model="mock"),
        "ner": MagicMock(extract_grouped=lambda text: {}),
        "indexer": MagicMock(ntotal=10),
        "retriever": MagicMock(retrieve=lambda **kw: ([], "")),
        "generator": generator or _mock_generator(),
        "cache": cache if cache is not None else _mock_cache(),
        "model_loaded": True,
        "start_time": 0.0,
    }


def _find_auth_middleware(app):
    from src.api.auth import APIKeyMiddleware
    current = app.middleware_stack
    while current is not None:
        if isinstance(current, APIKeyMiddleware):
            return current
        current = getattr(current, "app", None)
    return None


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from src.api.main import app

    return TestClient(app, raise_server_exceptions=True)


# ── Endpoint Tests (TestClient — run locally outside restricted sandboxes) ───

class TestHealthEndpoints:
    def test_liveness_and_readiness(self, client):
        mock_state = _make_mock_state()
        with patch("src.api.main._pipeline_state", mock_state):
            assert client.get("/health/live").status_code == 200
            assert client.get("/health/ready").status_code == 200
            resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["provider"] == "mock"
        assert data["kb_index_loaded"] is True
        assert data["kb_disease_count"] == 10


class TestDiagnoseEndpoints:
    SAMPLE_PAYLOAD = {
        "clinical_text": "58-year-old male with crushing substernal chest pain.",
        "mode": "cot",
        "use_rag": False,
        "use_ner": False,
        "top_k": 5,
    }

    def test_diagnose_happy_path_and_disclaimer(self, client):
        mock_state = _make_mock_state()
        with patch("src.api.main._pipeline_state", mock_state):
            resp = client.post("/diagnose", json=self.SAMPLE_PAYLOAD)
        assert resp.status_code == 200
        data = resp.json()
        assert data["parse_success"] is True
        assert data["differential_diagnoses"][0]["icd10"] == "I21.9"
        assert "NOT a medical diagnosis" in data["disclaimer"]
        assert resp.headers.get("cache-control") == "no-store"
        assert resp.headers.get("x-content-type-options") == "nosniff"

    def test_batch_error_isolation(self, client):
        gen = _mock_generator()
        ok = gen.agenerate.return_value
        gen.agenerate = AsyncMock(side_effect=[ok, RuntimeError("boom")])
        mock_state = _make_mock_state(generator=gen)
        payload = {
            "cases": [
                {**self.SAMPLE_PAYLOAD, "case_id": "ok_case"},
                {**self.SAMPLE_PAYLOAD, "case_id": "bad_case"},
            ]
        }
        with patch("src.api.main._pipeline_state", mock_state):
            resp = client.post("/diagnose/batch", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_cases"] == 2
        assert data["successful_cases"] == 1
        assert data["results"][1]["parse_success"] is False

    def test_stream_diagnosis_sse(self, client):
        mock_state = _make_mock_state()
        with patch("src.api.main._pipeline_state", mock_state):
            resp = client.post("/diagnose/stream", json=self.SAMPLE_PAYLOAD)
        assert resp.status_code == 200
        events = [
            json.loads(line.removeprefix("data: "))
            for line in resp.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[0]["event"] == "start"
        assert "token" in [e["event"] for e in events]
        assert events[-1]["event"] == "complete"


class TestAuthAndValidation:
    def test_auth_enforced_when_api_key_set(self, client):
        from src.api.main import app

        mock_state = _make_mock_state()
        _ = client.get("/health")
        mw = _find_auth_middleware(app)
        assert mw is not None
        with patch.object(mw, "api_key", "secret123"), patch(
            "src.api.main._pipeline_state", mock_state
        ):
            r_unauth = client.post("/diagnose", json={"clinical_text": "chest pain"})
            r_auth = client.post(
                "/diagnose",
                json={"clinical_text": "chest pain"},
                headers={"X-API-Key": "secret123"},
            )
        assert r_unauth.status_code == 401
        assert r_auth.status_code == 200

    def test_input_validation_rejects_bad_payloads(self, client):
        mock_state = _make_mock_state()
        with patch("src.api.main._pipeline_state", mock_state):
            assert client.post("/diagnose", json={"mode": "cot"}).status_code == 422
            assert client.post("/diagnose", json={"clinical_text": ""}).status_code == 422
            assert client.post("/diagnose", json={"clinical_text": "   "}).status_code == 422
            assert client.post("/diagnose", json={"clinical_text": "a" * 20001}).status_code == 422

    def test_metrics_public_flag_enforced(self, client):
        from src.api.main import app

        mock_state = _make_mock_state()
        _ = client.get("/health")
        mw = _find_auth_middleware(app)
        assert mw is not None
        with patch.object(mw, "api_key", "secret123"), patch.object(
            mw, "metrics_public", False
        ), patch("src.api.main._pipeline_state", mock_state):
            assert client.get("/metrics").status_code == 401
            assert client.get("/metrics/prometheus").status_code == 401
            assert client.get("/metrics", headers={"X-API-Key": "secret123"}).status_code == 200

    def test_use_ner_false_skips_ner_call(self, client):
        mock_state = _make_mock_state()
        mock_ner = MagicMock()
        mock_ner.aextract_grouped = AsyncMock(return_value={})
        mock_state["ner"] = mock_ner
        with patch("src.api.main._pipeline_state", mock_state):
            resp = client.post(
                "/diagnose",
                json={"clinical_text": "chest pain", "use_ner": False, "use_rag": False},
            )
        assert resp.status_code == 200
        mock_ner.aextract_grouped.assert_not_called()

    def test_all_providers_error_returns_502_and_429_cleanly(self, client):
        from src.llm.client import LLMError, LLMRateLimitError

        gen_429 = _mock_generator()
        gen_429.agenerate = AsyncMock(side_effect=LLMRateLimitError("all limited"))
        with patch("src.api.main._pipeline_state", _make_mock_state(generator=gen_429)):
            assert client.post("/diagnose", json={"clinical_text": "chest pain"}).status_code == 429

        gen_502 = _mock_generator()
        gen_502.agenerate = AsyncMock(side_effect=LLMError("all down"))
        with patch("src.api.main._pipeline_state", _make_mock_state(generator=gen_502)):
            assert client.post("/diagnose", json={"clinical_text": "chest pain"}).status_code == 502

    def test_unicode_clinical_text_accepted_and_metrics_no_hardcoded_latencies(self, client):
        mock_state = _make_mock_state()
        with patch("src.api.main._pipeline_state", mock_state):
            r = client.post(
                "/diagnose",
                json={"clinical_text": "Temp 38.6°C, ST elevation ≥1mm, D-dimer 14500 μg/L.", "use_ner": False},
            )
            assert r.status_code == 200
            m = client.get("/metrics").json()
            assert not (
                m["p50_latency_ms"] == 120.0
                and m["p95_latency_ms"] == 450.0
                and m["p99_latency_ms"] == 850.0
            )


# ── Pure Unit Tests (no TestClient socketpair needed) ────────────────────────

class TestSettingsAndCloudClient:
    def test_prod_validation_fails_fast_without_secrets(self):
        from src.utils.settings import Settings

        s = Settings(env="prod", api_key="", groq_api_key="", openrouter_api_key="", llm_api_key="")
        with pytest.raises(RuntimeError, match="API_KEY"):
            s.validate_for_startup()

        s_wildcard = Settings(env="prod", api_key="k", cors_origins="*", groq_api_key="gsk_test")
        with pytest.raises(RuntimeError, match="wildcard"):
            s_wildcard.validate_for_startup()

        s_mock = Settings(env="prod", api_key="k", llm_provider="mock")
        with pytest.raises(RuntimeError, match="mock"):
            s_mock.validate_for_startup()

    def test_placeholder_keys_treated_as_empty(self):
        from src.utils.settings import Settings

        s = Settings(groq_api_key="gsk_your_groq_key_here", openrouter_api_key="sk-or-v1-your_openrouter_key_here")
        assert s.groq_api_key == ""
        assert s.openrouter_api_key == ""

    def test_cloud_client_three_way_failover_groq_gemini_openrouter(self):
        from src.llm.client import CloudLLMClient, build_providers_from_settings
        from src.utils.settings import Settings

        s = Settings(
            llm_provider="auto",
            groq_api_key="gsk_fake",
            gemini_api_key="AIza_fake",
            openrouter_api_key="sk-or-fake",
        )
        providers = build_providers_from_settings(s)
        assert [p.name for p in providers] == ["groq", "gemini", "openrouter"]

        client = CloudLLMClient(providers=providers, max_retries=0)
        fake_sync = MagicMock()
        fake_sync.is_closed = False
        fake_sync.post.side_effect = [
            httpx.Response(429, headers={"retry-after": "0"}),
            httpx.Response(503),
            httpx.Response(200, json={"choices": [{"message": {"content": "ok-from-openrouter"}}]}),
        ]
        client._sync_client = fake_sync

        assert client.chat([{"role": "user", "content": "hi"}]) == "ok-from-openrouter"
        assert client.last_provider == "openrouter"
        assert client.last_model == "m2" or client.last_model == providers[2].model
        assert fake_sync.post.call_count == 3

    def test_cloud_client_json_mode_fallback_on_400(self):
        from src.llm.client import CloudLLMClient, ProviderConfig

        p1 = ProviderConfig(name="groq", base_url="https://groq.test/v1", api_key="k1", model="m1")
        client = CloudLLMClient(providers=[p1], max_retries=1)

        fake_resp_400 = httpx.Response(400, json={"error": "response_format unsupported"})
        fake_resp_200 = httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"entities": []}'}}]},
        )
        fake_sync = MagicMock()
        fake_sync.is_closed = False
        fake_sync.post.side_effect = [fake_resp_400, fake_resp_200]
        client._sync_client = fake_sync

        out = client.chat([{"role": "user", "content": "hi"}], json_mode=True)
        assert out == '{"entities": []}'
        assert fake_sync.post.call_count == 2

    def test_sse_delta_parser(self):
        from src.llm.client import CloudLLMClient

        assert CloudLLMClient._parse_sse_delta('data: {"choices":[{"delta":{"content":"Hi"}}]}') == "Hi"
        assert CloudLLMClient._parse_sse_delta("data: [DONE]") is None
        assert CloudLLMClient._parse_sse_delta("data: {broken") is None
        assert CloudLLMClient._parse_sse_delta("") is None

    def test_cache_degrades_gracefully(self):
        from src.api.cache import ResponseCache

        def _run(coro):
            try:
                coro.send(None)
            except StopIteration as stop:
                return stop.value
            raise AssertionError("Unexpected yield")

        class _FailingRedis:
            async def get(self, *a): raise ConnectionError("down")
            async def setex(self, *a): raise ConnectionError("down")
            async def keys(self, *a): raise ConnectionError("down")

        cache = ResponseCache("redis://localhost:6379")
        cache._client = _FailingRedis()
        assert _run(cache.get("x", "cot", False, 5)) is None
        assert _run(cache.set("x", "cot", False, 5, {})) is False
        assert _run(cache.flush()) == 0
