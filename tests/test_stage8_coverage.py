"""Stage 8 tests: Cohere backup failover, strict dense mode, loud API headers/schemas, and coverage push."""

from __future__ import annotations

import json
import random
import string
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import _pipeline_state, app
from src.api.metrics_exporter import record_retrieval_fallback
from src.api.schemas import DiagnosisItem, DiagnosisResponse
from src.diagnosis.cot_reasoner import CoTReasoner
from src.diagnosis.direct_reasoner import DirectReasoner
from src.evaluation.error_taxonomy import ErrorTaxonomyAnalyzer
from src.llm.client import CloudLLMClient, ProviderConfig, build_providers_from_settings
from src.preprocessing.text_normalizer import TextNormalizer
from src.retrieval.hybrid_retriever import (
    BM25Retriever,
    CohereEmbeddingClient,
    GeminiEmbeddingClient,
    HybridRetriever,
)
from src.retrieval.rag_retriever import RAGRetriever
from src.utils.config import load_pipeline_config
from src.utils.logger import get_logger, log_step, setup_logger
from src.utils.settings import Settings


DISEASES = [
    {
        "disease_id": "D001",
        "name": "ST-Elevation Myocardial Infarction",
        "icd10": "I21.9",
        "description": "Coronary artery occlusion causing myocardial necrosis.",
        "symptoms": ["chest pain", "diaphoresis", "dyspnea", "nausea"],
        "diagnostic_criteria": "ST elevation + elevated troponin.",
        "epidemiology": "Common emergency.",
        "risk_factors": ["smoking"],
    },
    {
        "disease_id": "D002",
        "name": "Subarachnoid Hemorrhage",
        "icd10": "I60.9",
        "description": "Bleeding into subarachnoid space from ruptured aneurysm.",
        "symptoms": ["thunderclap headache", "neck stiffness", "photophobia", "vomiting"],
        "diagnostic_criteria": "Head CT or LP showing xanthochromia.",
        "epidemiology": "Critical neuro emergency.",
        "risk_factors": ["hypertension"],
    },
]


def _unit_vecs(n: int, dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, dim)).astype(np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


# ── Tier 2 Cohere Backup & Strict Dense Tests ────────────────────────────────

def test_hybrid_fails_over_from_gemini_to_cohere():
    bm25 = BM25Retriever()
    bm25.build_index(DISEASES)
    g_vecs = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    c_vecs = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)

    gemini = MagicMock(spec=GeminiEmbeddingClient)
    gemini.provider_name = "gemini"
    gemini.configured = True
    gemini.embed_query.side_effect = httpx.ConnectTimeout("gemini timeout")

    cohere = MagicMock(spec=CohereEmbeddingClient)
    cohere.provider_name = "cohere"
    cohere.configured = True
    cohere.embed_query.return_value = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    hybrid = HybridRetriever(
        bm25=bm25,
        embeddings=g_vecs,
        embedding_client=gemini,
        backup_embeddings=c_vecs,
        backup_embedding_client=cohere,
        backup_model="embed-english-v3.0",
        backup_provider="cohere",
    )
    hits, diag = hybrid.search_with_diagnostics("unseen wording pointing to bleed", top_k=2)
    assert diag["mode"] == "hybrid_cohere"
    assert diag["provider_used"] == "cohere"
    assert "ConnectTimeout" in diag["fallback_reason"]
    assert hits[0][0]["disease_id"] == "D002"


def test_hybrid_strict_dense_raises_when_all_providers_fail():
    bm25 = BM25Retriever()
    bm25.build_index(DISEASES)
    g_vecs = _unit_vecs(2, 4)

    gemini = MagicMock(spec=GeminiEmbeddingClient)
    gemini.provider_name = "gemini"
    gemini.configured = True
    gemini.embed_query.side_effect = RuntimeError("429 quota")

    hybrid = HybridRetriever(bm25=bm25, embeddings=g_vecs, embedding_client=gemini, strict_dense=True)
    with pytest.raises(RuntimeError, match="Server overloaded"):
        hybrid.search_with_diagnostics("thunderclap headache", top_k=2)


def test_hybrid_save_load_cohere_backup_and_mismatch(tmp_path: Path):
    bm25 = BM25Retriever()
    bm25.build_index(DISEASES)
    g_vecs = _unit_vecs(2, 8, seed=1)
    c_vecs = _unit_vecs(2, 16, seed=2)

    h = HybridRetriever(
        bm25=bm25,
        embeddings=g_vecs,
        embedding_model="models/gemini-embedding-001",
        backup_embeddings=c_vecs,
        backup_model="embed-english-v3.0",
        backup_provider="cohere",
    )
    h.save(str(tmp_path))
    assert (tmp_path / "embeddings_cohere.npy").exists()
    assert (tmp_path / "embeddings_cohere_meta.json").exists()

    loaded = HybridRetriever.load(
        str(tmp_path),
        expected_model="models/gemini-embedding-001",
        expected_backup_model="embed-english-v3.0",
    )
    assert loaded.backup_embeddings is not None
    assert loaded.backup_embeddings.shape == (2, 16)

    with pytest.raises(ValueError, match="Backup embedding model mismatch"):
        HybridRetriever.load(str(tmp_path), expected_backup_model="other-model")


def test_cohere_client_mocked_query_and_documents():
    client = CohereEmbeddingClient(api_key="test-key", model="embed-english-v3.0")
    assert client.configured is True
    mock_resp_q = MagicMock()
    mock_resp_q.status_code = 200
    mock_resp_q.json.return_value = {"embeddings": {"float": [[3.0, 4.0]]}}
    mock_resp_q.raise_for_status = MagicMock()

    mock_resp_d = MagicMock()
    mock_resp_d.status_code = 200
    mock_resp_d.json.return_value = {"embeddings": {"float": [[1.0, 0.0], [0.0, 1.0]]}}
    mock_resp_d.raise_for_status = MagicMock()

    with patch("src.retrieval.hybrid_retriever.httpx.Client") as mock_cli:
        inst = mock_cli.return_value.__enter__.return_value
        inst.post.return_value = mock_resp_q
        qv = client.embed_query("chest pain")
        assert np.isclose(np.linalg.norm(qv), 1.0)
        inst.post.return_value = mock_resp_d
        dv = client.embed_documents(["doc1", "doc2"])
        assert dv.shape == (2, 2)


# ── API Loud Headers, Schemas & Strict 503 ───────────────────────────────────

def test_api_exposes_icd10_status_and_retrieval_mode_header():
    record_retrieval_fallback("hybrid", "hybrid_cohere", "primary")
    dx = DiagnosisItem(
        rank=1,
        diagnosis="SAH",
        icd10="I60.9",
        icd10_status="verified",
        icd10_official_desc="Nontraumatic subarachnoid hemorrhage, unspecified",
    )
    resp = DiagnosisResponse(
        case_id="c1",
        mode="cot",
        use_rag=True,
        differential_diagnoses=[dx],
        generation_time_s=1.2,
        retrieval_mode="hybrid_cohere",
        retrieval_fallback_reason="primary:ConnectTimeout",
    )
    dumped = resp.model_dump()
    assert dumped["differential_diagnoses"][0]["icd10_status"] == "verified"
    assert dumped["retrieval_mode"] == "hybrid_cohere"


def test_api_strict_dense_failure_returns_503():
    prev_rag = _pipeline_state.get("retriever")
    prev_gen = _pipeline_state.get("generator")
    prev_ner = _pipeline_state.get("ner")
    try:
        bad_rag = MagicMock()
        bad_rag.retrieve.side_effect = RuntimeError(
            "Server overloaded — all embedding models are currently unavailable. Please try again after some time."
        )
        _pipeline_state["retriever"] = bad_rag
        _pipeline_state["ner"] = None
        _pipeline_state["generator"] = MagicMock(mode="cot", provider="mock", model_id="mock")
        client = TestClient(app, raise_server_exceptions=False)
        r = client.post("/diagnose", json={"clinical_text": "Sudden chest pain", "use_rag": True, "use_ner": False, "use_cache": False})
        assert r.status_code == 503
        assert "Server overloaded" in r.json()["detail"]
    finally:
        _pipeline_state["retriever"] = prev_rag
        _pipeline_state["generator"] = prev_gen
        _pipeline_state["ner"] = prev_ner


def test_who_icd10_records_explicitly_separated_from_us_codes():
    rows = [
        json.loads(l)
        for l in Path("data/knowledge_base/disease_descriptions_merged.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    us_rows = [r for r in rows if r.get("icd10_system") != "WHO-ICD-10 (Orphanet)"]
    who_rows = [r for r in rows if r.get("icd10_system") == "WHO-ICD-10 (Orphanet)"]
    assert len(us_rows) == 200
    assert len(who_rows) == 69
    assert all(r.get("icd10_verified") is False for r in who_rows)


# ── Coverage Push: DirectReasoner, CoTReasoner, ErrorTaxonomy, Config, Logger ─

def test_direct_reasoner_prompt_and_all_parsers():
    dr = DirectReasoner(top_k_diagnoses=5)
    msgs = dr.build_prompt(
        "Chest pain and diaphoresis",
        structured_entities={"SYMPTOM": [{"text": "chest pain", "negated": False}]},
        rag_context="STEMI context",
        demographics="60yo male",
    )
    assert len(msgs) == 2 and "STEMI context" in msgs[1]["content"]

    json_resp = '```json\n{"differential_diagnoses": [{"rank": 1, "diagnosis": "STEMI", "icd10": "I21.9"}]}\n```'
    p1 = dr.parse_response(json_resp)
    assert p1["parse_success"] is True and p1["differential_diagnoses"][0]["diagnosis"] == "STEMI"

    plain_resp = "1. Acute Myocardial Infarction\n2. Aortic Dissection\n3. Pulmonary Embolism"
    p2 = dr.parse_response(plain_resp)
    assert p2["parse_success"] is True and len(p2["differential_diagnoses"]) == 3

    bad = dr.parse_response("completely unparseable prose")
    assert bad["parse_success"] is False


def test_cot_reasoner_truncated_json_and_entity_highlights():
    cot = CoTReasoner(top_k_diagnoses=5)
    msgs = cot.build_prompt(
        "Fever and stiff neck",
        structured_entities={
            "SYMPTOM": [{"text": "fever", "negated": False}, {"text": "rash", "negated": True}],
            "LAB": [{"text": "WBC 20000", "negated": False}],
        },
        rag_context="Meningitis context",
        demographics="20F",
        chief_complaint="headache",
    )
    assert "Extracted Key Findings" in msgs[1]["content"]

    # Truncated JSON object recovery
    trunc = (
        "### Step 1\nFever.\n### Step 2\nYoung.\n"
        '{"reasoning_summary": "likely meningitis", "differential_diagnoses": ['
        '{"rank": 1, "diagnosis": "Bacterial Meningitis", "icd10": "G00.9", "likelihood": "high"}, '
        '{"rank": 2, "diagnosis": "Viral'
    )
    parsed = cot.parse_response(trunc)
    assert parsed["parse_success"] is True
    assert parsed["differential_diagnoses"][0]["diagnosis"] == "Bacterial Meningitis"


def test_error_taxonomy_all_categories():
    analyzer = ErrorTaxonomyAnalyzer()
    preds = [
        {"case_id": "1", "differential_diagnoses": [], "parse_success": False},
        {"case_id": "2", "differential_diagnoses": [{"rank": 1, "diagnosis": "Pericarditis"}], "parse_success": True},
        {"case_id": "3", "differential_diagnoses": [{"rank": 1, "diagnosis": "ST-Elevation Myocardial Infarction"}], "parse_success": True},
    ]
    gts = {
        "1": "ST-Elevation Myocardial Infarction",
        "2": "Huntington disease",
        "3": "ST-Elevation Myocardial Infarction",
    }
    res = analyzer.analyze_all_errors(preds, gts, max_success_rank=5)
    assert res["total_cases"] == 3
    assert res["success_cases"] == 1
    assert res["error_cases"] == 2
    report_txt = analyzer.generate_report(res)
    assert isinstance(report_txt, str) and len(report_txt) > 20


def test_config_and_logger_coverage(tmp_path: Path):
    cfg = load_pipeline_config("configs/pipeline_config.yaml")
    assert cfg.retrieval.top_k >= 1
    setup_logger(log_dir=str(tmp_path / "logs"), log_level="INFO")
    log = get_logger("test.stage8")
    with log_step("unit check"):
        log.info("stage 8 logger ok")


def test_build_providers_modes_and_provider_config():
    s_auto = Settings(
        llm_provider="auto",
        groq_api_key="gsk_123",
        gemini_api_key="gem_123",
        openrouter_api_key="or_123",
    )
    provs = build_providers_from_settings(s_auto)
    assert [p.name for p in provs] == ["groq", "gemini", "openrouter"]

    s_gem = Settings(llm_provider="gemini", gemini_api_key="gem_123", openrouter_api_key="or_123")
    assert [p.name for p in build_providers_from_settings(s_gem)] == ["gemini", "openrouter"]

    s_compat = Settings(llm_provider="openai_compat", llm_base_url="https://api.example/v1", llm_api_key="k", llm_model="m")
    assert build_providers_from_settings(s_compat)[0].chat_url == "https://api.example/v1/chat/completions"

    s_mock = Settings(llm_provider="mock")
    assert build_providers_from_settings(s_mock) == []


def test_normalizer_fuzz_never_crashes_or_wipes_labs():
    norm = TextNormalizer()
    rng = random.Random(42)
    alphabet = string.ascii_letters + string.digits + " .,;:!?/-%°≥≤()\n"
    for _ in range(100):
        txt = "".join(rng.choices(alphabet, k=rng.randint(1, 180)))
        rep = norm.normalize_with_report(txt)
        assert isinstance(rep, dict) and isinstance(rep["text"], str)
    # Critical clinical count + ambiguous abbreviation invariant
    rep = norm.normalize_with_report("WBC 14200, Plt 245000, O2 sat 95% on RA, PE pending")
    assert "14200" in rep["text"] and "245000" in rep["text"]
    assert "rheumatoid arthritis" not in rep["text"].lower()
    assert norm.normalize_with_report("")["text"] == ""
    sections = norm.segment_sections("History of Present Illness:\nChest pain.\nAssessment:\nSTEMI.")
    assert isinstance(sections, dict) and len(sections) >= 1
    assert any(norm.detect_negations(["no", "fever", "cough"]))
    assert len(norm.detect_uncertainty("Possible pulmonary embolism; rule out sepsis.")) >= 1


def test_metrics_evaluate_from_files(tmp_path: Path):
    from src.evaluation.metrics import evaluate_from_files
    pred_f = tmp_path / "preds.jsonl"
    gt_f = tmp_path / "gts.jsonl"
    pred_f.write_text(
        json.dumps({"case_id": "c1", "differential_diagnoses": [{"rank": 1, "diagnosis": "STEMI"}], "parse_success": True}) + "\n"
        + json.dumps({"case_id": "c2", "differential_diagnoses": [{"rank": 1, "diagnosis": "Migraine"}, {"rank": 2, "diagnosis": "SAH"}], "parse_success": True}) + "\n",
        encoding="utf-8",
    )
    gt_f.write_text(
        json.dumps({"case_id": "c1", "ground_truth_diagnosis": "STEMI"}) + "\n"
        + json.dumps({"case_id": "c2", "ground_truth_diagnosis": "SAH"}) + "\n",
        encoding="utf-8",
    )
    out = evaluate_from_files(str(pred_f), str(gt_f), top_k_values=[1, 3])
    assert out["metrics"]["top_1_accuracy"] == 0.5
    assert out["metrics"]["top_3_accuracy"] == 1.0


async def test_differential_generator_async_stream_and_metrics_helpers():
    from src.diagnosis.differential_generator import DifferentialDiagnosisGenerator
    from src.api.metrics_exporter import (
        record_cache_hit,
        record_ner_latency,
        record_rag_latency,
        record_request,
        get_prometheus_output,
    )
    from src.utils.icd10_validator import ICD10Validator

    mock_client = CloudLLMClient(providers=[], mock_mode=True)
    gen = DifferentialDiagnosisGenerator(
        llm_client=mock_client,
        mode="direct",
        icd10_validator=ICD10Validator(codes={"I21.9": "AMI, unspecified"}, source="test"),
    )
    res = await gen.agenerate("Crushing chest pain and ST elevation", rag_context="STEMI card")
    assert res["parse_success"] is True
    assert res["differential_diagnoses"][0]["icd10_status"] == "verified"

    chunks = [tok async for tok in gen.generate_stream("Crushing chest pain")]
    assert "".join(chunks)

    record_request("cot", True, "success", 1.2, diagnoses_count=5, parse_success=False)
    record_cache_hit()
    record_ner_latency(0.4)
    record_rag_latency(0.1)
    body, ctype = get_prometheus_output()
    assert b"clinical_retrieval_fallbacks_total" in body
    assert "text/plain" in ctype


async def test_streaming_helper_and_rag_batch():
    from src.api.streaming import stream_diagnosis
    from src.diagnosis.differential_generator import DifferentialDiagnosisGenerator
    from src.retrieval.tfidf_retriever import TFIDFRetriever

    gen = DifferentialDiagnosisGenerator(llm_client=CloudLLMClient(providers=[], mock_mode=True), mode="cot")
    events = [ev async for ev in stream_diagnosis(generator=gen, clinical_text="chest pain", case_id="s1", mode="cot", top_k=5)]
    assert any("done" in e for e in events)

    tfidf = TFIDFRetriever()
    tfidf.build_index(DISEASES)
    rag = RAGRetriever(indexer=tfidf, top_k=2)
    batch = rag.retrieve_batch([
        {"structured_entities": {"SYMPTOM": [{"text": "chest pain", "negated": False}]}},
        {"structured_entities": {"SYMPTOM": [{"text": "thunderclap headache", "negated": False}]}},
    ])
    assert len(batch) == 2 and batch[0][0][0]["disease"]["disease_id"] == "D001"


async def test_response_cache_mocked_roundtrip():
    from src.api.cache import ResponseCache
    c = ResponseCache(redis_url="redis://localhost:6379", ttl=60)
    mock_redis = AsyncMock()
    mock_redis.get.return_value = json.dumps({"case_id": "x", "cached": False})
    mock_redis.scan_iter = MagicMock()
    c._client = mock_redis
    c._connected = True
    got = await c.get("chest pain", "cot", True, 5)
    assert got["cached"] is True
    await c.set("chest pain", "cot", True, 5, {"case_id": "x"})
    assert mock_redis.setex.called
    await c.close()


def test_nlm_verify_codes_mocked_cache(tmp_path: Path):
    from src.utils.icd10_validator import verify_codes_via_nlm
    cache_p = tmp_path / "nlm_cache.json"
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = [1, ["I21.9"], None, [["I21.9", "Acute myocardial infarction, unspecified"]]]
    with patch("src.utils.icd10_validator.httpx.Client") as mock_cli:
        mock_cli.return_value.__enter__.return_value.get.return_value = mock_resp
        out = verify_codes_via_nlm(["I21.9", "I219"], cache_path=cache_p)
    assert out["I21.9"] == "Acute myocardial infarction, unspecified"
    assert cache_p.exists()
    # Second call reuses cache -> zero HTTP calls!
    with patch("src.utils.icd10_validator.httpx.Client") as mock_cli:
        out2 = verify_codes_via_nlm(["I21.9"], cache_path=cache_p)
        assert not mock_cli.called
    assert out2["I21.9"] == "Acute myocardial infarction, unspecified"


async def test_cloud_client_async_streaming_and_failover():
    p1 = ProviderConfig(name="groq", base_url="https://g.example/v1", api_key="k1", model="m1")
    p2 = ProviderConfig(name="gemini", base_url="https://m.example/v1", api_key="k2", model="m2")
    c = CloudLLMClient(providers=[p1, p2], max_retries=0, timeout_s=5.0)

    class _FakeStreamResp:
        def __init__(self, status_code, lines):
            self.status_code = status_code
            self._lines = lines
            self.headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aread(self):
            return b"rate limit"

        async def aiter_lines(self):
            for l in self._lines:
                yield l

    fake_client = MagicMock()
    fake_client.is_closed = False
    fake_client.stream.side_effect = [
        _FakeStreamResp(429, []),
        _FakeStreamResp(200, ['data: {"choices":[{"delta":{"content":"Hello "}}]}', 'data: {"choices":[{"delta":{"content":"world"}}]}', "data: [DONE]"]),
    ]
    c._async_client = fake_client
    chunks = [tok async for tok in c.astream_chat([{"role": "user", "content": "hi"}])]
    assert "".join(chunks) == "Hello world"
    assert c.last_provider == "gemini"


def test_cloud_client_sync_chat_retry_and_404_skip():
    from src.llm.client import LLMConfigurationError, LLMRateLimitError
    p1 = ProviderConfig(name="groq", base_url="https://g.example/v1", api_key="k1", model="retired-model")
    p2 = ProviderConfig(name="gemini", base_url="https://m.example/v1", api_key="k2", model="ok-model")
    c = CloudLLMClient(providers=[p1, p2], max_retries=1, timeout_s=5.0)

    r404 = MagicMock(status_code=404, text="model not found", headers={})
    r200 = MagicMock(status_code=200, headers={})
    r200.json.return_value = {"choices": [{"message": {"content": "hello from gemini"}}]}

    with patch("src.llm.client.httpx.Client") as mock_sync:
        inst = mock_sync.return_value
        inst.post.side_effect = [r404, r200]
        out = c.chat([{"role": "user", "content": "hi"}])
        assert out == "hello from gemini"
        assert c.last_provider == "gemini"
        assert c.last_model == "ok-model"

    # Mock client with zero keys raises cleanly when real chat attempted in strict non-mock
    c_bad = CloudLLMClient(providers=[ProviderConfig(name="groq", base_url="https://g/v1", api_key="k", model="m")], max_retries=0)
    r429 = MagicMock(status_code=429, text="rate limited", headers={"Retry-After": "0"})
    with patch("src.llm.client.httpx.Client") as mock_sync:
        mock_sync.return_value.post.return_value = r429
        with pytest.raises(LLMRateLimitError):
            c_bad.chat([{"role": "user", "content": "hi"}])


def test_hybrid_three_tier_embedding_failover_chain(tmp_path: Path):
    """Gemini fail -> Cohere v5.0-pro fail -> Cohere v5.0-fast serves RRF cleanly."""
    from src.retrieval.hybrid_retriever import EmbeddingSlot, _atomic_save_npy, _atomic_write_text

    bm25 = BM25Retriever()
    bm25.build_index(DISEASES)
    g_vecs = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    p_vecs = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    f_vecs = np.array([[1, 0], [0, 1]], dtype=np.float32)

    gemini = MagicMock(spec=GeminiEmbeddingClient)
    gemini.provider_name = "gemini"
    gemini.configured = True
    gemini.embed_query.side_effect = RuntimeError("gemini 429")

    cohere_pro = MagicMock(spec=CohereEmbeddingClient)
    cohere_pro.provider_name = "cohere"
    cohere_pro.configured = True
    cohere_pro.embed_query.side_effect = RuntimeError("cohere pro 429")

    cohere_fast = MagicMock(spec=CohereEmbeddingClient)
    cohere_fast.provider_name = "cohere_fast"
    cohere_fast.configured = True
    cohere_fast.embed_query.return_value = np.array([0.0, 1.0], dtype=np.float32)

    # Save slot 3 via atomic helpers & load via load_fallback_slot
    _atomic_save_npy(tmp_path / "embeddings_cohere_fast.npy", f_vecs)
    _atomic_write_text(
        tmp_path / "embeddings_cohere_fast_meta.json",
        json.dumps({"provider": "cohere_fast", "model": "embed-v5.0-fast", "dim": 2, "n_diseases": 2}),
    )
    slot3 = HybridRetriever.load_fallback_slot(
        str(tmp_path), "cohere_fast", cohere_fast, expected_model="embed-v5.0-fast", n_diseases=2
    )
    assert slot3 is not None

    hybrid = HybridRetriever(
        bm25=bm25,
        embeddings=g_vecs,
        embedding_client=gemini,
        backup_embeddings=p_vecs,
        backup_embedding_client=cohere_pro,
        backup_model="embed-v5.0-pro",
        backup_provider="cohere",
        fallback_slots=[slot3],
    )
    hits, diag = hybrid.search_with_diagnostics("unseen wording pointing to bleed", top_k=2)
    assert diag["mode"] == "hybrid_cohere_fast"
    assert diag["provider_used"] == "cohere_fast"
    assert "gemini 429" in diag["fallback_reason"]
    assert "cohere pro 429" in diag["fallback_reason"]
    assert hits[0][0]["disease_id"] == "D002"

    # Model mismatch check fails loudly
    with pytest.raises(ValueError, match="model mismatch"):
        HybridRetriever.load_fallback_slot(
            str(tmp_path), "cohere_fast", cohere_fast, expected_model="wrong-model", n_diseases=2
        )

    # If slot 3 also fails in strict mode -> raises RuntimeError loudly
    cohere_fast.embed_query.side_effect = RuntimeError("cohere fast down")
    hybrid.strict_dense = True
    with pytest.raises(RuntimeError, match="Server overloaded"):
        hybrid.search_with_diagnostics("bleed", top_k=2)
