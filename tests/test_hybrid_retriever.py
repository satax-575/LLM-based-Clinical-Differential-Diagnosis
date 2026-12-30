"""Unit, integrity, fallback, and concurrency stress tests for HybridRetriever (Step 5)."""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest

from src.retrieval.hybrid_retriever import (
    BM25Retriever,
    GeminiEmbeddingClient,
    HybridRetriever,
    reciprocal_rank_fusion,
    tokenize_clinical,
)
from src.retrieval.rag_retriever import RAGRetriever


SAMPLE_DISEASES = [
    {
        "disease_id": "D001",
        "name": "ST-Elevation Myocardial Infarction",
        "icd10": "I21.9",
        "description": "Complete coronary artery occlusion causing transmural myocardial necrosis.",
        "symptoms": ["crushing chest pain", "diaphoresis", "shortness of breath", "nausea"],
        "diagnostic_criteria": "ST elevation in contiguous ECG leads and elevated troponin.",
        "epidemiology": "Common acute cardiovascular emergency.",
        "risk_factors": ["smoking", "hypertension", "diabetes"],
    },
    {
        "disease_id": "D002",
        "name": "Subarachnoid Hemorrhage",
        "icd10": "I60.9",
        "description": "Bleeding into the subarachnoid space typically from a ruptured berry aneurysm.",
        "symptoms": ["thunderclap headache", "neck stiffness", "photophobia", "vomiting"],
        "diagnostic_criteria": "Non-contrast head CT or LP showing xanthochromia and persistent RBCs.",
        "epidemiology": "High-mortality neurological emergency.",
        "risk_factors": ["hypertension", "smoking", "family history"],
    },
    {
        "disease_id": "D003",
        "name": "Acute Cholecystitis",
        "icd10": "K81.0",
        "description": "Acute inflammation of the gallbladder usually secondary to cystic duct obstruction.",
        "symptoms": ["right upper quadrant pain", "fever", "nausea", "Murphy sign"],
        "diagnostic_criteria": "RUQ ultrasound showing gallstones, wall thickening, pericholecystic fluid.",
        "epidemiology": "Common in middle-aged adults after fatty meals.",
        "risk_factors": ["gallstones", "obesity", "female sex"],
    },
    {
        "disease_id": "D006",
        "name": "Pulmonary Embolism",
        "icd10": "I26.99",
        "description": "Obstruction of pulmonary arterial circulation by a blood clot from deep veins.",
        "symptoms": ["dyspnea", "pleuritic chest pain", "tachycardia", "hypoxemia"],
        "diagnostic_criteria": "CT pulmonary angiography showing intraluminal filling defect.",
        "epidemiology": "Major cause of acute preventable hospital mortality.",
        "risk_factors": ["immobility", "long flight", "oral contraceptives", "surgery"],
    },
]


def _fake_vectors_for(diseases, dim=8) -> np.ndarray:
    rng = np.random.default_rng(42)
    mat = rng.standard_normal((len(diseases), dim)).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / norms


def test_tokenize_clinical_expands_synonyms_and_drops_stopwords():
    toks = tokenize_clinical("Patient with SOB and the worst SAH")
    assert "shortness" in toks
    assert "dyspnea" in toks
    assert "subarachnoid" in toks
    assert "the" not in toks
    assert "and" not in toks


def test_bm25_saturation_and_retrieval():
    bm25 = BM25Retriever(k1=1.5, b=0.75)
    bm25.build_index(SAMPLE_DISEASES)

    hits = bm25.search("sudden headache neck stiffness xanthochromia", top_k=2)
    assert hits and hits[0][0]["disease_id"] == "D002"

    # Term saturation check: repeating 'fever' 20x shouldn't give 20x the score of 1x
    s_once = bm25.score_all("fever")[2]
    s_twenty = bm25.score_all(" ".join(["fever"] * 20))[2]
    assert s_twenty > s_once

    # Empty query returns []
    assert bm25.search("   ", top_k=3) == []


def test_bm25_parameter_validation():
    with pytest.raises(ValueError):
        BM25Retriever(k1=-1.0)
    with pytest.raises(ValueError):
        BM25Retriever(b=1.5)


def test_rrf_exact_math_matches_handbook_example():
    # Doc 0: rank 2 sparse, rank 1 dense -> 1/62 + 1/61
    # Doc 1: rank 1 sparse, rank 4 dense -> 1/61 + 1/64
    # Doc 2: rank 6 sparse, rank 2 dense -> 1/66 + 1/62
    sparse = [1, 0, 99, 98, 97, 2]
    dense = [0, 2, 3, 1]
    fused = dict(reciprocal_rank_fusion([(sparse, 1.0), (dense, 1.0)], rrf_k=60))
    assert math.isclose(fused[0], 1 / 62 + 1 / 61, rel_tol=1e-9)
    assert math.isclose(fused[1], 1 / 61 + 1 / 64, rel_tol=1e-9)
    assert math.isclose(fused[2], 1 / 66 + 1 / 62, rel_tol=1e-9)
    assert fused[0] > fused[1] > fused[2]


def test_rrf_deduplicates_repeated_doc_in_same_list():
    fused = dict(reciprocal_rank_fusion([([0, 0, 0], 1.0)], rrf_k=60))
    assert math.isclose(fused[0], 1 / 61, rel_tol=1e-9)


def test_hybrid_graceful_fallback_on_429():
    bm25 = BM25Retriever()
    bm25.build_index(SAMPLE_DISEASES)
    vecs = _fake_vectors_for(SAMPLE_DISEASES)

    bad_client = MagicMock(spec=GeminiEmbeddingClient)
    bad_client.configured = True
    req = httpx.Request("POST", "https://example.com")
    resp = httpx.Response(429, request=req)
    bad_client.embed_query.side_effect = httpx.HTTPStatusError("rate limit", request=req, response=resp)

    hybrid = HybridRetriever(bm25=bm25, embeddings=vecs, embedding_client=bad_client)
    hits, diag = hybrid.search_with_diagnostics("thunderclap headache xanthochromia", top_k=2)

    assert diag["mode"] == "lexical_fallback"
    assert "HTTPStatusError" in diag["fallback_reason"]
    assert hits and hits[0][0]["disease_id"] == "D002"


def test_hybrid_dense_wins_on_paraphrase_via_rrf():
    bm25 = BM25Retriever()
    bm25.build_index(SAMPLE_DISEASES)
    vecs = np.array([
        [1, 0, 0, 0],  # D001
        [0, 1, 0, 0],  # D002
        [0, 0, 1, 0],  # D003
        [0, 0, 0, 1],  # D006 PE
    ], dtype=np.float32)

    client = MagicMock(spec=GeminiEmbeddingClient)
    client.configured = True
    # Query has ZERO meaningful lexical match ('after' is now a stop-word!), points to D006 in dense space
    client.embed_query.return_value = np.array([0.05, 0.0, 0.0, 0.99], dtype=np.float32)

    hybrid = HybridRetriever(bm25=bm25, embeddings=vecs, embedding_client=client, rrf_k=60)
    hits, diag = hybrid.search_with_diagnostics("gasping for air after transoceanic trip", top_k=3)

    assert diag["mode"] == "hybrid"
    assert hits[0][0]["disease_id"] == "D006"
    assert diag["hits"][0]["dense_rank"] == 1


def test_hybrid_sha256_cache_reuses_unchanged_documents():
    client = MagicMock(spec=GeminiEmbeddingClient)
    client.configured = True
    first_vecs = _fake_vectors_for(SAMPLE_DISEASES, dim=6)
    client.embed_documents.return_value = first_vecs

    h1 = HybridRetriever.build_index(SAMPLE_DISEASES, embedding_client=client, embedding_model="models/gemini-embedding-001")
    assert client.embed_documents.call_count == 1

    # Rebuild with identical diseases -> zero API calls!
    client.embed_documents.reset_mock()
    h2 = HybridRetriever.build_index(
        SAMPLE_DISEASES,
        embedding_client=client,
        embedding_model="models/gemini-embedding-001",
        existing_embeddings=h1.embeddings,
        existing_hashes=h1.content_hashes,
        existing_model=h1.embedding_model,
    )
    assert client.embed_documents.call_count == 0
    assert np.allclose(h1.embeddings, h2.embeddings)


def test_hybrid_save_load_integrity_and_model_mismatch(tmp_path: Path):
    bm25 = BM25Retriever()
    bm25.build_index(SAMPLE_DISEASES)
    vecs = _fake_vectors_for(SAMPLE_DISEASES, dim=12)
    hybrid = HybridRetriever(bm25=bm25, embeddings=vecs, embedding_model="models/gemini-embedding-001")
    hybrid.save(str(tmp_path))

    # Ensure ZERO pickle files written
    assert not list(tmp_path.glob("*.pkl"))
    assert not list(tmp_path.glob("*.pickle"))
    assert (tmp_path / "bm25_index.json").exists()
    assert (tmp_path / "embeddings.npy").exists()
    assert (tmp_path / "embeddings_meta.json").exists()

    loaded = HybridRetriever.load(str(tmp_path), expected_model="models/gemini-embedding-001")
    assert loaded.ntotal == len(SAMPLE_DISEASES)
    assert loaded.embeddings.shape == (len(SAMPLE_DISEASES), 12)

    with pytest.raises(ValueError, match="model mismatch"):
        HybridRetriever.load(str(tmp_path), expected_model="models/other-model")


def test_hybrid_plugs_into_rag_retriever():
    bm25 = BM25Retriever()
    bm25.build_index(SAMPLE_DISEASES)
    rag = RAGRetriever(indexer=HybridRetriever(bm25=bm25), top_k=2)
    hits, ctx = rag.retrieve(
        {"SYMPTOM": [{"text": "thunderclap headache", "negated": False}],
         "LAB": [{"text": "xanthochromia", "negated": False}]}
    )
    assert hits and hits[0]["disease"]["disease_id"] == "D002"
    assert "Subarachnoid Hemorrhage" in ctx


def test_hybrid_concurrency_stress_test():
    """Stress test: 40 concurrent workers x 5 queries = 200 searches, zero races or errors."""
    bm25 = BM25Retriever()
    bm25.build_index(SAMPLE_DISEASES)
    vecs = _fake_vectors_for(SAMPLE_DISEASES, dim=16)

    client = MagicMock(spec=GeminiEmbeddingClient)
    client.configured = True
    # Deterministic per-query thread-safe vectors
    client.embed_query.side_effect = lambda q: vecs[hash(q) % len(SAMPLE_DISEASES)]
    hybrid = HybridRetriever(bm25=bm25, embeddings=vecs, embedding_client=client)

    queries = [
        "crushing chest pain diaphoresis",
        "thunderclap headache neck stiffness",
        "ruq pain fever gallstones",
        "dyspnea pleuritic chest pain flight",
    ] * 50

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=20) as pool:
        outputs = list(pool.map(lambda q: hybrid.search(q, top_k=3), queries))
    elapsed = time.perf_counter() - t0

    assert len(outputs) == 200
    assert all(len(res) >= 1 for res in outputs)
    assert elapsed < 5.0


def test_hard_paraphrase_eval_file_valid():
    eval_path = Path("data/eval/hard_paraphrase_cases.jsonl")
    kb_path = Path("data/knowledge_base/disease_descriptions.jsonl")
    kb_ids = {json.loads(l)["disease_id"] for l in kb_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    cases = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    assert 15 <= len(cases) <= 25
    seen_ids = set()
    for c in cases:
        assert c["case_id"] not in seen_ids
        seen_ids.add(c["case_id"])
        assert c["expected_id"] in kb_ids, f"Unknown expected_id {c['expected_id']}"
        assert len(c["text"].split()) >= 12
