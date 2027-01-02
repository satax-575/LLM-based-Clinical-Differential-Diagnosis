#!/usr/bin/env python
"""
scripts/build_cohere_backup.py

Builds the independent Tier 2 Cohere dense backup matrix (`embeddings_cohere.npy` +
`embeddings_cohere_meta.json`, zero pickle, SHA-256 cached) inside KB_INDEX_DIR
and benchmarks Gemini vs. Cohere honestly on the 18-case paraphrase & 16-case mimic sets.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval.hybrid_retriever import (
    BM25Retriever,
    CohereEmbeddingClient,
    GeminiEmbeddingClient,
    HybridRetriever,
    _atomic_save_npy,
    _atomic_write_text,
    _content_hash,
    _disease_document,
)
from src.utils.settings import get_settings


def _bench_set(label: str, cases_path: Path, hybrid: HybridRetriever, q_vecs: dict, use_backup: bool) -> dict:
    cases = [json.loads(l) for l in cases_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ranks = []
    for c in cases:
        if use_backup:
            bv = q_vecs[c["case_id"]]
            scores = hybrid.backup_embeddings @ bv
            top_idx = np.argsort(scores)[::-1][:10]
            ids = [hybrid.diseases[int(i)]["disease_id"] for i in top_idx]
        else:
            hits, _ = hybrid.search_with_diagnostics(c["text"], top_k=10, precomputed_query_vec=q_vecs[c["case_id"]])
            ids = [d["disease_id"] for d, _s in hits]
        ranks.append(ids.index(c["expected_id"]) + 1 if c["expected_id"] in ids else 0)
    n = len(cases)
    res = {
        "label": label,
        "n": n,
        "top1": round(sum(1 for r in ranks if r == 1) / n, 3),
        "top3": round(sum(1 for r in ranks if 1 <= r <= 3) / n, 3),
        "top5": round(sum(1 for r in ranks if 1 <= r <= 5) / n, 3),
        "mrr": round(sum((1.0 / r) for r in ranks if r > 0) / n, 3),
    }
    print(f"  {label:30s} | Top-1: {res['top1']*100:5.1f}% | Top-3: {res['top3']*100:5.1f}% | Top-5: {res['top5']*100:5.1f}% | MRR: {res['mrr']:.3f}")
    return res


def main() -> None:
    settings = get_settings()
    if not settings.cohere_api_key:
        raise RuntimeError("COHERE_API_KEY not set in .env")

    index_dir = Path(settings.kb_index_dir)
    diseases = json.loads((index_dir / "diseases.json").read_text(encoding="utf-8"))
    hashes = [_content_hash(d) for d in diseases]
    cohere = CohereEmbeddingClient(api_key=settings.cohere_api_key, model=settings.cohere_embed_model)

    emb_path = index_dir / "embeddings_cohere.npy"
    meta_path = index_dir / "embeddings_cohere_meta.json"
    cache = {}
    if emb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model") == cohere.model:
            arr = np.load(str(emb_path))
            for h, vec in zip(meta.get("hashes", []), arr):
                cache[h] = vec

    missing_idx = [i for i, h in enumerate(hashes) if h not in cache]
    if missing_idx:
        t0 = time.perf_counter()
        print(f"[COHERE] Embedding {len(missing_idx)}/{len(diseases)} diseases with {cohere.model} (reused {len(diseases)-len(missing_idx)})...")
        new_vecs = cohere.embed_documents([_disease_document(diseases[i]) for i in missing_idx], batch_size=48)
        for i, vec in zip(missing_idx, new_vecs):
            cache[hashes[i]] = vec
        print(f"[OK] Cohere embedding finished in {time.perf_counter()-t0:.2f}s (dim={new_vecs.shape[1]})")

    full_mat = np.vstack([cache[h] for h in hashes]).astype(np.float32)
    _atomic_save_npy(emb_path, full_mat)
    _atomic_write_text(
        meta_path,
        json.dumps(
            {
                "provider": "cohere",
                "model": cohere.model,
                "dim": int(full_mat.shape[1]),
                "n_diseases": len(diseases),
                "normalized": True,
                "hashes": hashes,
            },
            indent=2,
        ),
    )
    print(f"[OK] Saved {emb_path} shape={full_mat.shape}")

    # Load full dual-provider HybridRetriever & benchmark Cohere vs Gemini!
    gemini = GeminiEmbeddingClient(api_key=settings.gemini_api_key, model=settings.embedding_model)
    hybrid = HybridRetriever.load(
        str(index_dir),
        embedding_client=gemini,
        expected_model=settings.embedding_model,
        backup_embedding_client=cohere,
        backup_provider="cohere",
        expected_backup_model=cohere.model,
        rrf_k=settings.rrf_k,
        sparse_weight=settings.hybrid_sparse_weight,
        dense_weight=settings.hybrid_dense_weight,
    )

    report = {"kb_dir": str(index_dir), "n_diseases": len(diseases), "cohere_dim": int(full_mat.shape[1]), "results": []}
    for set_name, cpath in [
        ("Paraphrase (18 cases)", Path("data/eval/hard_paraphrase_cases.jsonl")),
        ("Mimic (16 cases)", Path("data/eval/mimic_cases.jsonl")),
    ]:
        cases = [json.loads(l) for l in cpath.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"\n=== {set_name} ===")
        c_qvecs = {c["case_id"]: cohere.embed_query(c["text"]) for c in cases}
        g_qvecs = {c["case_id"]: gemini.embed_query(c["text"]) for c in cases}
        report["results"].append(_bench_set(f"{set_name} | Gemini Hybrid", cpath, hybrid, g_qvecs, use_backup=False))
        report["results"].append(_bench_set(f"{set_name} | Cohere Dense", cpath, hybrid, c_qvecs, use_backup=True))

    out = Path("outputs/stage8_cohere_vs_gemini.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Benchmark saved -> {out}")


if __name__ == "__main__":
    main()
