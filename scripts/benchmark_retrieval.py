#!/usr/bin/env python
"""
scripts/benchmark_retrieval.py

Honest 4-way retrieval benchmark comparing:
  1. TF-IDF (cosine + synonym expansion)
  2. Okapi BM25 (k1=1.5, b=0.75 + synonym expansion)
  3. Dense Semantic (models/gemini-embedding-001 cosine)
  4. Hybrid RRF (BM25 + Dense, k=60)

Runs on data/eval/hard_paraphrase_cases.jsonl (18 tricky paraphrased cases)
and prints Top-1, Top-3, Top-5, MRR, NDCG@5, p50/p95 latency, and per-case diffs.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.retrieval.hybrid_retriever import (
    BM25Retriever,
    GeminiEmbeddingClient,
    HybridRetriever,
)
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.utils.settings import get_settings


def _load_cases(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _metrics(ranks: List[int], latencies_ms: List[float]) -> Dict[str, Any]:
    n = len(ranks)
    top1 = sum(1 for r in ranks if 1 <= r <= 1) / n
    top3 = sum(1 for r in ranks if 1 <= r <= 3) / n
    top5 = sum(1 for r in ranks if 1 <= r <= 5) / n
    mrr = sum((1.0 / r) for r in ranks if r > 0) / n
    ndcg5 = sum((1.0 / math.log2(r + 1)) for r in ranks if 1 <= r <= 5) / n
    sorted_lat = sorted(latencies_ms)
    p50 = statistics.median(sorted_lat)
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))]
    return {
        "n": n,
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "mrr": mrr,
        "ndcg5": ndcg5,
        "p50_ms": p50,
        "p95_ms": p95,
    }


def _eval_retriever(
    name: str,
    cases: List[Dict[str, Any]],
    search_fn: Callable[[Dict[str, Any], int], List[Tuple[Dict[str, Any], float]]],
    top_k: int = 10,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    ranks: List[int] = []
    latencies_ms: List[float] = []
    per_case: List[Dict[str, Any]] = []

    for c in cases:
        t0 = time.perf_counter()
        hits = search_fn(c, top_k)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        expected = c["expected_id"]
        found_rank = 0
        for idx, (d, _score) in enumerate(hits, start=1):
            if d.get("disease_id") == expected:
                found_rank = idx
                break
        ranks.append(found_rank)
        top1_id = hits[0][0].get("disease_id") if hits else "NONE"
        top1_name = hits[0][0].get("name") if hits else "NONE"
        per_case.append({
            "case_id": c["case_id"],
            "expected": expected,
            "rank": found_rank,
            "top1_id": top1_id,
            "top1_name": top1_name,
            "lat_ms": round(lat_ms, 2),
        })

    summary = _metrics(ranks, latencies_ms)
    print(
        f"{name:30s} | Top-1: {summary['top1']*100:5.1f}% | Top-3: {summary['top3']*100:5.1f}% | "
        f"Top-5: {summary['top5']*100:5.1f}% | MRR: {summary['mrr']:.3f} | "
        f"NDCG@5: {summary['ndcg5']:.3f} | p50: {summary['p50_ms']:6.1f} ms | p95: {summary['p95_ms']:6.1f} ms"
    )
    return summary, per_case


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TF-IDF vs BM25 vs Dense vs Hybrid RRF.")
    parser.add_argument("--cases", default="data/eval/hard_paraphrase_cases.jsonl")
    parser.add_argument("--index-dir", default="data/knowledge_base/kb_index")
    parser.add_argument("--output", default="outputs/step5_retrieval_benchmark.json")
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args()

    settings = get_settings()
    cases = _load_cases(Path(args.cases))
    index_dir = Path(args.index_dir)

    print(f"=== 4-Way Retrieval Benchmark ({len(cases)} hard paraphrased cases, 75 diseases) ===")
    tfidf = TFIDFRetriever.load(str(index_dir))
    bm25 = BM25Retriever.load(str(index_dir))
    emb_client = GeminiEmbeddingClient(
        api_key=settings.gemini_api_key,
        model=settings.embedding_model,
    )
    hybrid = HybridRetriever.load(
        str(index_dir),
        embedding_client=emb_client,
        expected_model=settings.embedding_model,
        rrf_k=args.rrf_k,
    )

    # Pre-embed queries ONCE so Dense and Hybrid share identical query vectors and we stay gentle on quota
    q_vecs: Dict[str, np.ndarray] = {}
    dense_lat_ms: Dict[str, float] = {}
    if hybrid.dense_ready:
        print(f"Embedding {len(cases)} benchmark queries with {hybrid.embedding_model}...")
        for c in cases:
            t0 = time.perf_counter()
            q_vecs[c["case_id"]] = emb_client.embed_query(c["text"])
            dense_lat_ms[c["case_id"]] = (time.perf_counter() - t0) * 1000.0
    else:
        print("[WARN] Dense embeddings not ready — skipping Dense & Hybrid live embedding calls.")

    results: Dict[str, Any] = {"cases": len(cases), "rrf_k": args.rrf_k, "models": {}}
    per_case_all: Dict[str, List[Dict[str, Any]]] = {}

    s_tfidf, pc_tfidf = _eval_retriever("TF-IDF (baseline)", cases, lambda c, k: tfidf.search(c["text"], top_k=k))
    results["models"]["tfidf"] = s_tfidf
    per_case_all["tfidf"] = pc_tfidf

    s_bm25, pc_bm25 = _eval_retriever("BM25 (k1=1.5, b=0.75)", cases, lambda c, k: bm25.search(c["text"], top_k=k))
    results["models"]["bm25"] = s_bm25
    per_case_all["bm25"] = pc_bm25

    if q_vecs:
        def _dense_search(c, k):
            qv = q_vecs[c["case_id"]]
            scores = hybrid._dense_scores_from_vector(qv)
            top_idx = np.argsort(scores)[::-1][:k]
            return [(hybrid.diseases[int(i)], float(scores[int(i)])) for i in top_idx]

        s_dense, pc_dense = _eval_retriever("Dense (gemini-embedding-001)", cases, _dense_search)
        # Report real API query-embed latency for fairness
        s_dense["api_p50_ms"] = statistics.median(sorted(dense_lat_ms.values()))
        s_dense["api_p95_ms"] = sorted(dense_lat_ms.values())[min(len(cases) - 1, int(0.95 * len(cases)))]
        results["models"]["dense"] = s_dense
        per_case_all["dense"] = pc_dense

        def _hybrid_search(c, k):
            hits, _ = hybrid.search_with_diagnostics(
                c["text"], top_k=k, precomputed_query_vec=q_vecs[c["case_id"]]
            )
            return hits

        s_hyb, pc_hyb = _eval_retriever(f"Hybrid RRF 1.0/1.0 (k={args.rrf_k})", cases, _hybrid_search)
        s_hyb["api_p50_ms"] = s_dense["api_p50_ms"]
        s_hyb["api_p95_ms"] = s_dense["api_p95_ms"]
        results["models"]["hybrid_rrf"] = s_hyb
        per_case_all["hybrid_rrf"] = pc_hyb

        # Weighted RRF (0.7 sparse / 1.5 dense) — favors semantic meaning on paraphrases
        weighted_hybrid = HybridRetriever(
            bm25=bm25,
            embeddings=hybrid.embeddings,
            embedding_client=emb_client,
            embedding_model=hybrid.embedding_model,
            rrf_k=args.rrf_k,
            sparse_weight=0.7,
            dense_weight=1.5,
        )

        def _whybrid_search(c, k):
            hits, _ = weighted_hybrid.search_with_diagnostics(
                c["text"], top_k=k, precomputed_query_vec=q_vecs[c["case_id"]]
            )
            return hits

        s_whyb, pc_whyb = _eval_retriever(f"Hybrid RRF 0.7/1.5 (k={args.rrf_k})", cases, _whybrid_search)
        s_whyb["api_p50_ms"] = s_dense["api_p50_ms"]
        s_whyb["api_p95_ms"] = s_dense["api_p95_ms"]
        results["models"]["hybrid_rrf_weighted"] = s_whyb
        per_case_all["hybrid_rrf_weighted"] = pc_whyb

        print("\n--- Per-Case Comparison (Rank of Ground Truth; 0 = missed Top-10) ---")
        print(f"{'Case':5s} | {'Expected':26s} | {'TF-IDF':6s} | {'BM25':5s} | {'Dense':5s} | {'Hybrid':6s} | Hybrid Top-1")
        for i, c in enumerate(cases):
            r_t = pc_tfidf[i]["rank"]
            r_b = pc_bm25[i]["rank"]
            r_d = pc_dense[i]["rank"]
            r_h = pc_hyb[i]["rank"]
            marker = "  <-- WIN" if (r_h == 1 and min(r_t, r_b) > 1 or (r_t == 0 and r_h > 0)) else ""
            print(
                f"{c['case_id']:5s} | {c['expected_name'][:26]:26s} | "
                f"{r_t:6d} | {r_b:5d} | {r_d:5d} | {r_h:6d} | {pc_hyb[i]['top1_name'][:28]}{marker}"
            )
        print(
            f"\n[Latency note] Dense/Hybrid local vector math is sub-ms above; live Gemini query embed API: "
            f"p50={s_dense['api_p50_ms']:.0f} ms, p95={s_dense['api_p95_ms']:.0f} ms."
        )

    results["per_case"] = per_case_all
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[OK] Benchmark report saved -> {out_path}")


if __name__ == "__main__":
    main()
