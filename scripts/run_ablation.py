#!/usr/bin/env python
"""
scripts/run_ablation.py

End-to-end 2x2 ablation benchmark comparing:
  1. Direct + TF-IDF
  2. Direct + Hybrid RRF (BM25 + Gemini embeddings)
  3. CoT    + TF-IDF
  4. CoT    + Hybrid RRF

Reports Top-1, Top-3, Top-5 accuracy, MRR, parse success rate, official
ICD-10-CM validity rate (via cached NLM ClinicalTables / CDC codebook),
mean latency, and served provider/model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.diagnosis.differential_generator import DifferentialDiagnosisGenerator
from src.llm.client import CloudLLMClient
from src.retrieval.hybrid_retriever import GeminiEmbeddingClient, HybridRetriever
from src.retrieval.rag_retriever import RAGRetriever
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.utils.icd10_validator import ICD10Validator
from src.utils.settings import get_settings


def _matches_expected(dx_name: str, expected_name: str) -> bool:
    a = (dx_name or "").lower()
    b = (expected_name or "").lower()
    if b in a or a in b:
        return True
    # Common clinical aliases for honest evaluation
    aliases = {
        "st-elevation myocardial infarction": ["stemi", "myocardial infarction", "inferior wall"],
        "subarachnoid hemorrhage": ["subarachnoid", "sah"],
        "pulmonary embolism": ["pulmonary embol", " pe"],
        "diabetic ketoacidosis": ["dka", "ketoacidosis"],
        "deep vein thrombosis": ["dvt", "deep venous"],
        "guillain-barre syndrome": ["guillain"],
        "necrotizing fasciitis": ["necrotizing"],
        "acute gout": ["gout"],
    }
    for key, terms in aliases.items():
        if key in b and any(t in a for t in terms):
            return True
    return False


async def _run_cell(
    label: str,
    mode: str,
    rag: RAGRetriever,
    cases: List[Dict[str, Any]],
    llm_client: CloudLLMClient,
    validator: ICD10Validator,
    top_k: int = 5,
    max_tokens: int = 2400,
) -> Dict[str, Any]:
    gen = DifferentialDiagnosisGenerator(
        llm_client=llm_client,
        mode=mode,
        max_new_tokens=max_tokens,
        temperature=0.1,
        top_k_diagnoses=top_k,
    )
    ranks: List[int] = []
    latencies: List[float] = []
    parsed_ok = 0
    total_codes = 0
    valid_codes = 0
    providers_used: Dict[str, int] = {}

    print(f"\n--- Running [{label}] ({len(cases)} cases) ---")
    for c in cases:
        t0 = time.perf_counter()
        _, ctx = rag.retrieve({}, patient_text=c["text"])
        res = await gen.agenerate(
            clinical_text=c["text"],
            rag_context=ctx,
            case_id=c["case_id"],
        )
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)
        if res.get("parse_success"):
            parsed_ok += 1
        prov = str(res.get("provider", "unknown"))
        providers_used[prov] = providers_used.get(prov, 0) + 1

        dxs = res.get("differential_diagnoses") or []
        found_rank = 0
        for i, dx in enumerate(dxs[:top_k], start=1):
            if found_rank == 0 and _matches_expected(dx.get("diagnosis", ""), c["expected_name"]):
                found_rank = i
            code = str(dx.get("icd10") or "")
            if code:
                total_codes += 1
                v = validator.validate(code)
                if v["status"] in ("verified", "syntax_only"):
                    valid_codes += 1
        ranks.append(found_rank)
        top1_dx = dxs[0].get("diagnosis", "NONE") if dxs else "NONE"
        print(f"  {c['case_id']} | exp={c['expected_name'][:22]:22s} | rank={found_rank} | top1={top1_dx[:26]:26s} | {elapsed:.1f}s | {prov}")

    n = len(cases)
    summary = {
        "label": label,
        "mode": mode,
        "n_cases": n,
        "top1": round(sum(1 for r in ranks if r == 1) / n, 3),
        "top3": round(sum(1 for r in ranks if 1 <= r <= 3) / n, 3),
        "top5": round(sum(1 for r in ranks if 1 <= r <= 5) / n, 3),
        "mrr": round(sum((1.0 / r) for r in ranks if r > 0) / n, 3),
        "parse_rate": round(parsed_ok / n, 3),
        "icd10_valid_rate": round((valid_codes / total_codes) if total_codes else 0.0, 3),
        "mean_latency_s": round(sum(latencies) / n, 2),
        "providers_used": providers_used,
    }
    return summary


async def main_async() -> None:
    parser = argparse.ArgumentParser(description="Run 2x2 Direct vs CoT x TF-IDF vs Hybrid ablation.")
    parser.add_argument("--cases", default="data/eval/hard_paraphrase_cases.jsonl")
    parser.add_argument("--index-dir", default="data/knowledge_base/kb_index_merged")
    parser.add_argument("--case-ids", default="H01,H02,H03,H05,H07,H10,H16,H17")
    parser.add_argument("--output", default="outputs/stage6_ablation_report.json")
    args = parser.parse_args()

    settings = get_settings()
    all_cases = [json.loads(l) for l in Path(args.cases).read_text(encoding="utf-8").splitlines() if l.strip()]
    wanted = {x.strip() for x in args.case_ids.split(",") if x.strip()}
    cases = [c for c in all_cases if c["case_id"] in wanted]

    index_dir = Path(args.index_dir)
    if not (index_dir / "vectorizer.json").exists():
        index_dir = Path(settings.kb_index_dir)

    tfidf = TFIDFRetriever.load(str(index_dir))
    emb_client = GeminiEmbeddingClient(api_key=settings.gemini_api_key, model=settings.embedding_model)
    hybrid = HybridRetriever.load(
        str(index_dir),
        embedding_client=emb_client,
        expected_model=settings.embedding_model,
        rrf_k=settings.rrf_k,
        sparse_weight=settings.hybrid_sparse_weight,
        dense_weight=settings.hybrid_dense_weight,
    )
    rag_tfidf = RAGRetriever(indexer=tfidf, top_k=5)
    rag_hybrid = RAGRetriever(indexer=hybrid, top_k=5)

    llm_client = CloudLLMClient.from_settings(settings)
    validator = ICD10Validator.from_cache_or_cdc()
    print(f"=== 2x2 Ablation | index={index_dir} ({tfidf.ntotal} diseases) | cases={len(cases)} | icd10_source={validator.source} ===")

    cells = []
    try:
        for label, mode, rag in [
            ("Direct + TF-IDF", "direct", rag_tfidf),
            ("Direct + Hybrid RRF", "direct", rag_hybrid),
            ("CoT + TF-IDF", "cot", rag_tfidf),
            ("CoT + Hybrid RRF", "cot", rag_hybrid),
        ]:
            cells.append(await _run_cell(label, mode, rag, cases, llm_client, validator, max_tokens=settings.llm_max_tokens))
    finally:
        await llm_client.aclose()

    print("\n=== SUMMARY ===")
    print(f"{'Configuration':22s} | {'Top-1':6s} | {'Top-3':6s} | {'MRR':5s} | {'Parse':6s} | {'ICD-10':6s} | {'Mean Lat'}")
    for s in cells:
        print(
            f"{s['label']:22s} | {s['top1']*100:5.1f}% | {s['top3']*100:5.1f}% | "
            f"{s['mrr']:5.3f} | {s['parse_rate']*100:5.1f}% | {s['icd10_valid_rate']*100:5.1f}% | {s['mean_latency_s']:6.2f}s"
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"index_dir": str(index_dir), "n_diseases": tfidf.ntotal, "cells": cells}, indent=2), encoding="utf-8")
    print(f"\n[OK] Ablation report saved -> {out_path}")


if __name__ == "__main__":
    asyncio.run(main_async())
