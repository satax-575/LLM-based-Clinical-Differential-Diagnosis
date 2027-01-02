#!/usr/bin/env python
"""
scripts/run_mimic_eval.py

Hard overlapping-mimic benchmark (16 head-to-head diagnostic look-alike cases).
Strict mode: fails loudly if any expected_id or hard_mimic_id is missing from the KB,
or if the official FY 2027 ICD-10-CM codebook is missing (when --strict-icd10 is set).

Usage:
    python scripts/run_mimic_eval.py                    # retrieval mimic evaluation (instant)
    python scripts/run_mimic_eval.py --with-llm         # also runs live LLM + 74k ICD-10 audit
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


def load_and_validate_cases(cases_path: Path, kb_ids: set[str]) -> List[Dict[str, Any]]:
    cases = [json.loads(l) for l in cases_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not cases:
        raise ValueError(f"No mimic cases found in {cases_path}")
    for c in cases:
        if c["expected_id"] not in kb_ids:
            raise ValueError(f"Case {c['case_id']}: expected_id '{c['expected_id']}' missing from KB!")
        for mid in c.get("hard_mimic_ids", []):
            if mid not in kb_ids:
                raise ValueError(f"Case {c['case_id']}: hard_mimic_id '{mid}' missing from KB!")
    return cases


def eval_retrieval(label: str, indexer: Any, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    ranks: List[int] = []
    beat_all_mimics = 0
    per_case = []

    for c in cases:
        hits = indexer.search(c["text"], top_k=50)
        pos_map = {d["disease_id"]: i for i, (d, _s) in enumerate(hits, start=1)}
        exp_rank = pos_map.get(c["expected_id"], 0)
        ranks.append(exp_rank)

        mimic_ranks = {m: pos_map.get(m, 999) for m in c.get("hard_mimic_ids", [])}
        beat = (exp_rank > 0) and all(exp_rank < mr for mr in mimic_ranks.values())
        if beat:
            beat_all_mimics += 1
        top1_id = hits[0][0]["disease_id"] if hits else "NONE"
        top1_name = hits[0][0]["name"] if hits else "NONE"
        per_case.append({
            "case_id": c["case_id"],
            "expected": c["expected_name"],
            "expected_rank": exp_rank,
            "mimic_ranks": mimic_ranks,
            "beat_all_mimics": beat,
            "top1_id": top1_id,
            "top1_name": top1_name,
        })

    n = len(cases)
    summary = {
        "label": label,
        "top1": round(sum(1 for r in ranks if r == 1) / n, 3),
        "top3": round(sum(1 for r in ranks if 1 <= r <= 3) / n, 3),
        "top5": round(sum(1 for r in ranks if 1 <= r <= 5) / n, 3),
        "mrr": round(sum((1.0 / r) for r in ranks if r > 0) / n, 3),
        "beat_all_mimics": round(beat_all_mimics / n, 3),
        "per_case": per_case,
    }
    print(
        f"{label:24s} | Top-1: {summary['top1']*100:5.1f}% | Top-3: {summary['top3']*100:5.1f}% | "
        f"Top-5: {summary['top5']*100:5.1f}% | MRR: {summary['mrr']:.3f} | "
        f"Beat All Mimics: {summary['beat_all_mimics']*100:5.1f}% ({beat_all_mimics}/{n})"
    )
    return summary


async def eval_llm(
    cases: List[Dict[str, Any]],
    indexer: Any,
    validator: ICD10Validator,
    top_k: int = 5,
) -> Dict[str, Any]:
    settings = get_settings()
    rag = RAGRetriever(indexer=indexer, top_k=top_k)
    client = CloudLLMClient.from_settings(settings)
    gen = DifferentialDiagnosisGenerator(
        llm_client=client,
        mode="cot",
        max_new_tokens=settings.llm_max_tokens,
        temperature=0.1,
        top_k_diagnoses=top_k,
    )
    verified = 0
    invalid = 0
    invalid_syntax = 0
    parse_ok = 0
    hit_top1 = 0
    hit_top3 = 0
    bad_examples = []
    latencies = []

    try:
        for c in cases:
            t0 = time.perf_counter()
            _, ctx = rag.retrieve({}, patient_text=c["text"])
            res = await gen.agenerate(clinical_text=c["text"], rag_context=ctx, case_id=c["case_id"])
            latencies.append(time.perf_counter() - t0)
            if res.get("parse_success"):
                parse_ok += 1
            dxs = res.get("differential_diagnoses") or []
            exp_l = c["expected_name"].lower()
            found_r = 0
            for idx, dx in enumerate(dxs[:top_k], start=1):
                name_l = str(dx.get("diagnosis", "")).lower()
                if found_r == 0 and (exp_l in name_l or name_l in exp_l or exp_l.split()[0] in name_l and exp_l.split()[-1] in name_l):
                    found_r = idx
                code = str(dx.get("icd10") or "")
                if code:
                    v = validator.validate(code)
                    if v["status"] == "verified":
                        verified += 1
                    elif v["status"] == "invalid_code":
                        invalid += 1
                        bad_examples.append({"case": c["case_id"], "dx": dx.get("diagnosis"), "code": v["code"]})
                    else:
                        invalid_syntax += 1
            if found_r == 1:
                hit_top1 += 1
            if 1 <= found_r <= 3:
                hit_top3 += 1
            top1_name = dxs[0].get("diagnosis", "NONE") if dxs else "NONE"
            print(f"  LLM {c['case_id']} | rank={found_r} | top1={top1_name[:30]:30s} | {res['provider']} | {latencies[-1]:.1f}s")
    finally:
        await client.aclose()

    total_codes = verified + invalid + invalid_syntax
    return {
        "n_cases": len(cases),
        "top1": round(hit_top1 / len(cases), 3),
        "top3": round(hit_top3 / len(cases), 3),
        "parse_rate": round(parse_ok / len(cases), 3),
        "mean_latency_s": round(sum(latencies) / len(latencies), 2),
        "icd10_verified": verified,
        "icd10_invalid_code": invalid,
        "icd10_invalid_syntax": invalid_syntax,
        "icd10_verified_rate": round(verified / total_codes, 3) if total_codes else 0.0,
        "invalid_examples": bad_examples[:15],
    }


async def main_async() -> None:
    parser = argparse.ArgumentParser(description="Evaluate overlapping clinical mimic separation (Stage 7).")
    parser.add_argument("--cases", default="data/eval/mimic_cases.jsonl")
    parser.add_argument("--index-dir", default="data/knowledge_base/kb_index_merged")
    parser.add_argument("--output", default="outputs/stage7_mimic_eval.json")
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--llm-limit", type=int, default=8)
    parser.add_argument("--strict-icd10", action="store_true", default=True)
    args = parser.parse_args()

    settings = get_settings()
    index_dir = Path(args.index_dir)
    validator = ICD10Validator.from_cdc_file(
        path=Path(settings.icd10_codebook_path),
        strict=args.strict_icd10,
        min_codes=50_000,
    )

    tfidf = TFIDFRetriever.load(str(index_dir))
    kb_ids = {d["disease_id"] for d in tfidf.diseases}
    cases = load_and_validate_cases(Path(args.cases), kb_ids)

    emb_client = GeminiEmbeddingClient(api_key=settings.gemini_api_key, model=settings.embedding_model)
    hybrid = HybridRetriever.load(
        str(index_dir),
        embedding_client=emb_client,
        expected_model=settings.embedding_model,
        rrf_k=settings.rrf_k,
        sparse_weight=settings.hybrid_sparse_weight,
        dense_weight=settings.hybrid_dense_weight,
    )
    if not hybrid.dense_ready:
        raise RuntimeError("Hybrid dense embeddings are NOT ready — refusing silent fallback in strict eval!")

    print(f"=== Stage 7 Mimic Eval | {len(cases)} overlapping cases | KB={tfidf.ntotal} | ICD10={len(validator.codes):,} ({validator.source}) ===")
    res_tfidf = eval_retrieval("TF-IDF (baseline)", tfidf, cases)
    res_hyb = eval_retrieval("Hybrid RRF (live)", hybrid, cases)

    report: Dict[str, Any] = {
        "kb_diseases": tfidf.ntotal,
        "icd10_codebook_count": len(validator.codes),
        "retrieval": {"tfidf": res_tfidf, "hybrid": res_hyb},
    }

    if args.with_llm:
        subset = cases[: max(1, min(args.llm_limit, len(cases)))]
        print(f"\n--- Running strict live CoT + Hybrid LLM audit ({len(subset)} mimic cases) ---")
        report["llm_cot_hybrid"] = await eval_llm(subset, hybrid, validator)
        print(f"[LLM SUMMARY] {json.dumps(report['llm_cot_hybrid'], indent=2)}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved mimic eval report -> {out_path}")


if __name__ == "__main__":
    asyncio.run(main_async())
