"""
scripts/run_pipeline.py

End-to-end Cloud-Only Clinical Differential Diagnosis Pipeline Runner.
Zero local models, zero GPU required — uses Groq (primary) / OpenRouter (fallback)
or mock mode, plus zero-model TF-IDF RAG.

Usage:
    python scripts/run_pipeline.py \
        --input data/raw/case_reports.jsonl \
        --mode cot \
        --use_rag \
        --output results/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.diagnosis.differential_generator import DifferentialDiagnosisGenerator
from src.llm.client import CloudLLMClient
from src.ner.llm_ner import LLMClinicalNER
from src.preprocessing.text_normalizer import TextNormalizer
from src.retrieval.rag_retriever import RAGRetriever
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.utils.config import load_pipeline_config
from src.utils.logger import get_logger, log_step, setup_logger
from src.utils.settings import get_settings

log = get_logger("scripts.run_pipeline")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cloud-only Clinical Differential Diagnosis Pipeline"
    )
    parser.add_argument("--input", "-i", required=True, help="Input JSONL with clinical cases")
    parser.add_argument("--config", "-c", default="configs/pipeline_config.yaml")
    parser.add_argument("--model_config", default="configs/model_config.yaml")
    parser.add_argument("--mode", choices=["cot", "direct"], default="cot")
    parser.add_argument("--use_rag", action="store_true", default=True)
    parser.add_argument("--no_rag", action="store_true")
    parser.add_argument("--no_ner", action="store_true", help="Skip LLM NER to save API quota")
    parser.add_argument("--kb_index", default=None, help="Path to TF-IDF KB index directory")
    parser.add_argument("--output", "-o", default="results/")
    parser.add_argument("--ground_truth", "-g", default=None)
    parser.add_argument("--max_cases", type=int, default=None)
    parser.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--run_id", default=None)
    return parser.parse_args()


def load_cases(input_path: str, max_cases=None):
    cases = []
    with open(input_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_cases and i >= max_cases:
                break
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    log.info(f"Loaded {len(cases)} cases from {input_path}")
    return cases


def main():
    args = parse_args()
    use_rag = args.use_rag and not args.no_rag
    use_ner = not args.no_ner

    setup_logger(log_dir="logs", log_level=args.log_level, run_id=args.run_id)
    settings = get_settings()
    cfg = load_pipeline_config(args.config, args.model_config)

    llm_client = CloudLLMClient.from_settings(settings)
    log.info(f"Pipeline | provider={llm_client.primary_provider} | model={llm_client.primary_model}")

    try:
        with log_step("Loading clinical cases"):
            cases = load_cases(args.input, max_cases=args.max_cases)

        with log_step("Medical text normalization"):
            normalizer = TextNormalizer(
                expand_abbreviations=cfg.preprocessing.abbreviation_expansion,
                remove_phi=cfg.preprocessing.remove_phi,
            )
            for case in cases:
                case["normalized_text"] = normalizer.normalize(case.get("text", ""))
                case["clinical_text"] = case["normalized_text"]

        if use_ner:
            with log_step("Cloud LLM NER"):
                ner = LLMClinicalNER(llm_client=llm_client)
                for case in cases:
                    case["structured_entities"] = ner.extract_grouped(case["normalized_text"])
        else:
            for case in cases:
                case["structured_entities"] = {}

        if use_rag:
            with log_step("Zero-model TF-IDF RAG Retrieval"):
                kb_dir = Path(args.kb_index or settings.kb_index_dir)
                if (kb_dir / "vectorizer.json").exists():
                    indexer = TFIDFRetriever.load(str(kb_dir))
                else:
                    diseases = [
                        json.loads(l)
                        for l in Path(settings.disease_kb_path).read_text(encoding="utf-8").splitlines()
                        if l.strip()
                    ]
                    indexer = TFIDFRetriever()
                    indexer.build_index(diseases)
                retriever = RAGRetriever(indexer=indexer, top_k=cfg.retrieval.top_k)

                for case in cases:
                    retrieved, rag_context = retriever.retrieve(
                        structured_entities=case["structured_entities"],
                        patient_text=case["normalized_text"],
                    )
                    case["rag_context"] = rag_context
                    case["retrieved_diseases"] = retrieved
        else:
            for case in cases:
                case["rag_context"] = None
                case["retrieved_diseases"] = []

        with log_step(f"Differential Diagnosis Generation ({args.mode.upper()})"):
            generator = DifferentialDiagnosisGenerator(
                llm_client=llm_client,
                mode=args.mode,
                max_new_tokens=settings.llm_max_tokens,
                temperature=settings.llm_temperature,
                top_k_diagnoses=cfg.diagnosis.top_k_diagnoses,
            )
            results = generator.generate_batch(cases)

        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = output_dir / f"predictions_{args.mode}{'_rag' if use_rag else ''}.jsonl"
        generator.save_results(results, str(predictions_path))

        if args.ground_truth:
            with log_step("Evaluation"):
                from src.evaluation.metrics import evaluate_from_files
                eval_results = evaluate_from_files(
                    predictions_path=str(predictions_path),
                    ground_truth_path=args.ground_truth,
                    top_k_values=[1, 3, 5, 10],
                    ndcg_k=10,
                )
                metrics_path = output_dir / f"metrics_{args.mode}{'_rag' if use_rag else ''}.json"
                metrics_path.write_text(json.dumps(eval_results["metrics"], indent=2), encoding="utf-8")
                log.info(f"Metrics saved -> {metrics_path}")
    finally:
        llm_client.close()


if __name__ == "__main__":
    main()
