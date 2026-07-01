"""
scripts/run_pipeline.py

End-to-end Clinical Differential Diagnosis Pipeline Runner.

Usage:
    python scripts/run_pipeline.py \
        --input data/raw/case_reports.jsonl \
        --config configs/pipeline_config.yaml \
        --mode cot \
        --use_rag \
        --output results/

Pipeline steps:
    1. Load and normalize clinical case reports
    2. Run biomedical NER (SciSpaCy + PubMedBERT ensemble)
    3. Structure and fuse entities
    4. Retrieve RAG contexts from FAISS knowledge base
    5. Generate ranked differential diagnoses with Llama 3.1 8B
    6. Evaluate predictions and run error taxonomy analysis
    7. Save results and metrics
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import load_pipeline_config
from src.utils.logger import setup_logger, get_logger, log_step

log = get_logger("scripts.run_pipeline")


def parse_args():
    parser = argparse.ArgumentParser(
        description="End-to-end Clinical Differential Diagnosis Pipeline"
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to input JSONL file with clinical case reports"
    )
    parser.add_argument(
        "--config", "-c", default="configs/pipeline_config.yaml",
        help="Pipeline config YAML"
    )
    parser.add_argument(
        "--model_config", default="configs/model_config.yaml",
        help="Model config YAML"
    )
    parser.add_argument(
        "--mode", choices=["cot", "direct"], default="cot",
        help="Reasoning mode: Chain-of-Thought (cot) or Direct baseline"
    )
    parser.add_argument(
        "--use_rag", action="store_true", default=True,
        help="Enable FAISS-based RAG context augmentation"
    )
    parser.add_argument(
        "--no_rag", action="store_true",
        help="Disable RAG (overrides --use_rag)"
    )
    parser.add_argument(
        "--faiss_index", default=None,
        help="Path to pre-built FAISS index directory (overrides config)"
    )
    parser.add_argument(
        "--output", "-o", default="results/",
        help="Output directory for results"
    )
    parser.add_argument(
        "--ground_truth", "-g", default=None,
        help="Path to ground truth JSONL for evaluation"
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Batch size for LLM inference"
    )
    parser.add_argument(
        "--max_cases", type=int, default=None,
        help="Maximum number of cases to process (for testing)"
    )
    parser.add_argument(
        "--log_level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    parser.add_argument(
        "--run_id", default=None,
        help="Unique run identifier for logging"
    )
    return parser.parse_args()


def load_cases(input_path: str, max_cases=None):
    """Load clinical cases from JSONL file."""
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

    # Setup logging
    setup_logger(log_dir="logs", log_level=args.log_level, run_id=args.run_id)
    log.info(f"{'='*60}")
    log.info(f"Clinical Differential Diagnosis Pipeline")
    log.info(f"Mode: {args.mode.upper()} | RAG: {use_rag}")
    log.info(f"{'='*60}")

    # Load config
    cfg = load_pipeline_config(args.config, args.model_config)

    # ── Step 1: Load Cases ──────────────────────────────────────────────────
    with log_step("Loading clinical cases"):
        cases = load_cases(args.input, max_cases=args.max_cases)

    # ── Step 2: Text Normalization ──────────────────────────────────────────
    with log_step("Medical text normalization"):
        from src.preprocessing.text_normalizer import TextNormalizer
        normalizer = TextNormalizer(
            expand_abbreviations=cfg.preprocessing.abbreviation_expansion,
            remove_phi=cfg.preprocessing.remove_phi,
        )
        for case in cases:
            case["normalized_text"] = normalizer.normalize(case.get("text", ""))
            case["sections"] = normalizer.segment_sections(case["normalized_text"])

    # ── Step 3: Named Entity Recognition ───────────────────────────────────
    with log_step("Biomedical NER (SciSpaCy + PubMedBERT)"):
        from src.ner.scispacy_ner import SciSpaCyNER
        from src.ner.pubmedbert_ner import PubMedBERTNER
        from src.preprocessing.entity_structurer import EntityFuser

        scispacy_ner = SciSpaCyNER(
            model_name=cfg.ner.scispacy.model,
            use_linker=False,
            confidence_threshold=cfg.ner.scispacy.confidence_threshold,
        )

        pubmedbert_ner = PubMedBERTNER(
            model_name_or_path=cfg.ner.pubmedbert.model,
            confidence_threshold=cfg.ner.pubmedbert.confidence_threshold,
            batch_size=cfg.ner.pubmedbert.batch_size,
        )

        fuser = EntityFuser(
            iou_threshold=cfg.ner.fusion.iou_threshold,
            priority_source="pubmedbert",
        )

        for case in cases:
            text = case["normalized_text"]
            scispacy_ents = scispacy_ner.extract(text)
            pubmedbert_ents = pubmedbert_ner.extract(text)
            fused_ents = fuser.fuse(pubmedbert_ents, scispacy_ents)
            case["entities"] = [e.to_dict() for e in fused_ents]
            case["structured_entities"] = fuser.group_by_type(fused_ents)

        log.info(
            f"NER complete | "
            f"avg_entities={sum(len(c['entities']) for c in cases)/len(cases):.1f}"
        )

    # ── Step 4: RAG Retrieval ───────────────────────────────────────────────
    if use_rag:
        with log_step("FAISS RAG Retrieval"):
            from src.retrieval.faiss_indexer import FAISSIndexer
            from src.retrieval.rag_retriever import RAGRetriever

            faiss_dir = args.faiss_index or cfg.paths.faiss_index
            indexer = FAISSIndexer.load(faiss_dir)
            retriever = RAGRetriever(
                indexer=indexer,
                top_k=cfg.retrieval.top_k,
            )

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

    # ── Step 5: Differential Diagnosis Generation ───────────────────────────
    with log_step(f"Differential Diagnosis Generation ({args.mode.upper()})"):
        from src.diagnosis.differential_generator import DifferentialDiagnosisGenerator

        generator = DifferentialDiagnosisGenerator(
            model_id=cfg.models.llama.model_id,
            mode=args.mode,
            load_in_4bit=cfg.models.llama.quantization.load_in_4bit,
            max_new_tokens=cfg.models.llama.generation.max_new_tokens,
            temperature=cfg.models.llama.generation.temperature,
            top_k_diagnoses=cfg.diagnosis.top_k_diagnoses,
        )

        results = generator.generate_batch(cases)

    # ── Step 6: Save Results ────────────────────────────────────────────────
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / f"predictions_{args.mode}{'_rag' if use_rag else ''}.jsonl"

    generator.save_results(results, str(predictions_path))
    log.info(f"Predictions saved → {predictions_path}")

    # ── Step 7: Evaluation ──────────────────────────────────────────────────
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
            with open(metrics_path, "w") as f:
                json.dump(eval_results["metrics"], f, indent=2)

            log.info(f"Metrics saved → {metrics_path}")
            log.info("\n" + "="*50)
            log.info("EVALUATION RESULTS:")
            for metric, value in eval_results["metrics"].items():
                log.info(f"  {metric}: {value}")

    log.info("Pipeline complete!")


if __name__ == "__main__":
    main()
