"""
scripts/evaluate.py

Standalone evaluation script for differential diagnosis predictions.

Usage:
    python scripts/evaluate.py \
        --predictions results/predictions_cot_rag.jsonl \
        --ground_truth data/processed/test_labels.jsonl \
        --output results/metrics_summary.json \
        --error_taxonomy

Runs:
  - Top-K Accuracy (K = 1, 3, 5, 10)
  - MRR (Mean Reciprocal Rank)
  - NDCG@10
  - Ablation comparison (if multiple prediction files provided)
  - Error taxonomy analysis
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.metrics import evaluate_from_files, compute_all_metrics
from src.evaluation.error_taxonomy import ErrorTaxonomyAnalyzer
from src.utils.logger import setup_logger, get_logger

log = get_logger("scripts.evaluate")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate differential diagnosis predictions")
    parser.add_argument(
        "--predictions", "-p", nargs="+", required=True,
        help="Path(s) to prediction JSONL files (multiple for ablation)"
    )
    parser.add_argument(
        "--ground_truth", "-g", required=True,
        help="Path to ground truth JSONL"
    )
    parser.add_argument(
        "--output", "-o", default="results/metrics_summary.json",
        help="Output path for metrics JSON"
    )
    parser.add_argument(
        "--error_taxonomy", action="store_true",
        help="Run error taxonomy analysis on failed cases"
    )
    parser.add_argument(
        "--top_k", nargs="+", type=int, default=[1, 3, 5, 10],
        help="K values for Top-K accuracy"
    )
    parser.add_argument(
        "--ndcg_k", type=int, default=10,
        help="K for NDCG computation"
    )
    return parser.parse_args()


def run_ablation_comparison(
    prediction_files: list,
    ground_truth_path: str,
    top_k_values: list,
    ndcg_k: int,
) -> dict:
    """Run evaluation on multiple prediction files and compare."""
    ablation_results = {}
    for pred_path in prediction_files:
        pred_name = Path(pred_path).stem
        log.info(f"\nEvaluating: {pred_name}")
        eval_result = evaluate_from_files(
            predictions_path=pred_path,
            ground_truth_path=ground_truth_path,
            top_k_values=top_k_values,
            ndcg_k=ndcg_k,
        )
        ablation_results[pred_name] = eval_result["metrics"]
        log.info(f"  Top-1: {eval_result['metrics'].get('top_1_accuracy', 0):.3f}")
        log.info(f"  Top-3: {eval_result['metrics'].get('top_3_accuracy', 0):.3f}")
        log.info(f"  MRR:   {eval_result['metrics'].get('mrr', 0):.3f}")
        log.info(f"  NDCG@{ndcg_k}: {eval_result['metrics'].get(f'ndcg_at_{ndcg_k}', 0):.3f}")

    return ablation_results


def main():
    args = parse_args()
    setup_logger()

    log.info(f"{'='*60}")
    log.info("Differential Diagnosis Evaluation")
    log.info(f"{'='*60}")

    if len(args.predictions) > 1:
        log.info(f"Running ablation comparison on {len(args.predictions)} prediction files")
        ablation = run_ablation_comparison(
            args.predictions,
            args.ground_truth,
            args.top_k,
            args.ndcg_k,
        )
        output = {"ablation_comparison": ablation}
    else:
        log.info(f"Evaluating: {args.predictions[0]}")
        eval_result = evaluate_from_files(
            predictions_path=args.predictions[0],
            ground_truth_path=args.ground_truth,
            top_k_values=args.top_k,
            ndcg_k=args.ndcg_k,
        )
        output = {
            "metrics": eval_result["metrics"],
            "n_evaluated": eval_result["n_evaluated"],
        }

        # Print metrics table
        log.info("\nMetrics:")
        for k, v in eval_result["metrics"].items():
            log.info(f"  {k}: {v}")

    # Error taxonomy analysis
    if args.error_taxonomy and len(args.predictions) == 1:
        log.info("\nRunning error taxonomy analysis...")
        # Load predictions
        predictions = []
        with open(args.predictions[0], encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    predictions.append(json.loads(line.strip()))
        # Load GT
        ground_truths = {}
        with open(args.ground_truth, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line.strip())
                    ground_truths[record["case_id"]] = record["ground_truth_diagnosis"]

        analyzer = ErrorTaxonomyAnalyzer()
        taxonomy_analysis = analyzer.analyze_all_errors(predictions, ground_truths)
        report = analyzer.generate_report(
            taxonomy_analysis,
            output_path=str(Path(args.output).parent / "error_taxonomy_report.txt"),
        )
        print(report)
        output["error_taxonomy"] = taxonomy_analysis["taxonomy_summary"]

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    log.info(f"\nResults saved → {output_path}")


if __name__ == "__main__":
    main()
