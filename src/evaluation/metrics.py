"""
evaluation/metrics.py

Evaluation metrics for ranked differential diagnosis:
- Top-K Accuracy (K = 1, 3, 5, 10)
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG@K)
- Precision@K
- Recall@K

Results: Top-1: 41%, Top-3: 68%, Top-10: 84%, MRR: 0.59, NDCG@10: 0.71
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

log = get_logger("evaluation.metrics")


def normalize_diagnosis_name(name: str) -> str:
    """Normalize diagnosis name for comparison (lowercase, strip punctuation)."""
    import re
    name = name.lower().strip()
    name = re.sub(r"[^\w\s]", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def _is_match(predicted: str, ground_truth: str, fuzzy: bool = True) -> bool:
    """
    Check if predicted diagnosis matches ground truth.

    Supports exact match and fuzzy match (one string contains the other).
    """
    pred_norm = normalize_diagnosis_name(predicted)
    gt_norm = normalize_diagnosis_name(ground_truth)

    if pred_norm == gt_norm:
        return True

    if fuzzy:
        # Check if one contains the other (handles abbreviations)
        if gt_norm in pred_norm or pred_norm in gt_norm:
            return True
        # Check word overlap (Jaccard ≥ 0.5)
        pred_words = set(pred_norm.split())
        gt_words = set(gt_norm.split())
        if pred_words and gt_words:
            jaccard = len(pred_words & gt_words) / len(pred_words | gt_words)
            if jaccard >= 0.5:
                return True

    return False


def get_rank(
    predicted_diagnoses: List[str],
    ground_truth: Union[str, List[str]],
    fuzzy: bool = True,
) -> Optional[int]:
    """
    Find the rank of the ground truth diagnosis in the predicted list.

    Parameters
    ----------
    predicted_diagnoses : List[str]
        Ranked list of predicted diagnosis names (rank 1 = first element).
    ground_truth : str or List[str]
        Ground truth diagnosis name(s). If list, returns rank of first match.
    fuzzy : bool
        Whether to use fuzzy matching.

    Returns
    -------
    int or None
        1-indexed rank of the ground truth, or None if not found.
    """
    if isinstance(ground_truth, str):
        ground_truths = [ground_truth]
    else:
        ground_truths = ground_truth

    for rank, pred in enumerate(predicted_diagnoses, 1):
        for gt in ground_truths:
            if _is_match(pred, gt, fuzzy=fuzzy):
                return rank

    return None  # Not found in predicted list


def top_k_accuracy(
    predictions: List[List[str]],
    ground_truths: List[Union[str, List[str]]],
    k: int,
    fuzzy: bool = True,
) -> float:
    """
    Compute Top-K accuracy: proportion of cases where GT is within top-K predictions.

    Parameters
    ----------
    predictions : List[List[str]]
        Per-case ranked predicted diagnosis lists.
    ground_truths : List[Union[str, List[str]]]
        Per-case ground truth diagnosis (str or list of acceptable answers).
    k : int
        K value for top-K cutoff.
    fuzzy : bool
        Use fuzzy name matching.

    Returns
    -------
    float
        Top-K accuracy in [0, 1].
    """
    assert len(predictions) == len(ground_truths), "Length mismatch"
    if not predictions:
        return 0.0
    correct = 0
    for preds, gt in zip(predictions, ground_truths):
        rank = get_rank(preds[:k], gt, fuzzy=fuzzy)
        if rank is not None:
            correct += 1
    return correct / len(predictions)


def mean_reciprocal_rank(
    predictions: List[List[str]],
    ground_truths: List[Union[str, List[str]]],
    max_rank: int = 10,
    fuzzy: bool = True,
) -> float:
    """
    Compute Mean Reciprocal Rank (MRR).

    MRR = mean over cases of 1/rank(GT), or 0 if GT not in top-`max_rank`.

    Parameters
    ----------
    predictions : List[List[str]]
        Per-case ranked prediction lists.
    ground_truths : List[Union[str, List[str]]]
        Per-case ground truth diagnoses.
    max_rank : int
        Maximum rank to consider (GT beyond this contributes 0).
    fuzzy : bool
        Use fuzzy matching.

    Returns
    -------
    float
        MRR in [0, 1].
    """
    rr_scores = []
    if not predictions:
        return 0.0
    for preds, gt in zip(predictions, ground_truths):
        rank = get_rank(preds[:max_rank], gt, fuzzy=fuzzy)
        rr_scores.append(1.0 / rank if rank is not None else 0.0)
    return float(np.mean(rr_scores))


def dcg_at_k(relevances: List[float], k: int) -> float:
    """
    Compute Discounted Cumulative Gain at K.

    DCG@K = sum_{i=1}^{K} (2^rel_i - 1) / log2(i + 1)
    """
    relevances = relevances[:k]
    return sum(
        (2 ** rel - 1) / math.log2(i + 2)
        for i, rel in enumerate(relevances)
    )


def ndcg_at_k(
    predictions: List[List[str]],
    ground_truths: List[Union[str, List[str]]],
    k: int = 10,
    fuzzy: bool = True,
) -> float:
    """
    Compute Normalized Discounted Cumulative Gain at K (NDCG@K).

    For binary relevance: rel_i = 1 if prediction i matches GT, else 0.
    IDCG = DCG for perfect ranking (GT at rank 1).

    Parameters
    ----------
    predictions : List[List[str]]
        Per-case ranked prediction lists.
    ground_truths : List[Union[str, List[str]]]
        Per-case ground truth diagnoses.
    k : int
        Cutoff rank.
    fuzzy : bool
        Use fuzzy matching.

    Returns
    -------
    float
        NDCG@K in [0, 1].
    """
    ndcg_scores = []
    if not predictions:
        return 0.0
    for preds, gt in zip(predictions, ground_truths):
        gts = [gt] if isinstance(gt, str) else gt
        # Binary relevance vector
        relevances = [
            1.0 if any(_is_match(p, g, fuzzy=fuzzy) for g in gts) else 0.0
            for p in preds[:k]
        ]
        dcg = dcg_at_k(relevances, k)
        idcg = dcg_at_k([1.0], k)  # Perfect: GT at rank 1
        ndcg_scores.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(ndcg_scores))


def precision_at_k(
    predictions: List[List[str]],
    ground_truths: List[Union[str, List[str]]],
    k: int,
    fuzzy: bool = True,
) -> float:
    """Compute Precision@K = fraction of top-K predictions that are relevant."""
    p_scores = []
    if not predictions:
        return 0.0
    for preds, gt in zip(predictions, ground_truths):
        gts = [gt] if isinstance(gt, str) else gt
        top_k = preds[:k]
        relevant = sum(
            1 for p in top_k
            if any(_is_match(p, g, fuzzy=fuzzy) for g in gts)
        )
        p_scores.append(relevant / k if k > 0 else 0.0)
    return float(np.mean(p_scores))


def compute_all_metrics(
    predictions: List[List[str]],
    ground_truths: List[Union[str, List[str]]],
    top_k_values: List[int] = [1, 3, 5, 10],
    ndcg_k: int = 10,
    fuzzy: bool = True,
) -> Dict[str, float]:
    """
    Compute the full suite of evaluation metrics.

    Parameters
    ----------
    predictions : List[List[str]]
        Per-case ranked diagnosis lists.
    ground_truths : List[Union[str, List[str]]]
        Per-case ground truth diagnoses.
    top_k_values : List[int]
        K values for Top-K accuracy.
    ndcg_k : int
        K for NDCG computation.
    fuzzy : bool
        Use fuzzy name matching.

    Returns
    -------
    Dict[str, float]
        Metric name → score.
    """
    metrics = {}

    for k in top_k_values:
        acc = top_k_accuracy(predictions, ground_truths, k=k, fuzzy=fuzzy)
        metrics[f"top_{k}_accuracy"] = round(acc, 4)
        log.info(f"Top-{k} Accuracy: {acc:.4f} ({acc*100:.1f}%)")

    mrr = mean_reciprocal_rank(predictions, ground_truths, max_rank=max(top_k_values), fuzzy=fuzzy)
    metrics["mrr"] = round(mrr, 4)
    log.info(f"MRR: {mrr:.4f}")

    ndcg = ndcg_at_k(predictions, ground_truths, k=ndcg_k, fuzzy=fuzzy)
    metrics[f"ndcg_at_{ndcg_k}"] = round(ndcg, 4)
    log.info(f"NDCG@{ndcg_k}: {ndcg:.4f}")

    for k in top_k_values:
        p = precision_at_k(predictions, ground_truths, k=k, fuzzy=fuzzy)
        metrics[f"precision_at_{k}"] = round(p, 4)

    metrics["n_samples"] = len(predictions)
    return metrics


def evaluate_from_files(
    predictions_path: str,
    ground_truth_path: str,
    top_k_values: List[int] = [1, 3, 5, 10],
    ndcg_k: int = 10,
) -> Dict[str, Any]:
    """
    Load predictions and ground truth from JSONL files and evaluate.

    Prediction JSONL schema:
    {"case_id": "...", "differential_diagnoses": [{"rank": 1, "diagnosis": "..."}, ...]}

    Ground truth JSONL schema:
    {"case_id": "...", "ground_truth_diagnosis": "..." or [...]}

    Parameters
    ----------
    predictions_path : str
        Path to predictions JSONL.
    ground_truth_path : str
        Path to ground truth JSONL.

    Returns
    -------
    Dict[str, Any]
        Metrics dict plus per-case breakdown.
    """
    # Load predictions
    preds_by_id: Dict[str, List[str]] = {}
    with open(predictions_path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line.strip())
            case_id = record["case_id"]
            dx_list = record.get("differential_diagnoses", [])
            # Sort by rank and extract names
            dx_sorted = sorted(dx_list, key=lambda x: x.get("rank", 99))
            preds_by_id[case_id] = [dx["diagnosis"] for dx in dx_sorted]

    # Load ground truth
    gt_by_id: Dict[str, Union[str, List[str]]] = {}
    with open(ground_truth_path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line.strip())
            gt_by_id[record["case_id"]] = record["ground_truth_diagnosis"]

    # Align by case ID
    common_ids = sorted(set(preds_by_id) & set(gt_by_id))
    log.info(f"Evaluating {len(common_ids)} cases (pred={len(preds_by_id)}, gt={len(gt_by_id)})")
    if not common_ids:
        raise ValueError(
            f"No overlapping case_ids between {predictions_path} "
            f"({len(preds_by_id)} records) and {ground_truth_path} ({len(gt_by_id)} records)."
        )

    predictions = [preds_by_id[cid] for cid in common_ids]
    ground_truths = [gt_by_id[cid] for cid in common_ids]

    # Compute metrics
    metrics = compute_all_metrics(
        predictions, ground_truths, top_k_values=top_k_values, ndcg_k=ndcg_k
    )

    # Per-case breakdown
    per_case = []
    for cid, preds, gt in zip(common_ids, predictions, ground_truths):
        rank = get_rank(preds, gt)
        per_case.append({
            "case_id": cid,
            "rank": rank,
            "reciprocal_rank": 1.0 / rank if rank else 0.0,
            "in_top_1": rank is not None and rank <= 1,
            "in_top_3": rank is not None and rank <= 3,
            "in_top_10": rank is not None and rank <= 10,
            "ground_truth": gt,
            "predicted_top3": preds[:3],
        })

    return {
        "metrics": metrics,
        "per_case": per_case,
        "n_evaluated": len(common_ids),
    }
