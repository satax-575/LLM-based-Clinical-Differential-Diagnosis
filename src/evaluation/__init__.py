"""
src/evaluation/__init__.py

Public surface for the evaluation sub-package.
"""

from src.evaluation.metrics import (
    top_k_accuracy,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    compute_all_metrics,
)
from src.evaluation.error_taxonomy import ErrorTaxonomyAnalyzer

__all__ = [
    "top_k_accuracy",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "compute_all_metrics",
    "ErrorTaxonomyAnalyzer",
]
