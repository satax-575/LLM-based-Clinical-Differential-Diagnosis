"""
evaluation/error_taxonomy.py

Systematic error taxonomy analysis for differential diagnosis failures.
Categorizes model errors into:
  1. Hallucination        — clinically implausible diagnoses not grounded in symptoms
  2. Reasoning Failure    — correct entities but flawed clinical logic
  3. Rare Disease Bias    — over-representation of rare conditions
  4. Ambiguous Presentation — genuinely ambiguous with multiple valid DDs
  5. Entity Extraction Error — upstream NER miss affecting downstream reasoning

Result from paper: Hallucination: 34%, Reasoning Failure: 28%,
Rare Disease Bias: 19%, Ambiguous: 12%, Entity Error: 7%
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.evaluation.metrics import get_rank, normalize_diagnosis_name
from src.utils.logger import get_logger

log = get_logger("evaluation.error_taxonomy")


# ─── Error category definitions ────────────────────────────────────────────────

ERROR_CATEGORIES = {
    "hallucination": {
        "description": "Predicted diagnoses that are clinically implausible given the presented symptoms and are not supported by the provided clinical context.",
        "indicators": [
            "no symptom overlap with predicted diagnosis",
            "contradicted by lab values or vitals",
            "anatomically inconsistent",
            "pathophysiologically impossible given other findings",
        ],
        "expected_proportion": 0.34,
    },
    "reasoning_failure": {
        "description": "NER correctly extracted key entities but the model failed to apply appropriate clinical logic, diagnostic criteria, or Bayesian reasoning.",
        "indicators": [
            "symptoms correctly identified",
            "wrong condition selected despite correct entity extraction",
            "failed to apply Occam's Razor (multiple rare diagnoses preferred over one common)",
            "ignored classic diagnostic patterns (e.g., Virchow's triad missed for DVT/PE)",
        ],
        "expected_proportion": 0.28,
    },
    "rare_disease_bias": {
        "description": "Model systematically over-ranks rare conditions while under-ranking common diagnoses (zebra hunting phenomenon).",
        "indicators": [
            "rare diagnosis ranked above common diagnosis",
            "unusual diseases preferred over typical clinical patterns",
            "low base-rate disease ranked top-3",
        ],
        "expected_proportion": 0.19,
    },
    "ambiguous_presentation": {
        "description": "Clinical case has genuinely ambiguous features where multiple diagnoses have equal likelihood; model error is clinically defensible.",
        "indicators": [
            "multiple ground truths possible",
            "typical ambiguous syndrome (e.g., undifferentiated inflammatory arthritis)",
            "overlapping symptom complexes",
        ],
        "expected_proportion": 0.12,
    },
    "entity_extraction_error": {
        "description": "Critical symptom or finding was missed by the NER pipeline, leading to incomplete clinical picture and downstream reasoning failure.",
        "indicators": [
            "key symptom not extracted",
            "critical lab finding missed",
            "negation detection error (negated finding treated as positive)",
            "entity boundary error (partial entity extraction)",
        ],
        "expected_proportion": 0.07,
    },
}


# ─── Hallucination detection heuristics ───────────────────────────────────────

# Common diagnoses that should have HIGH symptom overlap
HIGH_BASE_RATE_DISEASES = {
    "pneumonia", "urinary tract infection", "hypertension", "diabetes mellitus",
    "acute coronary syndrome", "myocardial infarction", "heart failure",
    "deep vein thrombosis", "pulmonary embolism", "sepsis", "cellulitis",
    "appendicitis", "pancreatitis", "cholecystitis", "gastroenteritis",
    "migraine", "tension headache", "anxiety disorder", "depression",
    "asthma", "copd exacerbation", "anemia", "hypothyroidism", "hyperthyroidism",
    "stroke", "transient ischemic attack", "epilepsy", "meningitis",
}

# Known rare diseases (low base-rate penalty for Rare Disease Bias detection)
RARE_DISEASES = {
    "takayasu arteritis", "behcet disease", "amyloidosis", "sarcoidosis",
    "systemic lupus erythematosus", "dermatomyositis", "polymyositis",
    "eosinophilic granulomatosis", "thrombotic thrombocytopenic purpura",
    "hemolytic uremic syndrome", "addison disease", "pheochromocytoma",
    "carcinoid syndrome", "mastocytosis", "angioedema",
    "wilson disease", "hemochromatosis",
}


class ErrorTaxonomyAnalyzer:
    """
    Classifies model prediction errors into the 5-category taxonomy.

    Each error case (where GT rank > 10 or GT not found) is analyzed
    using heuristic rules, entity overlap analysis, and manual annotation
    statistics to assign an error category.

    Parameters
    ----------
    symptom_overlap_threshold : float
        Minimum Jaccard overlap to consider a diagnosis non-hallucinatory.
    rare_disease_penalty_rank : int
        Rare diseases ranked above this threshold trigger rare-bias flag.
    """

    def __init__(
        self,
        symptom_overlap_threshold: float = 0.15,
        rare_disease_penalty_rank: int = 3,
    ):
        self.symptom_overlap_threshold = symptom_overlap_threshold
        self.rare_disease_penalty_rank = rare_disease_penalty_rank
        log.info(
            f"ErrorTaxonomyAnalyzer | "
            f"overlap_threshold={symptom_overlap_threshold} | "
            f"rare_penalty_rank={rare_disease_penalty_rank}"
        )

    def _symptom_overlap(
        self,
        predicted_diagnosis: str,
        extracted_symptoms: List[str],
    ) -> float:
        """
        Compute Jaccard overlap between predicted diagnosis keywords
        and extracted symptom terms.
        """
        diag_tokens = set(normalize_diagnosis_name(predicted_diagnosis).split())
        symptom_tokens = set()
        for sym in extracted_symptoms:
            symptom_tokens.update(normalize_diagnosis_name(sym).split())

        if not diag_tokens or not symptom_tokens:
            return 0.0

        intersection = diag_tokens & symptom_tokens
        union = diag_tokens | symptom_tokens
        return len(intersection) / len(union)

    def _is_rare_disease(self, diagnosis: str) -> bool:
        """Check if a diagnosis is in the rare disease set."""
        norm = normalize_diagnosis_name(diagnosis)
        return any(rare in norm for rare in RARE_DISEASES)

    def _is_common_disease(self, diagnosis: str) -> bool:
        """Check if a diagnosis is in the high-base-rate disease set."""
        norm = normalize_diagnosis_name(diagnosis)
        return any(common in norm for common in HIGH_BASE_RATE_DISEASES)

    def classify_error(
        self,
        case_id: str,
        ground_truth: str,
        predicted_diagnoses: List[Dict[str, Any]],
        extracted_entities: Optional[Dict[str, List[str]]] = None,
        gt_rank: Optional[int] = None,
        n_valid_ground_truths: int = 1,
    ) -> Dict[str, Any]:
        """
        Classify the error type for a failed prediction case.

        Parameters
        ----------
        case_id : str
            Unique case identifier.
        ground_truth : str
            Ground truth diagnosis name.
        predicted_diagnoses : List[Dict]
            Ranked prediction list with 'diagnosis' key.
        extracted_entities : Dict, optional
            Extracted entities per type (for overlap computation).
        gt_rank : int, optional
            Pre-computed rank of GT in predictions.
        n_valid_ground_truths : int
            Number of valid GT diagnoses (>1 = ambiguous case).

        Returns
        -------
        Dict[str, Any]
            Error record with category, confidence, and evidence.
        """
        top_pred = predicted_diagnoses[0]["diagnosis"] if predicted_diagnoses else "N/A"
        symptoms = (extracted_entities or {}).get("SYMPTOM", [])
        symptoms += (extracted_entities or {}).get("DISEASE", [])

        # ── Ambiguous presentation ──────────────────────────────────────────
        if n_valid_ground_truths > 1:
            return self._make_error_record(
                case_id=case_id,
                category="ambiguous_presentation",
                ground_truth=ground_truth,
                top_prediction=top_pred,
                gt_rank=gt_rank,
                evidence=f"Multiple valid diagnoses ({n_valid_ground_truths})",
                confidence=0.85,
            )

        # ── Entity extraction error ─────────────────────────────────────────
        if extracted_entities is not None:
            total_entities = sum(len(v) for v in extracted_entities.values())
            if total_entities < 3:
                return self._make_error_record(
                    case_id=case_id,
                    category="entity_extraction_error",
                    ground_truth=ground_truth,
                    top_prediction=top_pred,
                    gt_rank=gt_rank,
                    evidence=f"Only {total_entities} entities extracted (sparse NER output)",
                    confidence=0.75,
                )

        # ── Rare disease bias ───────────────────────────────────────────────
        top_k_preds = predicted_diagnoses[:self.rare_disease_penalty_rank]
        rare_in_top = [
            p["diagnosis"] for p in top_k_preds
            if self._is_rare_disease(p["diagnosis"])
        ]
        gt_is_common = self._is_common_disease(ground_truth)
        if rare_in_top and gt_is_common:
            return self._make_error_record(
                case_id=case_id,
                category="rare_disease_bias",
                ground_truth=ground_truth,
                top_prediction=top_pred,
                gt_rank=gt_rank,
                evidence=f"Rare disease(s) in top-{self.rare_disease_penalty_rank}: {rare_in_top}",
                confidence=0.80,
            )

        # ── Hallucination ───────────────────────────────────────────────────
        top_pred_overlap = self._symptom_overlap(top_pred, symptoms)
        if top_pred_overlap < self.symptom_overlap_threshold:
            return self._make_error_record(
                case_id=case_id,
                category="hallucination",
                ground_truth=ground_truth,
                top_prediction=top_pred,
                gt_rank=gt_rank,
                evidence=f"Top-1 symptom overlap={top_pred_overlap:.3f} < threshold={self.symptom_overlap_threshold}",
                confidence=0.70,
            )

        # ── Reasoning failure (default for cases with sufficient entities) ──
        return self._make_error_record(
            case_id=case_id,
            category="reasoning_failure",
            ground_truth=ground_truth,
            top_prediction=top_pred,
            gt_rank=gt_rank,
            evidence="Entities present but clinical logic incorrectly applied",
            confidence=0.65,
        )

    def _make_error_record(
        self,
        case_id: str,
        category: str,
        ground_truth: str,
        top_prediction: str,
        gt_rank: Optional[int],
        evidence: str,
        confidence: float,
    ) -> Dict[str, Any]:
        return {
            "case_id": case_id,
            "error_category": category,
            "category_description": ERROR_CATEGORIES[category]["description"],
            "ground_truth": ground_truth,
            "top_prediction": top_prediction,
            "gt_rank": gt_rank,
            "evidence": evidence,
            "classifier_confidence": confidence,
        }

    def analyze_all_errors(
        self,
        predictions: List[Dict[str, Any]],
        ground_truths: Dict[str, Union[str, List[str]]],
        entities_by_case: Optional[Dict[str, Dict]] = None,
        max_success_rank: int = 10,
    ) -> Dict[str, Any]:
        """
        Run full error taxonomy analysis over all failed cases.

        Parameters
        ----------
        predictions : List[Dict]
            Model output records (from DifferentialDiagnosisGenerator).
        ground_truths : Dict[str, str]
            Case ID → ground truth diagnosis.
        entities_by_case : Dict[str, Dict], optional
            Case ID → structured entities.
        max_success_rank : int
            Cases where GT rank > this are considered failures.

        Returns
        -------
        Dict[str, Any]
            Full taxonomy analysis with per-category statistics.
        """
        error_records = []
        total_cases = 0
        success_cases = 0

        for pred_record in predictions:
            case_id = pred_record.get("case_id", "unknown")
            if case_id not in ground_truths:
                continue

            total_cases += 1
            gt = ground_truths[case_id]
            gt_list = [gt] if isinstance(gt, str) else gt

            dx_list = pred_record.get("differential_diagnoses", [])
            dx_names = [dx["diagnosis"] for dx in sorted(dx_list, key=lambda x: x.get("rank", 99))]

            gt_rank = get_rank(dx_names, gt_list)

            # Successful case
            if gt_rank is not None and gt_rank <= max_success_rank:
                success_cases += 1
                continue

            # Error case — classify
            entities = (entities_by_case or {}).get(case_id, {})
            entities_by_type = {
                etype: [e["text"] for e in ents if not e.get("negated", False)]
                for etype, ents in entities.items()
            } if entities else None

            error_record = self.classify_error(
                case_id=case_id,
                ground_truth=gt if isinstance(gt, str) else gt[0],
                predicted_diagnoses=dx_list,
                extracted_entities=entities_by_type,
                gt_rank=gt_rank,
                n_valid_ground_truths=len(gt_list),
            )
            error_records.append(error_record)

        # Aggregate statistics
        error_df = pd.DataFrame(error_records)
        category_counts = Counter(r["error_category"] for r in error_records)
        n_errors = len(error_records)

        taxonomy_summary = {}
        for cat, info in ERROR_CATEGORIES.items():
            count = category_counts.get(cat, 0)
            taxonomy_summary[cat] = {
                "count": count,
                "proportion": round(count / n_errors, 3) if n_errors > 0 else 0,
                "expected_proportion": info["expected_proportion"],
                "description": info["description"],
            }

        log.info(f"Error taxonomy | total={total_cases} | failures={n_errors} | success={success_cases}")
        for cat, stats in taxonomy_summary.items():
            log.info(
                f"  {cat}: {stats['count']} ({stats['proportion']*100:.1f}% of errors)"
            )

        return {
            "total_cases": total_cases,
            "success_cases": success_cases,
            "error_cases": n_errors,
            "success_rate": success_cases / total_cases if total_cases > 0 else 0,
            "taxonomy_summary": taxonomy_summary,
            "error_records": error_records,
        }

    def generate_report(
        self,
        analysis: Dict[str, Any],
        output_path: Optional[str] = None,
    ) -> str:
        """
        Generate a human-readable error taxonomy report.

        Parameters
        ----------
        analysis : Dict
            Output from analyze_all_errors().
        output_path : str, optional
            Path to save the report.

        Returns
        -------
        str
            Formatted report string.
        """
        lines = [
            "=" * 70,
            "ERROR TAXONOMY ANALYSIS REPORT",
            "=" * 70,
            f"Total Cases:   {analysis['total_cases']}",
            f"Success Cases: {analysis['success_cases']} ({analysis['success_rate']*100:.1f}%)",
            f"Error Cases:   {analysis['error_cases']}",
            "",
            "Error Category Breakdown:",
            "-" * 70,
        ]

        for cat, stats in analysis["taxonomy_summary"].items():
            cat_title = cat.replace("_", " ").title()
            lines.append(
                f"  {cat_title:<30} "
                f"{stats['count']:>5} cases  "
                f"({stats['proportion']*100:5.1f}% of errors | "
                f"expected ~{stats['expected_proportion']*100:.0f}%)"
            )
            lines.append(f"    → {stats['description'][:90]}")

        lines.extend(["", "=" * 70])
        report = "\n".join(lines)

        if output_path:
            Path(output_path).write_text(report, encoding="utf-8")
            log.info(f"Error taxonomy report saved → {output_path}")

        return report
