"""
tests/test_pipeline.py

Unit tests for Clinical Differential Diagnosis pipeline core components:
- Text Normalizer & Abbreviation Expansion
- Entity Fusion & Structuring
- Chain-of-Thought Prompting & Response Parsing
- Evaluation Metrics (Top-K, MRR, NDCG@K)
- Error Taxonomy Analysis
"""

import sys
import pytest
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.text_normalizer import TextNormalizer
from src.preprocessing.entity_structurer import EntityFuser, Entity
from src.diagnosis.cot_reasoner import CoTReasoner
from src.evaluation.metrics import (
    top_k_accuracy,
    mean_reciprocal_rank,
    ndcg_at_k,
    compute_all_metrics,
)
from src.evaluation.error_taxonomy import ErrorTaxonomyAnalyzer


class TestTextNormalizer:
    """Tests for medical text normalization."""

    def test_abbreviation_expansion(self):
        normalizer = TextNormalizer(expand_abbreviations=True, remove_phi=False)
        raw = "Patient presents with SOB and CP. History of HTN and DM2."
        norm = normalizer.normalize(raw)
        assert "shortness of breath" in norm.lower()
        assert "chest pain" in norm.lower()
        assert "hypertension" in norm.lower()
        assert "type 2 diabetes mellitus" in norm.lower()

    def test_phi_deidentification(self):
        normalizer = TextNormalizer(expand_abbreviations=False, remove_phi=True)
        raw = "Patient seen on 04/12/2023. MRN 987654. Phone 555-123-4567."
        norm = normalizer.normalize(raw)
        assert "[DATE]" in norm
        assert "[MRN]" in norm or "987654" not in norm
        assert "[PHONE]" in norm or "555-123-4567" not in norm


class TestEntityFuser:
    """Tests for entity fusion and deduplication."""

    def test_fusion_deduplication(self):
        fuser = EntityFuser(iou_threshold=0.5, priority_source="pubmedbert")
        p_ents = [
            {"text": "chest pain", "label": "B-SYMPTOM", "start": 10, "end": 20, "score": 0.95}
        ]
        s_ents = [
            {"text": "chest pain", "label": "SYMPTOM", "start": 10, "end": 20, "score": 0.85}
        ]
        fused = fuser.fuse(p_ents, s_ents)
        assert len(fused) == 1
        assert fused[0].text == "chest pain"
        assert fused[0].source == "ensemble"

    def test_group_by_type(self):
        fuser = EntityFuser()
        entities = [
            Entity(text="dyspnea", label="SYMPTOM", start=0, end=7),
            Entity(text="aspirin", label="DRUG", start=10, end=17),
        ]
        grouped = fuser.group_by_type(entities)
        assert "SYMPTOM" in grouped
        assert "DRUG" in grouped
        assert len(grouped["SYMPTOM"]) == 1


class TestCoTReasoner:
    """Tests for Chain-of-Thought prompt building and JSON response parsing."""

    def test_json_parsing(self):
        reasoner = CoTReasoner(top_k_diagnoses=5)
        raw_llm_output = (
            "Step 1 — Symptom Analysis: Patient has chest pain.\n"
            "Step 2 — Epidemiology: 45 yo male.\n"
            "Step 3 — Pattern Recognition: ACS syndrome.\n"
            "Step 4 — Diagnostic Criteria: ST elevation.\n"
            "Step 5 — Ranking:\n"
            "```json\n"
            "{\n"
            '  "reasoning_summary": "High likelihood of STEMI.",\n'
            '  "differential_diagnoses": [\n'
            '    {"rank": 1, "diagnosis": "ST-Elevation Myocardial Infarction", "icd10": "I21.9", "likelihood": "high"},\n'
            '    {"rank": 2, "diagnosis": "Acute Pericarditis", "icd10": "I30.9", "likelihood": "moderate"}\n'
            "  ]\n"
            "}\n"
            "```"
        )
        parsed = reasoner.parse_response(raw_llm_output)
        assert parsed["parse_success"] is True
        assert len(parsed["differential_diagnoses"]) == 2
        assert parsed["differential_diagnoses"][0]["diagnosis"] == "ST-Elevation Myocardial Infarction"
        assert parsed["reasoning_summary"] == "High likelihood of STEMI."
        assert len(parsed["reasoning_steps"]) >= 4

    def test_numbered_list_fallback_parsing(self):
        reasoner = CoTReasoner(top_k_diagnoses=5)
        raw_text = (
            "1. ST-Elevation Myocardial Infarction - Urgent cath lab\n"
            "2. Acute Pericarditis - Echocardiogram\n"
            "3. Aortic Dissection - CT angiogram\n"
        )
        parsed = reasoner.parse_response(raw_text)
        assert parsed["parse_success"] is True
        assert len(parsed["differential_diagnoses"]) == 3
        assert parsed["differential_diagnoses"][0]["diagnosis"] == "ST-Elevation Myocardial Infarction"


class TestEvaluationMetrics:
    """Tests for Top-K accuracy, MRR, and NDCG@K metrics."""

    def test_top_k_accuracy(self):
        preds = [
            ["STEMI", "Pericarditis", "Dissection"],
            ["Cholecystitis", "Pancreatitis", "Appendicitis"],
        ]
        gts = ["STEMI", "Appendicitis"]
        assert top_k_accuracy(preds, gts, k=1) == 0.5   # 1st case matched, 2nd missed
        assert top_k_accuracy(preds, gts, k=3) == 1.0   # both matched within top 3

    def test_mrr_calculation(self):
        preds = [
            ["STEMI", "Pericarditis"],         # rank 1 -> RR = 1.0
            ["Pancreatitis", "Appendicitis"],  # rank 2 -> RR = 0.5
        ]
        gts = ["STEMI", "Appendicitis"]
        # MRR = (1.0 + 0.5) / 2 = 0.75
        mrr = mean_reciprocal_rank(preds, gts, max_rank=5)
        assert mrr == pytest.approx(0.75, abs=0.01)

    def test_compute_all_metrics(self):
        preds = [["STEMI", "Pericarditis"]]
        gts = ["STEMI"]
        metrics = compute_all_metrics(preds, gts, top_k_values=[1, 3])
        assert metrics["top_1_accuracy"] == 1.0
        assert metrics["mrr"] == 1.0


class TestErrorTaxonomy:
    """Tests for Error Taxonomy classification heuristics."""

    def test_classify_rare_disease_bias(self):
        analyzer = ErrorTaxonomyAnalyzer()
        preds = [
            {"diagnosis": "Takayasu Arteritis", "rank": 1},
            {"diagnosis": "STEMI", "rank": 2},
        ]
        gt = "ST-Elevation Myocardial Infarction"
        error = analyzer.classify_error(
            case_id="case_1",
            ground_truth=gt,
            predicted_diagnoses=preds,
            gt_rank=2,
        )
        assert error["error_category"] in ("rare_disease_bias", "reasoning_failure", "hallucination")
