"""Unit tests for Stage 6: official ICD-10-CM validation and multi-source KB deduplication."""

from __future__ import annotations

from pathlib import Path

from scripts.ingest_medical_datasets import merge_and_deduplicate
from src.utils.icd10_validator import ICD10Validator, is_valid_syntax, normalize_icd10


def test_normalize_and_syntax_icd10():
    assert normalize_icd10("i609") == "I60.9"
    assert normalize_icd10("U07.1") == "U07.1"
    assert normalize_icd10("  t782xxa ") == "T78.2XXA"
    assert is_valid_syntax("I21.9") is True
    assert is_valid_syntax("U07.1") is True
    assert is_valid_syntax("BAD99") is False
    assert is_valid_syntax("") is False


def test_icd10_validator_catches_fabricated_code(tmp_path: Path):
    cb = tmp_path / "icd10cm_codes.txt"
    cb.write_text(
        "I609   Subarachnoid hemorrhage, unspecified\n"
        "I219   Acute myocardial infarction, unspecified\n"
        "U071   COVID-19\n",
        encoding="utf-8",
    )
    v = ICD10Validator.from_cdc_file(cb)
    assert v.has_codebook is True

    ok = v.validate("I60.9")
    assert ok["status"] == "verified"
    assert "Subarachnoid" in ok["official_description"]

    fake = v.validate("Z99.99")  # valid syntax, NOT in official codebook!
    assert fake["syntax_valid"] is True
    assert fake["in_official_codebook"] is False
    assert fake["status"] == "invalid_code"

    bad = v.validate("NOT-A-CODE")
    assert bad["status"] == "invalid_syntax"


def test_icd10_annotate_diagnoses_non_destructive():
    v = ICD10Validator(codes={"I60.9": "Subarachnoid hemorrhage, unspecified"}, source="test")
    dxs = [
        {"rank": 1, "diagnosis": "SAH", "icd10": "I609"},
        {"rank": 2, "diagnosis": "Fake", "icd10": "Z99.99"},
    ]
    out = v.annotate_diagnoses(dxs)
    assert out[0]["icd10"] == "I60.9"
    assert out[0]["icd10_status"] == "verified"
    assert "Subarachnoid" in out[0]["icd10_official_desc"]
    assert out[1]["icd10_status"] == "invalid_code"


def test_merge_and_deduplicate_protects_seed_and_drops_duplicates():
    curated = [{
        "disease_id": "D001",
        "name": "ST-Elevation Myocardial Infarction",
        "category": "Cardiology",
        "icd10": "I21.9",
        "description": "Complete occlusion of a coronary artery leading to myocardial necrosis.",
        "symptoms": ["chest pain", "diaphoresis", "dyspnea", "nausea"],
        "diagnostic_criteria": "ST elevation + elevated troponin.",
        "epidemiology": "Common emergency.",
        "risk_factors": ["smoking", "hypertension"],
    }]
    doid = [
        {
            "id": "DOID:5844",
            "name": "ST-Elevation Myocardial Infarction",  # duplicate of D001!
            "synonyms": ["heart attack"],
            "icd10s": ["I21.9"],
            "ordo": None,
            "definition": "Occlusion of coronary artery.",
        },
        {
            "id": "DOID:1234",
            "name": "Celiac Disease",
            "synonyms": ["gluten-sensitive enteropathy", "celiac sprue", "nontropical sprue"],
            "icd10s": ["K90.0"],
            "ordo": None,
            "definition": "Autoimmune disorder of the small intestine triggered by gluten.",
        },
    ]
    medline = {
        "celiac disease": {
            "title": "Celiac Disease",
            "summary": "Celiac disease is an immune reaction to eating gluten that damages the small intestine lining over time.",
            "aliases": ["gluten intolerance", "sprue"],
            "category": "Digestive System",
            "url": "https://medlineplus.gov/celiacdisease.html",
        }
    }
    orphanet = [
        {
            "orpha_code": "100",
            "name": "Ataxia-telangiectasia",
            "icd10s": ["G11.3"],
            "synonyms": ["Louis-Bar syndrome"],
            "summary": "Rare neurodegenerative immunodeficiency disorder causing progressive cerebellar ataxia.",
            "hpo_symptoms": ["Ataxia", "Telangiectasia", "Immunodeficiency", "Sinusitis", "Gait disturbance"],
        }
    ]

    merged, stats = merge_and_deduplicate(
        curated=curated,
        doid_entries=doid,
        medline_map=medline,
        orphanet_list=orphanet,
        max_orphanet=10,
        max_medline_doid=10,
        verify_nlm=False,
    )
    assert stats["curated"] == 1
    assert stats["curated_enriched"] == 1
    assert stats["orphanet_added"] == 1
    assert stats["medline_doid_added"] == 1
    assert len(merged) == 3  # NO duplicate STEMI!
    assert merged[0]["doid"] == "DOID:5844"
    assert "disease_ontology" in merged[0]["sources"]
    assert merged[1]["orpha_code"] == "100"
    assert "CC BY 4.0" in merged[1]["license"]
    assert merged[2]["name"] == "Celiac Disease"
