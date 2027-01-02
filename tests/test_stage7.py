"""Strict unit & integrity tests for Stage 7 (no silent fallbacks)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.download_icd10_codebook import _parse_order_or_codes_file
from scripts.run_mimic_eval import load_and_validate_cases
from src.utils.icd10_validator import ICD10Validator
from src.utils.settings import Settings


def test_icd10_strict_mode_fails_loudly_when_missing(tmp_path: Path):
    missing = tmp_path / "does_not_exist.txt"
    with pytest.raises(FileNotFoundError, match="download_icd10_codebook"):
        ICD10Validator.from_cdc_file(path=missing, strict=True)
    with pytest.raises(FileNotFoundError, match="strict mode forbids"):
        ICD10Validator.from_cache_or_cdc(cdc_path=missing, strict=True)


def test_icd10_strict_mode_rejects_incomplete_codebook(tmp_path: Path):
    tiny = tmp_path / "tiny_codes.txt"
    tiny.write_text("I21.9\tAcute myocardial infarction, unspecified\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected >="):
        ICD10Validator.from_cdc_file(path=tiny, strict=True, min_codes=100)


def test_prod_settings_fail_fast_when_codebook_required_and_missing(tmp_path: Path):
    s = Settings(
        env="prod",
        api_key="test-secret-key",
        cors_origins="https://example.com",
        llm_provider="groq",
        groq_api_key="gsk_real_looking_test_key",
        icd10_require_codebook=True,
        icd10_codebook_path=str(tmp_path / "missing_icd10.txt"),
    )
    with pytest.raises(RuntimeError, match="ICD10_REQUIRE_CODEBOOK"):
        s.validate_for_startup()


def test_real_fy2027_codebook_verifies_all_us_kb_diseases():
    cb_path = Path("data/external/icd10cm_codes.txt")
    if not cb_path.exists():
        pytest.skip("FY 2027 codebook not downloaded in this environment")
    v = ICD10Validator.from_cdc_file(cb_path, strict=True, min_codes=50_000)
    assert v.validate("I21.9")["status"] == "verified"
    assert v.validate("I60.9")["status"] == "verified"
    assert v.validate("U07.1")["status"] == "verified"
    assert v.validate("G35.D")["status"] == "verified"
    assert v.validate("I47.20")["status"] == "verified"
    assert v.validate("Z99.99")["status"] == "invalid_code"

    rows = [
        json.loads(l)
        for l in Path("data/knowledge_base/disease_descriptions_merged.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    us_bad = [
        (r["disease_id"], r["icd10"])
        for r in rows
        if "Orphanet" not in str(r.get("icd10_system", ""))
        and v.validate(r["icd10"])["status"] != "verified"
    ]
    assert us_bad == [], f"Outdated/invalid US ICD-10-CM codes found: {us_bad}"


def test_mimic_cases_all_ids_exist_in_merged_kb():
    kb_ids = {
        json.loads(l)["disease_id"]
        for l in Path("data/knowledge_base/disease_descriptions_merged.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    cases = load_and_validate_cases(Path("data/eval/mimic_cases.jsonl"), kb_ids)
    assert len(cases) >= 15
    assert len({c["case_id"] for c in cases}) == len(cases)
    assert all(len(c["hard_mimic_ids"]) >= 2 for c in cases)


def test_mimic_loader_fails_loudly_on_unknown_id(tmp_path: Path):
    bad = tmp_path / "bad_mimic.jsonl"
    bad.write_text(json.dumps({"case_id": "X1", "expected_id": "D999", "hard_mimic_ids": [], "text": "test"}) + "\n")
    with pytest.raises(ValueError, match="missing from KB"):
        load_and_validate_cases(bad, {"D001"})


def test_model_and_data_cards_present_with_required_sections():
    mc = Path("MODEL_CARD.md")
    dc = Path("DATA_CARD.md")
    assert mc.exists(), "MODEL_CARD.md missing"
    assert dc.exists(), "DATA_CARD.md missing"
    mc_txt = mc.read_text(encoding="utf-8")
    dc_txt = dc.read_text(encoding="utf-8")
    for sec in ("Intended Use", "Limitations", "ICD-10-CM", "Evaluation"):
        assert sec in mc_txt, f"MODEL_CARD.md missing section: {sec}"
    for sec in ("Orphanet", "CC BY 4.0", "MedlinePlus", "Disease Ontology", "ICD-10-CM"):
        assert sec in dc_txt, f"DATA_CARD.md missing section: {sec}"
