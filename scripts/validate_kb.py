#!/usr/bin/env python
"""
scripts/validate_kb.py

Data-quality gate for data/knowledge_base/disease_descriptions.jsonl.
Verifies schema completeness, uniqueness, UTF-8 cleanliness, clinical field
minimums, and ICD-10-CM code syntax before building or deploying the KB index.

Exit code 0 = valid, 1 = validation errors found (CI/CD safe).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

# Official ICD-10-CM format: letter A-Z (including U for emergency codes like U07.1 COVID-19)
# + 2 digits + optional dot + 1 to 4 alphanumeric chars.
ICD10_CM_REGEX = re.compile(r"^[A-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?$")
ID_REGEX = re.compile(r"^D\d{3,}$")
MOJIBAKE_TOKENS = ("â‰", "Ã", "ï»¿", "\ufffd")

REQUIRED_STR_FIELDS = ("disease_id", "name", "icd10", "description", "diagnostic_criteria", "epidemiology")
REQUIRED_LIST_FIELDS = ("symptoms", "risk_factors")


def validate_record(record: Dict[str, Any], line_num: int) -> List[str]:
    errors: List[str] = []
    prefix = f"Line {line_num} ({record.get('disease_id', 'NO_ID')})"

    for field in REQUIRED_STR_FIELDS:
        val = record.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{prefix}: missing or empty string field '{field}'")

    for field in REQUIRED_LIST_FIELDS:
        val = record.get(field)
        if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
            errors.append(f"{prefix}: field '{field}' must be a non-empty list of strings")

    disease_id = str(record.get("disease_id", ""))
    if disease_id and not ID_REGEX.match(disease_id):
        errors.append(f"{prefix}: invalid disease_id format (expected D001, D002, ...)")

    icd10 = str(record.get("icd10", "")).strip()
    if icd10 and not ICD10_CM_REGEX.match(icd10):
        errors.append(f"{prefix}: invalid ICD-10-CM code format '{icd10}'")

    desc = str(record.get("description", ""))
    if len(desc) < 40:
        errors.append(f"{prefix}: description too short ({len(desc)} chars, min 40)")

    symptoms = record.get("symptoms") or []
    if isinstance(symptoms, list) and len(symptoms) < 4:
        errors.append(f"{prefix}: too few symptoms ({len(symptoms)}, min 4)")

    raw_blob = json.dumps(record, ensure_ascii=False)
    for bad in MOJIBAKE_TOKENS:
        if bad in raw_blob:
            errors.append(f"{prefix}: possible encoding artifact '{bad}' detected")

    return errors


def validate_kb_file(kb_path: Path) -> Dict[str, Any]:
    if not kb_path.exists():
        raise FileNotFoundError(f"KB file not found: {kb_path}")

    errors: List[str] = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    categories: Counter[str] = Counter()
    records: List[Dict[str, Any]] = []

    with open(kb_path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_num}: invalid JSON — {exc}")
                continue
            if not isinstance(record, dict):
                errors.append(f"Line {line_num}: JSON record must be an object")
                continue

            errors.extend(validate_record(record, line_num))

            did = str(record.get("disease_id", "")).strip()
            if did in seen_ids:
                errors.append(f"Line {line_num}: duplicate disease_id '{did}'")
            seen_ids.add(did)

            norm_name = str(record.get("name", "")).strip().lower()
            if norm_name in seen_names:
                errors.append(f"Line {line_num}: duplicate disease name '{record.get('name')}'")
            seen_names.add(norm_name)

            categories[str(record.get("category", "uncategorized"))] += 1
            records.append(record)

    return {
        "n_records": len(records),
        "errors": errors,
        "categories": dict(categories.most_common()),
        "valid": len(errors) == 0 and len(records) > 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate disease knowledge base JSONL.")
    parser.add_argument(
        "--input",
        default="data/knowledge_base/disease_descriptions.jsonl",
        help="Path to disease_descriptions.jsonl",
    )
    parser.add_argument(
        "--verify-cdc",
        action="store_true",
        help="Strictly verify every US ICD-10-CM code against data/external/icd10cm_codes.txt (no fallback).",
    )
    parser.add_argument(
        "--codebook",
        default="data/external/icd10cm_codes.txt",
        help="Path to official CMS/CDC ICD-10-CM codebook file.",
    )
    args = parser.parse_args()

    result = validate_kb_file(Path(args.input))
    if args.verify_cdc and result["valid"]:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from src.utils.icd10_validator import ICD10Validator
        validator = ICD10Validator.from_cdc_file(Path(args.codebook), strict=True, min_codes=50_000)
        rows = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
        who_count = 0
        for line_num, rec in enumerate(rows, 1):
            if "Orphanet" in str(rec.get("icd10_system", "")):
                who_count += 1
                continue
            v = validator.validate(rec.get("icd10", ""))
            if v["status"] != "verified":
                result["errors"].append(
                    f"Line {line_num} ({rec.get('disease_id')}): ICD-10-CM '{rec.get('icd10')}' NOT in official FY2027 codebook ({v['status']})"
                )
        result["valid"] = len(result["errors"]) == 0
        print(f"CDC FY2027 check: {len(rows) - who_count} US codes checked ({who_count} WHO Orphanet headers skipped)")
    print(f"Records checked : {result['n_records']}")
    print("Categories      :")
    for cat, count in result["categories"].items():
        print(f"  {cat:<24} {count:>3}")

    if not result["valid"]:
        print(f"\n[FAIL] {len(result['errors'])} validation error(s):")
        for err in result["errors"]:
            print(f"  - {err}")
        sys.exit(1)

    print(f"\n[OK] Knowledge base valid ({result['n_records']} diseases, 0 errors).")


if __name__ == "__main__":
    main()
