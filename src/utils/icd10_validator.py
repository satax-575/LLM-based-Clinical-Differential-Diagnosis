"""
utils/icd10_validator.py

Official ICD-10-CM code validation backed by:
  1. Local CDC/NCHS codebook file (if present at data/external/icd10cm_codes.txt), OR
  2. Optional live verification against NLM ClinicalTables official ICD-10-CM API
     (https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search),
  3. Safe offline regex fallback when neither codebook nor network is used.

Normalizes dotted/undotted formats (e.g., "I609" <-> "I60.9") cleanly.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import httpx

from src.utils.logger import get_logger

log = get_logger("utils.icd10_validator")

ICD10_CM_REGEX = re.compile(r"^[A-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?$")
NLM_ICD10_API = "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search"
DEFAULT_CODEBOOK_PATH = Path("data/external/icd10cm_codes.txt")
DEFAULT_CACHE_PATH = Path("data/external/icd10_verified_cache.json")


def normalize_icd10(code: str) -> str:
    """Uppercase, trim, and insert standard dot after 3rd char when missing."""
    raw = (code or "").strip().upper().replace(" ", "")
    if not raw:
        return ""
    if "." not in raw and len(raw) > 3:
        raw = f"{raw[:3]}.{raw[3:]}"
    return raw


def is_valid_syntax(code: str) -> bool:
    norm = normalize_icd10(code)
    return bool(norm and ICD10_CM_REGEX.match(norm))


class ICD10Validator:
    """Validates ICD-10-CM codes against official CDC/NLM codebooks with clean fallback."""

    def __init__(
        self,
        codes: Optional[Dict[str, str]] = None,
        source: str = "syntax_only",
    ):
        self.codes: Dict[str, str] = {normalize_icd10(k): v for k, v in (codes or {}).items()}
        self.source = source

    @property
    def has_codebook(self) -> bool:
        return len(self.codes) > 0

    @classmethod
    def from_cdc_file(
        cls,
        path: Path = DEFAULT_CODEBOOK_PATH,
        strict: bool = False,
        min_codes: int = 1,
    ) -> "ICD10Validator":
        """Load official CDC/CMS file (`CODE<ws>Description`) into memory.

        When `strict=True`, raises FileNotFoundError/ValueError instead of silently
        downgrading to syntax-only validation.
        """
        if not path.exists():
            if strict:
                raise FileNotFoundError(
                    f"Required official ICD-10-CM codebook not found at {path}. "
                    "Run: python scripts/download_icd10_codebook.py"
                )
            log.info(f"No local CDC ICD-10-CM file at {path}; using syntax-only mode.")
            return cls(codes={}, source="syntax_only")

        codes: Dict[str, str] = {}
        for line in path.read_text(encoding="utf-8", errors="strict").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split(None, 1)
            if len(parts) == 2:
                code = normalize_icd10(parts[0])
                if ICD10_CM_REGEX.match(code):
                    codes[code] = parts[1].strip()
        if len(codes) < min_codes:
            raise ValueError(
                f"Official ICD-10-CM codebook at {path} has only {len(codes):,} valid codes "
                f"(expected >= {min_codes:,})."
            )
        log.info(f"Loaded {len(codes):,} official ICD-10-CM codes from {path}")
        return cls(codes=codes, source="cdc_codebook")

    @classmethod
    def from_cache_or_cdc(
        cls,
        cdc_path: Path = DEFAULT_CODEBOOK_PATH,
        cache_path: Path = DEFAULT_CACHE_PATH,
        strict: bool = False,
        min_codes: int = 1,
    ) -> "ICD10Validator":
        if cdc_path.exists():
            return cls.from_cdc_file(cdc_path, strict=strict, min_codes=min_codes)
        if strict:
            raise FileNotFoundError(
                f"Required official ICD-10-CM codebook not found at {cdc_path} (strict mode forbids cache/syntax fallback). "
                "Run: python scripts/download_icd10_codebook.py"
            )
        if cache_path.exists():
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data:
                    return cls(codes=data, source="nlm_verified_cache")
            except Exception as exc:
                log.warning(f"Could not read ICD-10 cache {cache_path}: {exc}")
        return cls(codes={}, source="syntax_only")

    def validate(self, code: str) -> Dict[str, Any]:
        norm = normalize_icd10(code)
        syntax_ok = bool(norm and ICD10_CM_REGEX.match(norm))
        if not syntax_ok:
            return {
                "code": norm,
                "syntax_valid": False,
                "in_official_codebook": False,
                "official_description": None,
                "status": "invalid_syntax",
            }
        if not self.has_codebook:
            return {
                "code": norm,
                "syntax_valid": True,
                "in_official_codebook": None,
                "official_description": None,
                "status": "syntax_only",
            }
        desc = self.codes.get(norm)
        if desc is not None:
            return {
                "code": norm,
                "syntax_valid": True,
                "in_official_codebook": True,
                "official_description": desc,
                "status": "verified",
            }
        return {
            "code": norm,
            "syntax_valid": True,
            "in_official_codebook": False,
            "official_description": None,
            "status": "invalid_code",
        }

    def annotate_diagnoses(self, diagnoses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Non-destructively annotate LLM-emitted diagnosis dicts with ICD-10 check fields."""
        out: List[Dict[str, Any]] = []
        for dx in diagnoses:
            item = dict(dx)
            raw_code = str(item.get("icd10") or "")
            if raw_code:
                res = self.validate(raw_code)
                item["icd10"] = res["code"] or raw_code
                item["icd10_status"] = res["status"]
                if res["official_description"]:
                    item["icd10_official_desc"] = res["official_description"]
            out.append(item)
        return out


def verify_codes_via_nlm(
    codes: Iterable[str],
    cache_path: Path = DEFAULT_CACHE_PATH,
    timeout_s: float = 10.0,
) -> Dict[str, Optional[str]]:
    """
    Verify unique ICD-10-CM codes against the official NLM ClinicalTables REST API
    and cache valid code -> official description mappings locally.
    """
    cache: Dict[str, str] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    results: Dict[str, Optional[str]] = {}
    unique_codes = sorted({normalize_icd10(c) for c in codes if is_valid_syntax(c)})
    missing = [c for c in unique_codes if c not in cache]

    if missing:
        with httpx.Client(timeout=timeout_s, headers={"User-Agent": "ClinicalCDS-Edu/1.0"}) as client:
            for code in missing:
                try:
                    resp = client.get(
                        NLM_ICD10_API,
                        params={"sf": "code", "df": "code,name", "terms": code, "maxList": 5},
                    )
                    resp.raise_for_status()
                    payload = resp.json()
                    rows = payload[3] if len(payload) >= 4 and isinstance(payload[3], list) else []
                    matched_desc: Optional[str] = None
                    for row in rows:
                        if len(row) >= 2 and normalize_icd10(str(row[0])) == code:
                            matched_desc = str(row[1])
                            break
                    if matched_desc:
                        cache[code] = matched_desc
                    results[code] = matched_desc
                except Exception as exc:
                    log.warning(f"NLM ICD-10 lookup failed for {code}: {exc}")
                    results[code] = None

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(dict(sorted(cache.items())), indent=2), encoding="utf-8")

    for code in unique_codes:
        if code not in results:
            results[code] = cache.get(code)
    return results
