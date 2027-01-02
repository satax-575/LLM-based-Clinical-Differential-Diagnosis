#!/usr/bin/env python
"""
scripts/download_icd10_codebook.py

Downloads and extracts the official US CMS/CDC ICD-10-CM billable code descriptions
into data/external/icd10cm_codes.txt (+ metadata JSON with SHA-256 checksum).

Strict fail-fast behavior (no silent fallbacks):
  - Exits non-zero on HTTP error, ZIP corruption, missing codes file, or < 50,000 codes.
  - Writes atomically via temp files + os.replace() so partial files never survive.

Default release: FY 2027 (effective Oct 1, 2026 - Sep 30, 2027).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.icd10_validator import ICD10_CM_REGEX, normalize_icd10

DEFAULT_URL = "https://www.cms.gov/files/zip/2027-code-descriptions-tabular-order.zip"
DEFAULT_OUT = Path("data/external/icd10cm_codes.txt")
DEFAULT_META = Path("data/external/icd10cm_meta.json")
MIN_EXPECTED_CODES = 50_000


def _parse_order_or_codes_file(zf: zipfile.ZipFile) -> tuple[str, Dict[str, str]]:
    """
    Pick the canonical `icd10cm_codes_YYYY.txt` file inside the official CMS/CDC ZIP
    and parse lines as `CODE  DESCRIPTION`.
    """
    names = zf.namelist()
    candidates = [
        n for n in names
        if re.search(r"icd10cm[_-]?codes[_-]?\d{4}\.txt$", n, re.I)
        and "addenda" not in n.lower()
    ]
    if not candidates:
        raise ValueError(f"Could not find icd10cm_codes_YYYY.txt in ZIP. Found: {names[:15]}")
    target = candidates[0]

    codes: Dict[str, str] = {}
    with zf.open(target) as raw_f:
        for line_bytes in raw_f:
            line = line_bytes.decode("utf-8", errors="strict").strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            code = normalize_icd10(parts[0])
            desc = parts[1].strip()
            if ICD10_CM_REGEX.match(code) and desc:
                codes[code] = desc

    if len(codes) < MIN_EXPECTED_CODES:
        raise ValueError(
            f"Parsed only {len(codes):,} codes from {target} (expected >= {MIN_EXPECTED_CODES:,}). "
            "Refusing to write an incomplete codebook."
        )
    return target, codes


def download_codebook(
    url: str = DEFAULT_URL,
    output_path: Path = DEFAULT_OUT,
    meta_path: Path = DEFAULT_META,
    timeout_s: float = 60.0,
) -> Dict[str, object]:
    """Download official ZIP, verify integrity & count, and write atomically."""
    print(f"[DL] Fetching official ICD-10-CM codebook: {url}")
    with httpx.Client(
        follow_redirects=True,
        timeout=timeout_s,
        headers={"User-Agent": "ClinicalCDS-Edu/1.0"},
    ) as client:
        resp = client.get(url)
        resp.raise_for_status()
        zip_bytes = resp.content

    if len(zip_bytes) < 500_000:
        raise ValueError(f"Downloaded ZIP unexpectedly small ({len(zip_bytes):,} B); aborting.")

    zip_sha256 = hashlib.sha256(zip_bytes).hexdigest()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        member_name, codes = _parse_order_or_codes_file(zf)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".txt.tmp")
    with open(tmp_out, "w", encoding="utf-8") as f:
        for code in sorted(codes):
            f.write(f"{code}\t{codes[code]}\n")
    os.replace(tmp_out, output_path)

    file_sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    meta = {
        "source_url": url,
        "zip_member": member_name,
        "code_count": len(codes),
        "zip_sha256": zip_sha256,
        "codes_file_sha256": file_sha256,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_meta, meta_path)

    print(f"[OK] Extracted {len(codes):,} official ICD-10-CM codes from '{member_name}'")
    print(f"[OK] Output: {output_path.resolve()} (sha256={file_sha256[:16]}...)")
    for sample in ("I21.9", "I60.9", "U07.1", "E10.10", "K35.80"):
        print(f"     Sample {sample:7s} -> {codes.get(sample, 'MISSING!')}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official CMS/CDC ICD-10-CM codebook (strict).")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    parser.add_argument("--meta", default=str(DEFAULT_META))
    args = parser.parse_args()
    download_codebook(url=args.url, output_path=Path(args.output), meta_path=Path(args.meta))


if __name__ == "__main__":
    main()
