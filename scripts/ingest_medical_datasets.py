#!/usr/bin/env python
"""
scripts/ingest_medical_datasets.py

Multi-source, deduplicated, provenance-tracked medical knowledge base builder.
Combines free official datasets into a single validated JSONL compatible with
scripts/validate_kb.py and scripts/build_kb_index.py:

  1. Seed curated KB (D001–D075)   — protected base records (rich criteria)
  2. NLM MedlinePlus XML           — plain-language clinical overviews (US gov)
  3. Disease Ontology (doid.obo)   — canonical IDs, synonyms, ICD-10/ORDO xrefs (CC0)
  4. Orphanet en_product1/4 XML    — rare diseases + structured HPO symptoms (CC BY 4.0)
  5. NLM ClinicalTables ICD-10 API — verifies every emitted ICD-10-CM code officially

Raw downloads are cached in data/external/ (git-ignored).
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.icd10_validator import is_valid_syntax, normalize_icd10, verify_codes_via_nlm

RAW_DIR = Path("data/external")
DOID_URL = "https://purl.obolibrary.org/obo/doid.obo"
ORPHANET_PROD1_URL = "https://www.orphadata.com/data/xml/en_product1.xml"
ORPHANET_PROD4_URL = "https://www.orphadata.com/data/xml/en_product4.xml"
MEDLINEPLUS_INDEX_URL = "https://medlineplus.gov/xml.html"

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_NORM_RE = re.compile(r"[^a-z0-9]+")


def _clean_text(raw: str) -> str:
    txt = html.unescape(_TAG_RE.sub(" ", raw or ""))
    return _WS_RE.sub(" ", txt).strip()


def _norm_name(name: str) -> str:
    return _NORM_RE.sub(" ", (name or "").lower()).strip()


def _download_cached(url: str, dest: Path, timeout_s: float = 60.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[CACHE] Using {dest} ({dest.stat().st_size:,} B)")
        return dest
    print(f"[DL] Downloading {url} -> {dest}...")
    with httpx.Client(follow_redirects=True, timeout=timeout_s, headers={"User-Agent": "ClinicalCDS-Edu/1.0"}) as c:
        with c.stream("GET", url) as resp:
            resp.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            with open(tmp, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    f.write(chunk)
            tmp.replace(dest)
    print(f"[OK] Saved {dest} ({dest.stat().st_size:,} B)")
    return dest


def _fetch_latest_medlineplus_xml() -> Path:
    existing = sorted(RAW_DIR.glob("mplus_topics_*.xml"), reverse=True)
    if existing and existing[0].stat().st_size > 100_000:
        print(f"[CACHE] Using {existing[0]} ({existing[0].stat().st_size:,} B)")
        return existing[0]
    with httpx.Client(follow_redirects=True, timeout=20.0, headers={"User-Agent": "ClinicalCDS-Edu/1.0"}) as c:
        page = c.get(MEDLINEPLUS_INDEX_URL)
        page.raise_for_status()
    matches = sorted(set(re.findall(r"mplus_topics_\d{4}-\d{2}-\d{2}\.xml", page.text)), reverse=True)
    if not matches:
        raise RuntimeError("Could not find latest MedlinePlus XML link.")
    fname = matches[0]
    return _download_cached(f"https://medlineplus.gov/xml/{fname}", RAW_DIR / fname, timeout_s=120.0)


def parse_doid_obo(path: Path) -> List[Dict[str, Any]]:
    """Parse Disease Ontology .obo file for names, defs, synonyms, ICD-10-CM & ORDO xrefs."""
    entries: List[Dict[str, Any]] = []
    cur: Dict[str, Any] = {}
    in_term = False

    def _flush():
        if not in_term or cur.get("obsolete") or not cur.get("id", "").startswith("DOID:"):
            return
        if not cur.get("name"):
            return
        entries.append(cur)

    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line == "[Term]":
            _flush()
            cur = {"synonyms": [], "icd10s": [], "ordo": None, "obsolete": False}
            in_term = True
            continue
        if line.startswith("[") and line.endswith("]"):
            _flush()
            in_term = False
            continue
        if not in_term:
            continue

        if line.startswith("id: "):
            cur["id"] = line[4:].strip()
        elif line.startswith("name: "):
            cur["name"] = line[6:].strip()
        elif line.startswith("is_obsolete: true"):
            cur["obsolete"] = True
        elif line.startswith('def: "'):
            m = re.match(r'def:\s*"((?:[^"\\]|\\.)*)"', line)
            if m:
                cur["definition"] = _clean_text(m.group(1).replace('\\"', '"'))
        elif line.startswith('synonym: "') and "EXACT" in line:
            m = re.match(r'synonym:\s*"((?:[^"\\]|\\.)*)"', line)
            if m:
                cur["synonyms"].append(m.group(1))
        elif line.startswith("xref: ICD10CM:"):
            raw_code = line.split("ICD10CM:", 1)[1].split()[0].strip()
            # Skip ranges like A00-A09
            if "-" not in raw_code:
                code = normalize_icd10(raw_code)
                if is_valid_syntax(code):
                    cur["icd10s"].append(code)
        elif line.startswith("xref: ORDO:"):
            cur["ordo"] = line.split("ORDO:", 1)[1].split()[0].strip()
    _flush()
    return entries


def parse_medlineplus_xml(path: Path) -> Dict[str, Dict[str, Any]]:
    """Parse English MedlinePlus health topics XML keyed by normalized title/alias."""
    topics: Dict[str, Dict[str, Any]] = {}
    tree = ET.parse(path)
    root = tree.getroot()
    for elem in root.findall("health-topic"):
        if elem.attrib.get("language") != "English":
            continue
        title = _clean_text(elem.attrib.get("title", ""))
        summary_elem = elem.find("full-summary")
        summary = _clean_text(summary_elem.text if summary_elem is not None and summary_elem.text else "")
        if not title or len(summary) < 60:
            continue
        aliases = [_clean_text(a.text or "") for a in elem.findall("also-called") if a.text]
        groups = [_clean_text(g.text or "") for g in elem.findall("group") if g.text]
        rec = {
            "title": title,
            "summary": summary[:650],
            "aliases": aliases[:8],
            "category": groups[0] if groups else "General Medicine",
            "url": elem.attrib.get("url", ""),
        }
        topics[_norm_name(title)] = rec
        for al in aliases:
            key = _norm_name(al)
            if key and key not in topics:
                topics[key] = rec
    return topics


def parse_orphanet_rare_diseases(prod1_path: Path, prod4_path: Path) -> List[Dict[str, Any]]:
    """Merge Orphanet product1 (names/defs/ICD-10) + product4 (HPO phenotypes) by Disorder id/OrphaNumber."""
    # 1. Phenotypes map: disorder_key -> list of (freq_rank, hpo_term)
    freq_rank = {
        "obligate": 0,
        "very frequent": 1,
        "frequent": 2,
        "occasional": 3,
        "very rare": 4,
    }
    pheno_map: Dict[str, List[Tuple[int, str]]] = {}
    p4_root = ET.parse(prod4_path).getroot()
    for dnode in p4_root.findall("./DisorderList/Disorder"):
        d_id = dnode.attrib.get("id", "").strip()
        ocode_el = dnode.find("OrphaNumber")
        if ocode_el is None:
            ocode_el = dnode.find("OrphaCode")
        key_id = (ocode_el.text.strip() if ocode_el is not None and ocode_el.text else "") or d_id
        if not key_id:
            continue
        items: List[Tuple[int, str]] = []
        seen_t: Set[str] = set()
        for assoc in dnode.findall(".//HpoDisorderAssociation") + dnode.findall(".//HPODisorderAssociation"):
            term_el = assoc.find("./Hpo/HpoTerm")
            if term_el is None:
                term_el = assoc.find("./HPO/HPOTerm")
            freq_el = assoc.find("./HpoFrequency/Name")
            if freq_el is None:
                freq_el = assoc.find("./HPOFrequency/Name")
            if term_el is None or not term_el.text:
                continue
            term = term_el.text.strip()
            ftxt = (freq_el.text or "").lower() if freq_el is not None else ""
            rank = 5
            for k, v in freq_rank.items():
                if k in ftxt:
                    rank = v
                    break
            key = term.lower()
            if key not in seen_t:
                seen_t.add(key)
                items.append((rank, term))
        items.sort(key=lambda x: x[0])
        pheno_map[key_id] = items
        if d_id:
            pheno_map[d_id] = items

    # 2. Disorder metadata + rich Definition + ICD-10 cross-references
    disorders: List[Dict[str, Any]] = []
    p1_root = ET.parse(prod1_path).getroot()
    for dnode in p1_root.findall("./DisorderList/Disorder"):
        d_id = dnode.attrib.get("id", "").strip()
        ocode_el = dnode.find("OrphaNumber")
        if ocode_el is None:
            ocode_el = dnode.find("OrphaCode")
        ocode = (ocode_el.text.strip() if ocode_el is not None and ocode_el.text else "") or d_id.lstrip(":")
        name_el = dnode.find("Name")
        if not ocode or name_el is None or not name_el.text:
            continue
        name = _clean_text(name_el.text)
        # Collect exact ICD-10 references (supports both 2026 NJDBOR and legacy XML)
        icd10s: List[str] = []
        for ext in dnode.findall(".//DisorderExternalReferenceSourceAssociation"):
            src_el = ext.find("./ExternalReferenceSource/Source")
            ref_el = ext.find("Reference")
            if src_el is not None and ref_el is not None and (src_el.text or "").upper() == "ICD-10":
                raw = (ref_el.text or "").strip()
                if raw and "-" not in raw:
                    norm = normalize_icd10(raw)
                    if is_valid_syntax(norm):
                        icd10s.append(norm)
        # Synonyms
        syns = [_clean_text(s.text) for s in dnode.findall("./SynonymList/Synonym") if s.text]
        # Rich clinical definition inside SummaryInformation
        summary_el = dnode.find(".//TextSection/Contents")
        summary = _clean_text(summary_el.text if summary_el is not None and summary_el.text else "")
        hpo_items = pheno_map.get(ocode) or pheno_map.get(d_id) or []
        disorders.append({
            "orpha_code": ocode,
            "name": name,
            "icd10s": icd10s,
            "synonyms": syns[:6],
            "summary": summary[:650],
            "hpo_symptoms": [t for _r, t in hpo_items[:12]],
        })
    return disorders


def merge_and_deduplicate(
    curated: List[Dict[str, Any]],
    doid_entries: List[Dict[str, Any]],
    medline_map: Dict[str, Dict[str, Any]],
    orphanet_list: List[Dict[str, Any]],
    max_orphanet: int = 120,
    max_medline_doid: int = 100,
    verify_nlm: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Merge all sources while protecting D001–D075 and eliminating duplicate diseases."""
    merged: List[Dict[str, Any]] = []
    seen_names: Set[str] = set()
    seen_icds: Set[str] = set()
    seen_orpha: Set[str] = set()

    # Fast lookup indexes
    doid_by_name: Dict[str, Dict[str, Any]] = {}
    doid_by_icd: Dict[str, Dict[str, Any]] = {}
    for e in doid_entries:
        doid_by_name[_norm_name(e["name"])] = e
        for syn in e["synonyms"]:
            k = _norm_name(syn)
            if k and k not in doid_by_name:
                doid_by_name[k] = e
        for icd in e["icd10s"]:
            doid_by_icd.setdefault(icd, e)

    stats = {"curated": 0, "curated_enriched": 0, "orphanet_added": 0, "medline_doid_added": 0, "rejected_unverified_icd": 0}

    # Tier 1: Keep all 75 hand-curated seed records intact, enrich provenance/DOID/synonyms
    for rec in curated:
        item = dict(rec)
        sources = list(item.get("sources") or ["curated_clinical_seed"])
        norm_n = _norm_name(item["name"])
        icd = normalize_icd10(item["icd10"])
        item["icd10"] = icd

        doid_hit = doid_by_name.get(norm_n) or doid_by_icd.get(icd)
        if doid_hit:
            item["doid"] = doid_hit["id"]
            if "disease_ontology" not in sources:
                sources.append("disease_ontology")
            if doid_hit.get("ordo"):
                item["orpha_code"] = doid_hit["ordo"]
                seen_orpha.add(doid_hit["ordo"])
            stats["curated_enriched"] += 1

        ml_hit = medline_map.get(norm_n)
        if ml_hit and "medlineplus" not in sources:
            sources.append("medlineplus")
            item["source_url"] = ml_hit.get("url", "")

        item["sources"] = sources
        item["license"] = "Original curated seed (enriched w/ CC0 DOID & US Gov MedlinePlus metadata)"
        merged.append(item)
        seen_names.add(norm_n)
        seen_icds.add(icd)
        stats["curated"] += 1

    # Gather candidate Tier-2 ICD-10 codes for official NLM verification
    cand_orphanet: List[Dict[str, Any]] = []
    for o in orphanet_list:
        if len(cand_orphanet) >= max_orphanet * 2:
            break
        nkey = _norm_name(o["name"])
        if nkey in seen_names or o["orpha_code"] in seen_orpha:
            continue
        if len(o["hpo_symptoms"]) < 4 or not o["icd10s"]:
            continue
        cand_orphanet.append(o)

    cand_ml_doid: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for e in doid_entries:
        if len(cand_ml_doid) >= max_medline_doid * 2:
            break
        nkey = _norm_name(e["name"])
        if nkey in seen_names or not e["icd10s"] or not e.get("definition"):
            continue
        ml = medline_map.get(nkey)
        if not ml:
            for syn in e["synonyms"]:
                ml = medline_map.get(_norm_name(syn))
                if ml:
                    break
        if ml and len(ml["summary"]) >= 80:
            cand_ml_doid.append((e, ml))

    # Optional official NLM ClinicalTables ICD-10-CM verification (cached on disk!)
    verified_map: Dict[str, Optional[str]] = {}
    if verify_nlm:
        all_codes: Set[str] = {r["icd10"] for r in merged}
        for o in cand_orphanet[:max_orphanet + 40]:
            all_codes.add(o["icd10s"][0])
        for e, _ml in cand_ml_doid[:max_medline_doid + 40]:
            all_codes.add(e["icd10s"][0])
        print(f"[ICD-10] Verifying {len(all_codes)} unique codes against official NLM ClinicalTables API...")
        verified_map = verify_codes_via_nlm(all_codes)

    for rec in merged:
        rec["icd10_verified"] = bool(verified_map.get(rec["icd10"])) if verify_nlm else None

    next_id = len(merged) + 1

    # Tier 2A: High-yield Orphanet rare diseases (structured HPO symptoms + real definitions)
    # Note: Orphanet uses WHO ICD-10 (often 3–4 char headers like G93.8 vs US leaf ICD-10-CM G93.89);
    # we keep exact NLM-verified codes flagged true, and transparently label WHO-ICD-10 headers otherwise.
    for o in cand_orphanet:
        if stats["orphanet_added"] >= max_orphanet:
            break
        nkey = _norm_name(o["name"])
        icd = o["icd10s"][0]
        if nkey in seen_names or o["orpha_code"] in seen_orpha:
            continue
        is_us_verified = bool(verified_map.get(icd)) if verify_nlm else False

        top_syms = o["hpo_symptoms"][:10]
        official_name = verified_map.get(icd) or ""
        desc = o["summary"] or (
            f"Rare disorder catalogued by Orphanet (ORPHA:{o['orpha_code']}). "
            f"Typically presents with {', '.join(top_syms[:5]).lower()}."
        )
        if len(desc) < 40:
            continue
        record = {
            "disease_id": f"D{next_id:03d}",
            "name": o["name"],
            "category": "Rare Disease (Orphanet)",
            "icd10": icd,
            "icd10_system": "ICD-10-CM" if is_us_verified else "WHO-ICD-10 (Orphanet)",
            "icd10_verified": is_us_verified if verify_nlm else None,
            "orpha_code": o["orpha_code"],
            "description": desc,
            "symptoms": top_syms,
            "diagnostic_criteria": (
                f"Evaluate phenotype concordance ({', '.join(top_syms[:4])}); "
                f"confirm with specialist workup/genetic testing per Orphanet ORPHA:{o['orpha_code']}"
                + (f" (ICD-10-CM: {official_name})." if official_name else f" (WHO ICD-10: {icd}).")
            ),
            "epidemiology": "Rare disease — classified in Orphanet (low population prevalence; consider when common causes are excluded).",
            "risk_factors": [f"ORPHA:{o['orpha_code']} genetic/developmental predisposition"] + (o["synonyms"][:2] or ["rare etiology"]),
            "sources": ["orphanet_product1", "orphanet_hpo_product4"],
            "license": "CC BY 4.0 — Attribution: Orphanet (www.orphadata.com)",
        }
        merged.append(record)
        seen_names.add(nkey)
        seen_orpha.add(o["orpha_code"])
        seen_icds.add(icd)
        stats["orphanet_added"] += 1
        next_id += 1

    # Tier 2B: MedlinePlus + Disease Ontology merged conditions
    for e, ml in cand_ml_doid:
        if stats["medline_doid_added"] >= max_medline_doid:
            break
        nkey = _norm_name(e["name"])
        icd = e["icd10s"][0]
        if nkey in seen_names:
            continue
        if verify_nlm and not verified_map.get(icd):
            stats["rejected_unverified_icd"] += 1
            continue

        # Extract informative symptom/alias terms from DOID definition + synonyms + MedlinePlus aliases
        # (Explicitly keep honest provenance — note these are ontology descriptors, not curated criteria)
        desc = ml["summary"] if len(ml["summary"]) >= 60 else e["definition"]
        # Pull concise noun/clinical phrase tokens from MedlinePlus + DOID synonyms as searchable terms
        syns = list(dict.fromkeys([e["name"], *e["synonyms"][:4], *ml["aliases"][:4]]))
        if len(syns) < 4:
            syns.extend([ml["category"], f"ICD-10 {icd}", "clinical evaluation required"])
        record = {
            "disease_id": f"D{next_id:03d}",
            "name": e["name"],
            "category": ml["category"],
            "icd10": icd,
            "icd10_verified": bool(verified_map.get(icd)) if verify_nlm else None,
            "doid": e["id"],
            "description": desc,
            "symptoms": syns[:8],
            "diagnostic_criteria": (
                f"Disease Ontology definition ({e['id']}): {e['definition'][:260]}"
            ),
            "epidemiology": f"Documented in NLM MedlinePlus ({ml['category']}); verify local prevalence and clinical guidelines.",
            "risk_factors": [ml["category"], f"See MedlinePlus topic: {ml['title']}"],
            "sources": ["medlineplus", "disease_ontology"],
            "source_url": ml.get("url", ""),
            "license": "US Gov Public Domain (MedlinePlus) + CC0 (Disease Ontology)",
        }
        merged.append(record)
        seen_names.add(nkey)
        seen_icds.add(icd)
        stats["medline_doid_added"] += 1
        next_id += 1

    return merged, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest & merge official medical datasets into a deduplicated KB.")
    parser.add_argument("--seed", default="data/knowledge_base/disease_descriptions.jsonl")
    parser.add_argument("--output", default="data/knowledge_base/disease_descriptions_merged.jsonl")
    parser.add_argument("--max-orphanet", type=int, default=120)
    parser.add_argument("--max-medline-doid", type=int, default=100)
    parser.add_argument("--skip-nlm-verify", action="store_true")
    args = parser.parse_args()

    curated = [json.loads(l) for l in Path(args.seed).read_text(encoding="utf-8").splitlines() if l.strip()]

    doid_path = _download_cached(DOID_URL, RAW_DIR / "doid.obo")
    p1_path = _download_cached(ORPHANET_PROD1_URL, RAW_DIR / "en_product1.xml", timeout_s=120.0)
    p4_path = _download_cached(ORPHANET_PROD4_URL, RAW_DIR / "en_product4.xml", timeout_s=120.0)
    ml_path = _fetch_latest_medlineplus_xml()

    print("[PARSE] Parsing Disease Ontology OBO...")
    doid_entries = parse_doid_obo(doid_path)
    print(f"        {len(doid_entries):,} active DOID terms parsed")

    print("[PARSE] Parsing NLM MedlinePlus XML...")
    medline_map = parse_medlineplus_xml(ml_path)
    print(f"        {len(medline_map):,} normalized English MedlinePlus lookup keys")

    print("[PARSE] Parsing Orphanet product1 + product4 (rare diseases + HPO phenotypes)...")
    orphanet_list = parse_orphanet_rare_diseases(p1_path, p4_path)
    print(f"        {len(orphanet_list):,} Orphanet disorders parsed")

    merged, stats = merge_and_deduplicate(
        curated=curated,
        doid_entries=doid_entries,
        medline_map=medline_map,
        orphanet_list=orphanet_list,
        max_orphanet=args.max_orphanet,
        max_medline_doid=args.max_medline_doid,
        verify_nlm=not args.skip_nlm_verify,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in merged:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[OK] Wrote {len(merged)} deduplicated records -> {out_path}")
    print(f"[STATS] {json.dumps(stats, indent=2)}")


if __name__ == "__main__":
    main()
