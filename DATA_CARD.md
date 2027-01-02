# Data Card — Curated & Multi-Source Clinical Knowledge Base (`269` Diseases)

## 1. Summary
This project maintains two validated, pickle-free disease knowledge base files under `data/knowledge_base/`:
- **`disease_descriptions.jsonl` (`75` diseases):** Hand-curated core emergency & internal medicine conditions across 13 specialties.
- **`disease_descriptions_merged.jsonl` (`269` diseases — active in `.env`):** Deduplicated union of the 75 curated seed records plus **120 Orphanet rare diseases** (with structured HPO phenotypes) and **74 MedlinePlus + Disease Ontology** merged common conditions.

All records are formatted as **1 disease = 1 logical JSONL card** and validated against `scripts/validate_kb.py` (`0` errors) plus the **official US CMS FY 2027 ICD-10-CM codebook (`74,465` billable codes)**.

## 2. Official Data Sources & Licensing
| Source | Records Contributed | Role | License / Attribution |
|---|---:|---|---|
| **Original curated clinical seed (`D001–D075`)** | `75` (`46` enriched w/ DOID/MedlinePlus) | Core ER/internal medicine criteria & differentials | Project repository |
| **Orphanet (`en_product1.xml` + `en_product4.xml`, NJDBOR 2026)** | `120` | Rare disorders, definitions & ranked HPO symptom phenotypes | **CC BY 4.0** — Attribution: *Orphanet (www.orphadata.com)* |
| **NLM MedlinePlus Health Topics XML (`2026-12-30`)** | `74` *(merged w/ DOID)* | Plain-language clinical overviews & consumer aliases | US Government Public Domain (NLM/NIH) |
| **Human Disease Ontology (`doid.obo`)** | Enriched `46` seed + `74` merged | Canonical `DOID:` identifiers, exact synonyms & ICD-10 xrefs | **CC0 1.0** |
| **CMS FY 2027 ICD-10-CM Code Descriptions** | `74,465` billable codes *(validation only)* | Strict offline verification of US ICD-10-CM codes | US Government Public Domain (CMS/CDC) |

*Note: Raw XML/OBO/TXT downloads are cached under git-ignored `data/external/` so the repository stays lean and reproducible via `scripts/ingest_medical_datasets.py` and `scripts/download_icd10_codebook.py`.*

## 3. ICD-10-CM Verification Audit (FY 2027 Official Codebook)
- **Codebook file:** `data/external/icd10cm_codes.txt` (`74,465` codes, SHA-256 prefix `7fcaaae041a029fc`)
- **US `ICD-10-CM` records (`200 / 200` = `100%` verified):** Stage 7 audit caught and updated **5 outdated/retired codes** in the original seed that syntax regex alone missed:
  - `D016` Ventricular Tachycardia: `I47.2` → `I47.20`
  - `D037` Status Epilepticus: `G41.9` → `G40.901`
  - `D039` Multiple Sclerosis: `G35` → `G35.D`
  - `D057` Thyroid Storm: `E05.50` → `E05.91`
  - `D068` Thrombotic Thrombocytopenic Purpura: `M31.1` → `M31.19`
- **Orphanet WHO `ICD-10` headers (`69` records):** Orphanet maps rare disorders to international WHO `ICD-10` 3–4 character headers (e.g., `G93.8`, `E75.2`) rather than US billable leaf codes. These are explicitly tagged `"icd10_system": "WHO-ICD-10 (Orphanet)"` and never falsely marked as US `ICD-10-CM` verified.

## 4. Evaluation Datasets (Synthetic — Zero Real Patient Data)
| File | Cases | Purpose |
|---|---:|---|
| `data/raw/case_reports.jsonl` | Synthetic vignettes | Smoke tests & API examples |
| `data/eval/hard_paraphrase_cases.jsonl` | `18` | Paraphrased patient/colloquial wording avoiding exact KB keywords |
| `data/eval/mimic_cases.jsonl` | `16` | Head-to-head overlapping clinical mimics (`expected_id` + `hard_mimic_ids[]`) |

## 5. Quality Controls, Deduplication & Index Artifacts
- **Entity resolution:** Normalizes names/synonyms and matches across `ICD-10-CM`, `DOID`, and `ORPHAcode`; curated `D001–D075` entries are protected and never duplicated or overwritten.
- **Data-quality CI gate:** `scripts/validate_kb.py --input data/knowledge_base/disease_descriptions_merged.jsonl --verify-cdc` enforces JSONL syntax, unique IDs/names, UTF-8 cleanliness (mojibake check), minimum symptom/description lengths, and strict FY 2027 ICD-10-CM lookup.
- **Zero-pickle index formats:** `tfidf_matrix.npz`, `vectorizer.json`, `bm25_index.json`, `embeddings.npy` (`269 × 3072` float32), `embeddings_meta.json` (SHA-256 content hashes + model ID + dimension), `diseases.json`, `index_config.json`. Atomic writes (`tmp → os.replace`) prevent partial corruption.

## 6. Known Data Limitations & Biases
- **Coverage:** `269` diseases is strong for a prototype spanning common emergencies + rare disorders, but far smaller than the full `74,465`-code ICD-10-CM universe.
- **Source style mismatch:** Curated seed entries carry clinician-level lab cutoffs (`ST elevation ≥ 1 mm`), whereas MedlinePlus entries are written for patients in plain English and Orphanet entries list HPO phenotype terms.
- **Geographic / coding skew:** US ICD-10-CM and English-only sources; prevalence and guideline workups vary across countries.
- **No real EHR noise:** None of the eval sets reflect missing values, typos from voice dictation, conflicting labs, or multimorbid elderly inpatient charts.
