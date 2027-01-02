# Model Card — LLM-based Clinical Differential Diagnosis (Cloud-Only v3.0)

> **Clinical Safety Notice:** This software is an **educational / research Clinical Decision Support (CDS) prototype**. It is **NOT** a medical device, **NOT** FDA-cleared/CE-marked/CDSCO-approved, and **NOT** HIPAA-compliant on free-tier cloud APIs. Never enter identifiable patient data (PHI) or use outputs for real patient diagnosis or treatment.

## 1. System Overview & Architecture
A zero-GPU, cloud-orchestrated Clinical Decision Support backend wrapping three OpenAI-compatible free-tier cloud LLM providers behind strict input validation, safe text normalization, RAG retrieval, and official FY 2027 ICD-10-CM code verification:

- **Primary LLM (Tier 1):** `groq` — `openai/gpt-oss-120b` (temperature `0.1`, `max_tokens=4096`)
- **2nd Fallback LLM (Tier 2):** `gemini` — `gemini-3.5-flash-lite`
- **3rd Fallback LLM (Tier 3):** `openrouter` — `nvidia/nemotron-3-ultra-550b-a55b:free`
- **Dense Embedding Model:** Google `models/gemini-embedding-001` (`3072`-dim L2-normalized vectors, SHA-256 cached)
- **Retrieval Layer:** Hybrid Okapi BM25 (`k1=1.5`, `b=0.75`) + Dense Gemini cosine similarity fused via weighted Reciprocal Rank Fusion (`rrf_k=60`, `sparse_weight=0.7`, `dense_weight=1.5`)
- **Code Verification Layer:** Official US CMS FY 2027 ICD-10-CM codebook (`74,465` billable codes, strict fail-fast mode in `ENV=prod` or when `ICD10_REQUIRE_CODEBOOK=true`)

## 2. Intended Use & Out-of-Scope Uses
### Intended Use
- Engineering education on production LLM/RAG architecture (failover, hybrid search, validation, security, observability).
- Benchmarking differential diagnosis formatting, retrieval separation, and ICD-10-CM grounding on **synthetic, de-identified clinical vignettes**.

### Out-of-Scope / Prohibited Uses
- Direct clinical care, triage, prescribing, or emergency decision-making.
- Processing real protected health information (PHI) on free-tier APIs without signed Business Associate Agreements (BAAs).
- Treating LLM qualitative labels (`"high"`, `"moderate"`, `"low"`) as calibrated statistical probabilities.

## 3. Evaluation Results (Real Measured Benchmarks)

### A. Retrieval Scaling — 18 Hard Paraphrased Cases (`75 → 269` diseases)
| Retriever | Top-1 (75 dx) | Top-1 (269 dx) | Top-5 (269 dx) | MRR (269 dx) |
|---|---:|---:|---:|---:|
| TF-IDF (baseline) | 38.9% | 27.8% | 61.1% | 0.419 |
| BM25 (`k1=1.5, b=0.75`) | 44.4% | 33.3% | 66.7% | 0.467 |
| Dense (`gemini-embedding-001`) | 100.0% | 100.0% | 100.0% | 1.000 |
| **Hybrid RRF (0.7 / 1.5, `k=60`)** | **83.3%** | **83.3%** | **94.4%** | **0.883** |

*Live Gemini query embedding latency: `p50 ≈ 1,045 ms`, `p95 ≈ 1,402 ms`.*

### B. Overlapping-Mimic Separation — 16 Head-to-Head Cases (`269` diseases)
| Retriever | Top-1 | Top-3 | Top-5 | MRR | Beat All Hard Mimics |
|---|---:|---:|---:|---:|---:|
| TF-IDF (baseline) | 75.0% | 87.5% | 93.8% | 0.839 | 81.2% (13/16) |
| **Hybrid RRF (live)** | **100.0%** | **100.0%** | **100.0%** | **1.000** | **100.0% (16/16)** |

### C. End-to-End 2×2 Ablation — 6 Hard Paraphrased Cases (`269` diseases)
| Configuration | Top-1 | Parse Rate | Cached NLM ICD-10 Hit | Mean Latency |
|---|---:|---:|---:|---:|
| Direct + TF-IDF | 100.0% | 100.0% | 33.3% | 5.42s |
| Direct + Hybrid RRF | 100.0% | 100.0% | 63.3% | 9.02s |
| CoT + TF-IDF | 100.0% | 100.0% | 36.7% | 13.25s |
| CoT + Hybrid RRF | 100.0% | 100.0% | 53.3% | 12.09s |

### D. Strict FY 2027 ICD-10-CM Audit — Live CoT + Hybrid (8 Mimic Cases, 40 Emitted Codes)
- **Parse success:** `100.0%` (`8/8`)
- **Mean latency:** `7.43s` (including automatic `groq 429 → gemini` failover)
- **String-matched Top-1:** `87.5%` (`7/8`; `M05` returned more-specific *"`Neisseria meningitidis` meningitis"*, missed by substring matcher for `"Bacterial Meningitis"` — `8/8` clinically correct on inspection)
- **Official FY 2027 billable ICD-10-CM verified:** **`35 / 40 (87.5%)`**
- **Flagged non-billable parent/incomplete codes (`5/40`):** `I71.2`, `I31.3`, `S27.81`, `S22.5`, `I26.9` *(all syntactically valid regex matches, caught only by the real `74,465`-code CMS codebook!)*

## 4. Known Limitations & Failure Modes
1. **Non-billable parent ICD-10-CM codes:** Cloud LLMs occasionally emit valid-looking 3–4 character parent headers (e.g., `I26.9` instead of `I26.99`) or omit 7th-character trauma extensions (`A`/`D`/`S`). Strict FY 2027 verification flags these loudly rather than hiding them.
2. **Uncalibrated likelihood labels:** `"high"` / `"moderate"` / `"low"` are generated language tokens, NOT statistically calibrated probabilities (no Brier score / ECE fitting on real hospital outcomes).
3. **Synthetic benchmark optimism:** Our 16 mimic and 18 paraphrase vignettes are cleaner than real messy hospital EHR notes with incomplete labs, conflicting histories, or rare comorbidities.
4. **Regex PHI de-identification limit:** `TextNormalizer` strips anchored PHI patterns without wiping lab counts (`RBC 15000`), but cannot catch arbitrary free-text person names or addresses like a dedicated NER de-identifier (e.g., Microsoft Presidio).
5. **External API volatility:** Free-tier model aliases can be retired or rate-limited (`429`) without notice; `CloudLLMClient` retries with jitter and fails over loudly.

## 5. Ethics, Privacy & Operational Controls
- Mandatory non-diagnostic CDS disclaimer attached to every API and Gradio response.
- Zero local patient storage; `Cache-Control: no-store` on `/diagnose`; `diagnose=False` structured logging (zero keys or clinical text logged).
- Production startup refuses `ENV=prod` without `API_KEY`, explicit CORS origins, a real cloud key, and (when `ICD10_REQUIRE_CODEBOOK=true` or via `main.py` strict boot) the official `data/external/icd10cm_codes.txt` file.
