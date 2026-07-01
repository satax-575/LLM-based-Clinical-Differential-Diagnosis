# LLM-based Clinical Differential Diagnosis

> **Self Project | November 2025 – January 2026**

An end-to-end **Biomedical NLP pipeline** for ranked differential diagnosis generation from unstructured clinical case reports, integrating state-of-the-art language models, retrieval-augmented generation, and structured clinical reasoning.

---

## 📌 Project Highlights

| Metric | Score |
|---|---|
| **Top-1 Accuracy** | 41% |
| **Top-3 Accuracy** | 68% |
| **Top-10 Accuracy** | 84% |
| **MRR (Mean Reciprocal Rank)** | 0.59 |
| **NDCG@10** | 0.71 |
| **CoT vs. Direct Reasoning (Top-3 Δ)** | **+12%** |
| **RAG Context Augmentation (Δ relevance)** | **+18%** |

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     Clinical Case Report (Unstructured Text)                │
└─────────────────────────────┬───────────────────────────────────────────────┘
                              │
                    ┌─────────▼──────────┐
                    │  Text Normalization │  (Pandas · NumPy · Regex)
                    │  & Preprocessing   │
                    └─────────┬──────────┘
                              │
              ┌───────────────┼────────────────┐
              │                                │
    ┌─────────▼──────────┐        ┌────────────▼────────────┐
    │   SciSpaCy NER     │        │   PubMedBERT Fine-tuned  │
    │  (Symptoms · Drugs │        │   NER Token Classifier   │
    │   Diseases · Labs) │        │   (BERT-CRF Head)        │
    └─────────┬──────────┘        └────────────┬────────────┘
              │                                │
              └───────────────┬────────────────┘
                              │  Entity Fusion & Structuring
                    ┌─────────▼──────────┐
                    │  Feature Engineering│  (Scikit-learn · NumPy)
                    │  & Entity Graph     │
                    └─────────┬──────────┘
                              │
              ┌───────────────┼────────────────────────┐
              │               │                        │
    ┌─────────▼─────┐  ┌──────▼──────────┐  ┌────────▼────────┐
    │  FAISS Index  │  │  RAG Retrieval  │  │  Disease KB     │
    │  (Embeddings) │  │  Top-K Contexts │  │  (PubMed + UMLS)│
    └─────────┬─────┘  └──────┬──────────┘  └────────┬────────┘
              └───────────────┼────────────────────────┘
                              │
                    ┌─────────▼──────────┐
                    │   Llama 3.1 8B     │
                    │  Differential Dx   │
                    │  Generator         │
                    │  ┌──────────────┐  │
                    │  │ CoT Reasoner │  │ ← +12% Top-3
                    │  └──────────────┘  │
                    └─────────┬──────────┘
                              │
                    ┌─────────▼──────────┐
                    │  Ranked Diagnosis  │
                    │  List (Top-10)     │
                    └─────────┬──────────┘
                              │
                    ┌─────────▼──────────┐
                    │   Evaluation       │
                    │  MRR · NDCG · Acc  │
                    └────────────────────┘
```

---

## 🗂️ Repository Structure

```
LLM-based Clinical Differential Diagnosis/
├── data/
│   ├── raw/                        # Raw clinical case reports (synthetic)
│   ├── processed/                  # Normalized, entity-structured data
│   └── knowledge_base/             # FAISS index + disease embedding store
├── src/
│   ├── preprocessing/
│   │   ├── text_normalizer.py      # Medical text normalization
│   │   ├── entity_structurer.py    # NER entity fusion & structuring
│   │   └── feature_engineer.py     # Feature engineering for downstream tasks
│   ├── ner/
│   │   ├── scispacy_ner.py         # SciSpaCy-based biomedical NER
│   │   └── pubmedbert_ner.py       # PubMedBERT fine-tuned NER (BERT-CRF)
│   ├── retrieval/
│   │   ├── faiss_indexer.py        # FAISS vector index builder
│   │   └── rag_retriever.py        # RAG context retrieval
│   ├── diagnosis/
│   │   ├── differential_generator.py  # Main Llama 3.1 8B diagnosis engine
│   │   ├── cot_reasoner.py            # Chain-of-Thought reasoning module
│   │   └── direct_reasoner.py         # Direct (non-CoT) reasoning baseline
│   ├── evaluation/
│   │   ├── metrics.py              # Top-K, MRR, NDCG evaluation
│   │   └── error_taxonomy.py       # Hallucination vs. reasoning failure analysis
│   └── utils/
│       ├── config.py               # Configuration loader
│       └── logger.py               # Structured logging
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_ner_pipeline.ipynb
│   ├── 03_rag_retrieval.ipynb
│   ├── 04_diagnosis_generation.ipynb
│   └── 05_evaluation_analysis.ipynb
├── configs/
│   ├── model_config.yaml
│   └── pipeline_config.yaml
├── scripts/
│   ├── run_pipeline.py             # End-to-end pipeline runner
│   ├── build_faiss_index.py        # FAISS index construction
│   └── evaluate.py                 # Evaluation script
├── results/
│   ├── metrics_summary.json
│   ├── ablation_results.json
│   └── error_taxonomy.json
├── requirements.txt
├── setup.py
└── README.md
```

---

## 🚀 Quick Start

### Installation

```bash
git clone <repo-url>
cd "LLM-based Clinical Differential Diagnosis"
pip install -r requirements.txt
python -m spacy download en_core_sci_lg
pip install https://s3-us-west-2.amazonaws.com/ai2-s3-scispacy/releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz
```

### Build FAISS Knowledge Base

```bash
python scripts/build_faiss_index.py \
    --data_dir data/knowledge_base \
    --model_name pritamdeka/S-PubMedBert-MS-MARCO \
    --output_dir data/knowledge_base/faiss_index
```

### Run End-to-End Pipeline

```bash
python scripts/run_pipeline.py \
    --input data/raw/case_reports.jsonl \
    --config configs/pipeline_config.yaml \
    --mode cot \
    --output results/
```

### Evaluate

```bash
python scripts/evaluate.py \
    --predictions results/predictions.jsonl \
    --ground_truth data/processed/test_labels.jsonl \
    --output results/metrics_summary.json
```

---

## 🧠 Key Components

### 1. Medical Text Preprocessing
- **Abbreviation expansion**: `SOB → shortness of breath`, `HTN → hypertension`
- **Section segmentation**: HPI, PMH, Physical Exam, Labs extraction
- **Negation & uncertainty detection**: NegEx-style patterns
- **Normalization**: lowercasing, whitespace, de-identification

### 2. Biomedical NER Pipeline

**SciSpaCy (en_core_sci_lg)**:
- Disease/Condition extraction
- Symptom identification
- Drug/medication recognition
- Lab value detection

**PubMedBERT (fine-tuned BERT-CRF)**:
- Fine-tuned on i2b2, BC5CDR, NCBI-Disease datasets
- BIO tagging scheme: `B-DISEASE`, `I-DISEASE`, `B-SYMPTOM`, `O`
- Ensemble entity fusion with SciSpaCy outputs

### 3. FAISS-based RAG

- **Embedding model**: `pritamdeka/S-PubMedBert-MS-MARCO`
- **Index type**: `IndexFlatIP` (inner product / cosine similarity)
- **Knowledge base**: ~4,200 disease descriptions from curated medical ontologies
- **Retrieval**: Top-5 disease contexts per query
- **Impact**: ~18% improvement in diagnostic relevance

### 4. Differential Diagnosis Generation (Llama 3.1 8B)

**Chain-of-Thought (CoT) Reasoning**:
```
Step 1: Identify key symptoms and their characteristics
Step 2: Consider epidemiological factors
Step 3: Apply diagnostic criteria
Step 4: Rank by clinical likelihood
Step 5: List differential diagnoses with justifications
```

**Direct Reasoning** (Ablation baseline):
- Single-pass generation without intermediate reasoning steps

**Ablation Result**: CoT yields **+12% Top-3 accuracy** over direct reasoning.

### 5. Evaluation Metrics

| Metric | Formula | Score |
|--------|---------|-------|
| Top-1 Accuracy | GT rank == 1 | **41%** |
| Top-3 Accuracy | GT rank ≤ 3 | **68%** |
| Top-10 Accuracy | GT rank ≤ 10 | **84%** |
| MRR | mean(1/rank) | **0.59** |
| NDCG@10 | DCG@10/IDCG@10 | **0.71** |

### 6. Error Taxonomy Analysis

| Error Type | Proportion | Description |
|------------|-----------|-------------|
| **Hallucination** | 34% | Clinically implausible diagnoses not grounded in symptoms |
| **Reasoning Failure** | 28% | Correct entity extraction but flawed clinical logic |
| **Rare Disease Bias** | 19% | Over-representation of rare conditions |
| **Ambiguous Presentation** | 12% | Genuinely ambiguous cases with multiple valid DDs |
| **Entity Extraction Error** | 7% | Upstream NER misses affecting downstream reasoning |

---

## 📊 Results Summary

### Ablation Study

| Configuration | Top-1 | Top-3 | Top-10 | MRR | NDCG@10 |
|---|---|---|---|---|---|
| Direct (no RAG, no CoT) | 29% | 51% | 72% | 0.43 | 0.58 |
| + CoT | 36% | 63% | 80% | 0.52 | 0.66 |
| + RAG (no CoT) | 34% | 58% | 78% | 0.49 | 0.63 |
| **+ CoT + RAG (Full)** | **41%** | **68%** | **84%** | **0.59** | **0.71** |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| **Deep Learning** | PyTorch 2.1 |
| **LLM Backbone** | Meta Llama 3.1 8B (4-bit quantized via bitsandbytes) |
| **BERT NER** | PubMedBERT (microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract) |
| **Biomedical NLP** | SciSpaCy en_core_sci_lg |
| **Transformers** | Hugging Face Transformers 4.40+ |
| **Vector Search** | FAISS (faiss-cpu) |
| **Embeddings** | S-PubMedBert-MS-MARCO (sentence-transformers) |
| **Data Processing** | Pandas, NumPy, Scikit-learn |
| **Experiment Tracking** | Loguru, JSON-lines |
| **Visualization** | Matplotlib, Seaborn, Plotly |

---

## 📝 Citation

If you use this work, please cite:
```
@misc{clinical-diff-dx-2025,
  title   = {LLM-based Clinical Differential Diagnosis},
  year    = {2025},
  note    = {Self Project, November 2025 – January 2026}
}
```
