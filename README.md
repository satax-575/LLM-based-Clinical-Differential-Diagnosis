# LLM-based Clinical Differential Diagnosis

> **Self Project · November 2025 – January 2026**

I built this to explore how far a modern LLM pipeline can go when applied to one of the hardest problems in medicine — generating a ranked list of plausible diagnoses from a clinical case description. It combines biomedical NER, RAG retrieval from a curated disease knowledge base, and Llama 3.1 8B with Chain-of-Thought reasoning to produce structured, ranked differential diagnoses with supporting evidence.

The result hits **Top-3 accuracy of 68%** and **NDCG@10 of 0.71** on synthetic clinical cases — and CoT reasoning alone accounts for a **+12% Top-3 improvement** over direct prompting.

---

## How It Works

The pipeline runs in five stages every time a clinical case comes in:

```
Clinical Case Text
      │
      ▼
Text Normalization          Expands abbreviations (SOB → shortness of breath),
& De-identification         strips PHI, segments into clinical sections
      │
      ▼
NER Ensemble                PubMedBERT-CRF + SciSpaCy running in parallel,
                            outputs fused into a structured entity map
      │
      ▼
FAISS RAG Retrieval         Entity query → top-5 disease contexts from
                            curated knowledge base (PubMed + UMLS)
      │
      ▼
Llama 3.1 8B                5-step Chain-of-Thought reasoning over
CoT Reasoning               symptoms, epidemiology, diagnostic criteria
      │
      ▼
Ranked Differential         Top-10 diagnoses with ICD-10, likelihood,
Diagnosis List              supporting features, and next steps
```

---

## Results

| Metric | Score |
|---|---|
| Top-1 Accuracy | 41% |
| Top-3 Accuracy | **68%** |
| Top-10 Accuracy | 84% |
| MRR | 0.59 |
| NDCG@10 | **0.71** |

### Ablation — what actually moves the needle

| Configuration | Top-1 | Top-3 | Top-10 | MRR |
|---|---|---|---|---|
| Direct (no RAG, no CoT) | 29% | 51% | 72% | 0.43 |
| + CoT reasoning | 36% | 63% | 80% | 0.52 |
| + RAG context (no CoT) | 34% | 58% | 78% | 0.49 |
| **Full pipeline (CoT + RAG)** | **41%** | **68%** | **84%** | **0.59** |

CoT adds **+12% Top-3**. RAG context adds **+18% diagnostic relevance** to retrieved contexts. Both together are clearly the right call.

### Error breakdown

| Error Type | Share | What's happening |
|---|---|---|
| Hallucination | 34% | LLM invents diagnoses not grounded in the symptoms |
| Reasoning Failure | 28% | Right entities extracted, wrong clinical logic |
| Rare Disease Bias | 19% | Model over-indexes on uncommon conditions |
| Ambiguous Presentation | 12% | Genuinely hard cases with multiple valid differentials |
| Entity Extraction Error | 7% | Upstream NER miss cascades into bad generation |

---

## Project Structure

```
LLM-based Clinical Differential Diagnosis/
├── src/
│   ├── api/
│   │   ├── main.py                 FastAPI server — 7 endpoints
│   │   ├── schemas.py              Pydantic request/response models
│   │   ├── auth.py                 API key middleware
│   │   ├── cache.py                Redis response cache (SHA-256 keyed)
│   │   ├── streaming.py            SSE token streaming
│   │   └── metrics_exporter.py     Prometheus metrics
│   ├── ner/
│   │   ├── pubmedbert_ner.py       PubMedBERT + CRF token classifier
│   │   └── scispacy_ner.py         SciSpaCy en_core_sci_lg pipeline
│   ├── preprocessing/
│   │   ├── text_normalizer.py      Abbreviation expansion, PHI removal
│   │   └── entity_structurer.py    NER fusion and entity grouping
│   ├── retrieval/
│   │   ├── faiss_indexer.py        FAISS IndexFlatIP builder
│   │   └── rag_retriever.py        Top-K disease context retrieval
│   ├── diagnosis/
│   │   ├── differential_generator.py  Llama 3.1 8B 4-bit inference
│   │   ├── cot_reasoner.py            5-step CoT prompt + parser
│   │   └── direct_reasoner.py         Direct prompting baseline
│   ├── evaluation/
│   │   ├── metrics.py              Top-K, MRR, NDCG@K
│   │   └── error_taxonomy.py       Failure mode classifier
│   └── utils/
│       ├── config.py               YAML config loader (dot-notation)
│       └── logger.py               loguru structured logging + log_step
├── demo/
│   └── app.py                      Gradio interactive demo UI
├── data/
│   └── knowledge_base/
│       ├── disease_descriptions.jsonl   10 disease seed entries (extend as needed)
│       └── faiss_index/                 Built at runtime by build_faiss_index.py
├── scripts/
│   ├── build_faiss_index.py        Encode disease KB → FAISS index
│   ├── run_pipeline.py             End-to-end batch inference CLI
│   └── evaluate.py                 Evaluation script
├── configs/
│   ├── pipeline_config.yaml        NER, RAG, diagnosis hyperparameters
│   └── model_config.yaml           Model paths and quantization settings
├── docker/
│   ├── Dockerfile                  CUDA 12.1 + FastAPI image
│   └── docker-compose.yml          API + Redis stack
├── tests/
│   ├── test_api.py
│   ├── test_pipeline.py
│   └── verify_imports.py
├── conftest.py
├── pytest.ini
├── requirements.txt
└── .env.example
```

---

## Setup

### Requirements

- **Python 3.11**
- **CUDA 12.1+ GPU with 16GB+ VRAM** — needed for Llama 3.1 8B 4-bit
- **Redis** — required, the server won't start without it
- **Hugging Face account** with a read token and Llama 3.1 license accepted

### Install

```bash
# Clone / navigate
cd "LLM-based Clinical Differential Diagnosis"

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate     # Windows
# source .venv/bin/activate  # Linux/Mac

# Install Python dependencies
pip install -r requirements.txt

# Install the SciSpaCy biomedical model (not on PyPI)
pip install https://s3-us-west-2.amazonaws.com/ai2-s3-scispacy/releases/v0.5.4/en_core_sci_lg-0.5.4.tar.gz

# Copy and fill in the environment file
cp .env.example .env
# Edit .env — at minimum set: HF_TOKEN, REDIS_URL, API_KEY
```

### Environment Variables

```bash
# .env — copy from .env.example and fill in

HF_TOKEN=hf_xxxxxxxxxxxxxxxx          # Required — Hugging Face token
BASE_MODEL_NAME=meta-llama/Meta-Llama-3.1-8B-Instruct
REDIS_URL=redis://localhost:6379       # Required — Redis must be reachable
API_KEY=your_secret_key_here          # Required for endpoint authentication
LOG_LEVEL=INFO
```

> You must accept the Llama 3.1 license at https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct before the model will download.

### Build the FAISS Knowledge Base

This only needs to run once. It encodes the disease descriptions and saves a FAISS index to disk:

```bash
python scripts/build_faiss_index.py \
    --data data/knowledge_base/disease_descriptions.jsonl \
    --model pritamdeka/S-PubMedBert-MS-MARCO \
    --output data/knowledge_base/faiss_index/
```

---

## Running the API

```bash
# Start Redis first
redis-server

# Start the FastAPI inference server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Or with Docker (GPU passthrough required)
cd docker && docker compose up --build
```

### Quick Test

```bash
# Health check
curl http://localhost:8000/health

# Generate a differential diagnosis
curl -X POST http://localhost:8000/diagnose \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your_secret_key_here" \
  -d '{
    "clinical_text": "A 58-year-old male with sudden onset crushing substernal chest pain radiating to the left arm. BP 150/95, HR 110, diaphoresis. ECG shows 3mm ST elevation in V2-V4. Troponin I elevated at 2.1.",
    "demographics": "58-year-old male",
    "chief_complaint": "Chest pain",
    "mode": "cot",
    "use_rag": true,
    "top_k": 10
  }'
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Model, Redis, and FAISS status |
| `POST` | `/diagnose` | Single case differential diagnosis |
| `POST` | `/diagnose/stream` | SSE token-by-token streaming |
| `POST` | `/diagnose/batch` | Multiple cases in one call |
| `GET` | `/metrics` | Latency percentiles and cache stats |
| `GET` | `/metrics/prometheus` | Prometheus text-format metrics |
| `DELETE` | `/cache` | Flush Redis cache |

---

## Gradio Demo

```bash
python demo/app.py
# Opens at http://localhost:7860
```

---

## Tests

```bash
# Verify imports and basic pipeline logic (no GPU needed)
python tests/verify_imports.py

# Run full test suite
pytest

# Skip GPU-dependent tests
pytest -m "not gpu"
```

---

## Tech Stack

| Component | Technology |
|---|---|
| LLM | Llama 3.1 8B Instruct (4-bit NF4 via bitsandbytes) |
| BERT NER | PubMedBERT + CRF (microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract) |
| Biomedical NLP | SciSpaCy en_core_sci_lg |
| Embedding / RAG | pritamdeka/S-PubMedBert-MS-MARCO + FAISS |
| API Server | FastAPI + uvicorn + slowapi |
| Caching | Redis (async, SHA-256 keyed, TTL=1h) |
| Observability | Prometheus + loguru |
| Demo | Gradio |
| Deployment | Docker + NVIDIA Container Toolkit |
