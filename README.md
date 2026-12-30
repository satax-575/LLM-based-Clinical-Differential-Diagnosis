# LLM-based Clinical Differential Diagnosis (Cloud-Only v3.0)

A lightweight, **zero-local-model**, production-ready clinical decision-support API that reads plain-text patient case notes and produces **ranked differential diagnoses** with ICD-10 codes, supporting/against findings, step-by-step Chain-of-Thought reasoning, and recommended next steps.

> **Disclaimer:** Clinical Decision Support Only — **NOT** a medical diagnosis. Never send real patient PHI to free-tier public APIs; use synthetic or de-identified cases for development and demos.

---

## Architecture (Zero Local Models, Zero GPU Required)

```
Clinical Case Text (untrusted input)
      │
      ▼
Text Normalization          Expands medical abbreviations, strips basic PHI
      │
      ▼
Cloud LLM NER (optional)    Structured JSON entity extraction (Groq / OpenRouter)
      │
      ▼
Zero-Model TF-IDF RAG       Pickle-free scikit-learn cosine retrieval (<5 MB RAM)
      │
      ▼
Cloud LLM CoT Reasoning     Groq primary (free tier) → OpenRouter automatic fallback
      │
      ▼
Ranked Differential JSON    ICD-10, likelihood, evidence, reasoning, CDS disclaimer
```

### Why Cloud-Only?
- **No GPU, no 16 GB downloads, no CUDA/bitsandbytes headaches** — runs smoothly on any laptop.
- **Groq primary + OpenRouter automatic failover** on rate limits (`429`), transient `5xx`, or timeouts via a single `httpx` OpenAI-compatible client (with exponential backoff + `Retry-After`).
- **Lean dependencies** — no `torch`, `transformers`, `spacy`, `scispacy`, `faiss-cpu`, or `sentence-transformers`. Docker image drops from ~10 GB CUDA to ~250 MB `python:3.11-slim`.
- **Safe by default** — pickle-free `.npz` + JSON index, constant-time `hmac.compare_digest` API key checks, HTTP security headers, XSS-escaped Gradio UI, prompt-injection boundaries, `max_length=20000` input cap, fail-fast `ENV=prod` startup checks, and zero-PHI logging.

---

## Quick Start (Free Tier, \$0 Budget)

### 1. Install
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure `.env`
```powershell
copy .env.example .env
```
Set your free API keys in `.env`:
- **Primary (Groq):** free key at https://console.groq.com/keys → `GROQ_API_KEY=gsk_...`
- **Fallback (OpenRouter):** free key at https://openrouter.ai/keys → `OPENROUTER_API_KEY=sk-or-v1-...`
- **Offline demo (no key):** set `LLM_PROVIDER=mock`

### 3. Build the Zero-Model KB Index (<1 second)
```powershell
python scripts/build_kb_index.py
```

### 4. Start the API & Demo UI
```powershell
# API server (http://localhost:8000/docs)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Optional Gradio UI (http://localhost:7860)
python src/demo/app.py

# Or full stack with Docker (Redis + API + Gradio + Prometheus + Grafana, no GPU)
docker compose -f docker/docker-compose.yml up --build -d
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health/live` | Kubernetes liveness probe |
| `GET` | `/health/ready` | Kubernetes readiness probe |
| `GET` | `/health` | Detailed provider, KB, and Redis status |
| `POST` | `/diagnose` | Single differential diagnosis (`use_ner=false` halves API quota) |
| `POST` | `/diagnose/stream` | Real-time SSE token streaming from cloud LLM |
| `POST` | `/diagnose/batch` | Up to 20 cases with per-case error isolation |
| `GET` | `/metrics` | JSON counters & cache stats |
| `GET` | `/metrics/prometheus` | Prometheus text metrics |
| `DELETE` | `/cache` | Flush optional Redis cache |

---

## Production Safety Gates (`ENV=prod`)

When `ENV=prod`, startup **fails fast** unless:
- `API_KEY` is non-empty (enforced with constant-time comparison)
- `CORS_ORIGINS` contains no wildcard `*`
- `LLM_PROVIDER` is not `mock`
- At least one cloud LLM API key is configured

---

## Tests

```powershell
python tests/verify_imports.py
pytest tests/ -v --cov=src
```
