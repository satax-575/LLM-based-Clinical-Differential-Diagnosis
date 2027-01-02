"""
api/main.py

Cloud-Only FastAPI Inference Server for Clinical Differential Diagnosis.

Architecture (zero local ML models, zero GPU required):
- Normalization: TextNormalizer (PHI regex + abbreviation expansion)
- NER:           LLMClinicalNER (cloud LLM JSON extraction)
- RAG:           TFIDFRetriever (zero-model, pickle-free cosine retrieval)
- Reasoning:     DifferentialDiagnosisGenerator (Groq primary + OpenRouter fallback)
- Cache:         Optional async Redis cache (graceful degradation on outage)
"""

from __future__ import annotations

import datetime
import json
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from starlette.middleware.base import BaseHTTPMiddleware

# Optional slowapi rate limiting (required in production via requirements.txt)
try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded
    from slowapi.util import get_remote_address
    _HAS_SLOWAPI = True
except ImportError:
    _HAS_SLOWAPI = False

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.api.auth import APIKeyMiddleware
from src.api.cache import ResponseCache
from src.api.metrics_exporter import (
    PROMETHEUS_AVAILABLE,
    get_prometheus_output,
    record_cache_hit,
    record_ner_latency,
    record_rag_latency,
    record_request,
    record_retrieval_fallback,
)
from src.api.schemas import (
    BatchDiagnosisRequest,
    BatchDiagnosisResponse,
    CDS_DISCLAIMER_TEXT,
    DiagnosisItem,
    DiagnosisRequest,
    DiagnosisResponse,
    EntityItem,
    HealthResponse,
    MetricsResponse,
    RetrievedDisease,
)
from src.api.streaming import stream_diagnosis
from src.diagnosis.differential_generator import DifferentialDiagnosisGenerator
from src.llm.client import CloudLLMClient, LLMError, LLMRateLimitError
from src.ner.llm_ner import LLMClinicalNER
from src.preprocessing.text_normalizer import TextNormalizer
from src.retrieval.hybrid_retriever import (
    BM25Retriever,
    CohereEmbeddingClient,
    GeminiEmbeddingClient,
    HybridRetriever,
)
from src.retrieval.rag_retriever import RAGRetriever
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.utils.config import load_pipeline_config
from src.utils.logger import get_logger, setup_logger
from src.utils.settings import Settings, get_settings

log = get_logger("api.main")

# Global pipeline singletons
_pipeline_state: Dict[str, Any] = {
    "settings": None,
    "config": None,
    "normalizer": None,
    "llm_client": None,
    "ner": None,
    "indexer": None,
    "retriever": None,
    "generator": None,
    "cache": None,
    "model_loaded": False,
    "start_time": time.time(),
}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach standard security headers and prevent caching of clinical responses."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/diagnose"):
            response.headers["Cache-Control"] = "no-store"
        return response


def _load_or_build_kb_index(settings: Settings, top_k: int) -> tuple[Optional[object], Optional[RAGRetriever]]:
    """Load persisted KB index matching settings.retrieval_mode (hybrid | bm25 | tfidf)."""
    index_dir = Path(settings.kb_index_dir)
    mode = settings.retrieval_mode.lower()

    if mode == "hybrid" and (index_dir / "bm25_index.json").exists():
        try:
            emb_client = GeminiEmbeddingClient(
                api_key=settings.gemini_api_key,
                model=settings.embedding_model,
            )
            cohere_client = (
                CohereEmbeddingClient(
                    api_key=settings.cohere_api_key,
                    model=settings.cohere_embed_model,
                )
                if settings.cohere_api_key
                else None
            )
            indexer = HybridRetriever.load(
                str(index_dir),
                embedding_client=emb_client,
                expected_model=settings.embedding_model,
                backup_embedding_client=cohere_client,
                backup_provider="cohere",
                expected_backup_model=settings.cohere_embed_model if cohere_client else None,
                strict_dense=settings.hybrid_strict,
                rrf_k=settings.rrf_k,
                sparse_weight=settings.hybrid_sparse_weight,
                dense_weight=settings.hybrid_dense_weight,
            )
            # Tier 3 fallback slot (e.g., Cohere embed-v5.0-fast, own precomputed .npy matrix)
            if settings.cohere_api_key and settings.cohere_fallback_embed_model:
                cohere_fast_client = CohereEmbeddingClient(
                    api_key=settings.cohere_api_key,
                    model=settings.cohere_fallback_embed_model,
                )
                slot3 = HybridRetriever.load_fallback_slot(
                    str(index_dir),
                    provider_tag="cohere_fast",
                    client=cohere_fast_client,
                    expected_model=settings.cohere_fallback_embed_model,
                    n_diseases=indexer.ntotal,
                )
                if slot3 is not None:
                    indexer.register_fallback_slot(slot3)
            log.info(
                f"Loaded HybridRetriever (primary_ready={indexer.dense_ready}, "
                f"fallback_slots={[(s.provider, s.model) for s in indexer.fallback_slots]}, "
                f"strict={settings.hybrid_strict})."
            )
            return indexer, RAGRetriever(indexer=indexer, top_k=top_k)
        except Exception as exc:
            if settings.hybrid_strict:
                raise
            log.warning(f"Hybrid index load failed ({exc}); falling back to TF-IDF/BM25.")

    if mode == "bm25" and (index_dir / "bm25_index.json").exists():
        indexer = BM25Retriever.load(str(index_dir))
        log.info("Loaded BM25Retriever.")
        return indexer, RAGRetriever(indexer=indexer, top_k=top_k)

    if (index_dir / "vectorizer.json").exists() and (index_dir / "tfidf_matrix.npz").exists():
        indexer = TFIDFRetriever.load(str(index_dir))
        return indexer, RAGRetriever(indexer=indexer, top_k=top_k)

    kb_path = Path(settings.disease_kb_path)
    if kb_path.exists():
        diseases = [
            json.loads(line)
            for line in kb_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if diseases:
            indexer = TFIDFRetriever()
            indexer.build_index(diseases)
            log.info(f"TF-IDF KB index auto-built in memory ({len(diseases)} diseases).")
            return indexer, RAGRetriever(indexer=indexer, top_k=top_k)

    log.warning(f"No disease KB found at {kb_path}; RAG retrieval disabled.")
    return None, None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup & shutdown lifecycle manager."""
    settings = get_settings()
    setup_logger(log_dir="logs", log_level=settings.log_level)
    log.info(f"Starting Cloud Clinical Differential Diagnosis API (env={settings.env})...")

    # Fail fast in production if auth/keys/CORS are insecure
    settings.validate_for_startup()
    _pipeline_state["settings"] = settings

    cfg = load_pipeline_config(settings.config_path, settings.model_config_path)
    _pipeline_state["config"] = cfg

    # 1. Text Normalizer
    _pipeline_state["normalizer"] = TextNormalizer(
        expand_abbreviations=cfg.preprocessing.abbreviation_expansion,
        remove_phi=cfg.preprocessing.remove_phi,
    )

    # 2. Cloud LLM client (Groq primary + OpenRouter fallback, or mock in dev)
    llm_client = CloudLLMClient.from_settings(settings)
    _pipeline_state["llm_client"] = llm_client

    # 3. Cloud LLM NER (zero local models)
    _pipeline_state["ner"] = LLMClinicalNER(llm_client=llm_client)

    # 4. RAG Retriever (TF-IDF / BM25 / Hybrid RRF per RETRIEVAL_MODE)
    indexer, retriever = _load_or_build_kb_index(settings, top_k=cfg.retrieval.top_k)
    _pipeline_state["indexer"] = indexer
    _pipeline_state["retriever"] = retriever
    if PROMETHEUS_AVAILABLE and indexer is not None:
        from src.api.metrics_exporter import KB_INDEX_SIZE
        KB_INDEX_SIZE.set(indexer.ntotal)

    # 5. Differential Diagnosis Generator (CoT / Direct over CloudLLMClient)
    from src.utils.icd10_validator import ICD10Validator
    icd10_validator = ICD10Validator.from_cache_or_cdc(
        cdc_path=Path(settings.icd10_codebook_path),
        strict=settings.icd10_require_codebook or settings.env == "prod",
        min_codes=50_000 if (settings.icd10_require_codebook or settings.env == "prod") else 1,
    )
    _pipeline_state["generator"] = DifferentialDiagnosisGenerator(
        llm_client=llm_client,
        mode=cfg.pipeline.mode,
        max_new_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        top_k_diagnoses=cfg.diagnosis.top_k_diagnoses,
        icd10_validator=icd10_validator,
    )
    _pipeline_state["model_loaded"] = True

    # 6. Optional Redis response cache (graceful degradation if unavailable)
    if settings.redis_url:
        cache = ResponseCache(redis_url=settings.redis_url, ttl=settings.redis_ttl)
        if await cache.connect():
            _pipeline_state["cache"] = cache
        else:
            log.warning("Redis unreachable — continuing without response caching.")
    else:
        log.info("REDIS_URL not set — running without response caching.")

    log.info(
        f"API ready | provider={llm_client.primary_provider} | "
        f"model={llm_client.primary_model} | kb_diseases={indexer.ntotal if indexer else 0}"
    )
    yield

    log.info("Shutting down API server...")
    if _pipeline_state.get("cache"):
        await _pipeline_state["cache"].close()
    if _pipeline_state.get("llm_client"):
        await _pipeline_state["llm_client"].aclose()


# ── App & Middleware Setup ────────────────────────────────────────────────────
_settings_boot = get_settings()

app = FastAPI(
    title="Clinical Differential Diagnosis API",
    description=(
        "Cloud-only Clinical Differential Diagnosis API (zero local model weights). "
        "Combines text normalization, cloud LLM entity extraction, zero-model TF-IDF RAG, "
        "and Chain-of-Thought reasoning via Groq/OpenRouter."
    ),
    version="3.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

if _HAS_SLOWAPI:
    _storage_uri = _settings_boot.redis_url or None
    limiter = Limiter(
        key_func=get_remote_address,
        default_limits=["120/minute"],
        storage_uri=_storage_uri,
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    def _rate_limit(spec: str):
        return limiter.limit(spec)
else:
    log.warning("slowapi not installed — rate limiting disabled (install slowapi for prod).")

    def _rate_limit(spec: str):
        def _decorator(fn):
            return fn
        return _decorator

app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings_boot.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    APIKeyMiddleware,
    api_key=_settings_boot.api_key,
    metrics_public=_settings_boot.metrics_public,
)


# ── Health Probes ─────────────────────────────────────────────────────────────

@app.get("/health/live", tags=["System"])
async def liveness_probe():
    """Lightweight liveness probe (process is alive)."""
    return {"status": "alive"}


@app.get("/health/ready", tags=["System"])
async def readiness_probe():
    """Readiness probe (pipeline initialized and ready to serve)."""
    if not _pipeline_state.get("model_loaded") or not _pipeline_state.get("generator"):
        raise HTTPException(status_code=503, detail="Service not ready.")
    return {"status": "ready"}


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Detailed health check returning cloud provider, KB, and Redis status."""
    cache = _pipeline_state.get("cache")
    generator = _pipeline_state.get("generator")
    indexer = _pipeline_state.get("indexer")
    llm_client = _pipeline_state.get("llm_client")

    provider = getattr(generator, "provider", "unknown")
    model_id = getattr(generator, "model_id", "unknown")
    if not isinstance(provider, str):
        provider = "unknown"
    if not isinstance(model_id, str):
        model_id = "unknown"

    return HealthResponse(
        status="healthy" if _pipeline_state.get("model_loaded") else "starting",
        provider=provider,
        model_id=model_id,
        llm_configured=bool(getattr(llm_client, "is_configured", False)) if llm_client else False,
        model_loaded=bool(_pipeline_state.get("model_loaded", False)),
        kb_index_loaded=indexer is not None,
        kb_disease_count=int(getattr(indexer, "ntotal", 0)) if indexer is not None else 0,
        redis_connected=bool(cache.is_connected) if cache else False,
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )


# ── Core Orchestration ────────────────────────────────────────────────────────

async def _run_diagnosis(req: DiagnosisRequest) -> DiagnosisResponse:
    """Shared diagnosis pipeline called by /diagnose and /diagnose/batch."""
    start_time = time.perf_counter()
    case_id = req.case_id or f"case_{uuid.uuid4().hex[:8]}"

    active_gauge = None
    if PROMETHEUS_AVAILABLE:
        from src.api.metrics_exporter import ACTIVE_REQUESTS
        active_gauge = ACTIVE_REQUESTS
        active_gauge.inc()

    try:
        cache: Optional[ResponseCache] = _pipeline_state.get("cache")
        if req.use_cache and cache:
            cached_resp = await cache.get(req.clinical_text, req.mode, req.use_rag, req.top_k)
            if cached_resp:
                record_cache_hit()
                record_request(req.mode, req.use_rag, "cached", time.perf_counter() - start_time)
                return DiagnosisResponse(**cached_resp)

        # 1. Normalize & strip basic PHI
        normalizer = _pipeline_state.get("normalizer")
        normalized_text = normalizer.normalize(req.clinical_text) if normalizer else req.clinical_text

        # 2. Cloud LLM NER (optional to save free-tier quota)
        structured_entities: Optional[Dict[str, List[Dict[str, Any]]]] = None
        ner = _pipeline_state.get("ner")
        if req.use_ner and ner:
            ner_start = time.perf_counter()
            try:
                if hasattr(ner, "aextract_grouped") and callable(ner.aextract_grouped):
                    structured_entities = await ner.aextract_grouped(normalized_text)
                else:
                    structured_entities = ner.extract_grouped(normalized_text)
                record_ner_latency(time.perf_counter() - ner_start)
            except Exception as exc:
                log.warning(f"NER extraction failed ({type(exc).__name__}); continuing without entities.")

        # 3. RAG Retrieval (Hybrid Gemini -> Cohere -> Loud BM25 fallback / strict 503)
        rag_context: Optional[str] = None
        retrieved_diseases_list: Optional[List[RetrievedDisease]] = None
        retrieval_mode = "none"
        retrieval_fallback_reason: Optional[str] = None
        retriever = _pipeline_state.get("retriever")
        if req.use_rag and retriever:
            rag_start = time.perf_counter()
            try:
                retrieved, rag_context = retriever.retrieve(
                    structured_entities=structured_entities or {},
                    patient_text=normalized_text,
                )
                raw_mode = getattr(retriever, "last_retrieval_mode", "hybrid")
                retrieval_mode = raw_mode if isinstance(raw_mode, str) else "hybrid"
                raw_reason = getattr(retriever, "last_fallback_reason", None)
                retrieval_fallback_reason = raw_reason if isinstance(raw_reason, str) else None
                if retrieval_fallback_reason:
                    record_retrieval_fallback("hybrid", retrieval_mode, retrieval_fallback_reason.split(":")[0])
                retrieved_diseases_list = [
                    RetrievedDisease(disease=item["disease"], score=item["score"], rank=item["rank"])
                    for item in retrieved
                ]
                record_rag_latency(time.perf_counter() - rag_start)
            except RuntimeError as exc:
                msg = str(exc)
                if "strict mode" in msg or "Server overloaded" in msg:
                    raise HTTPException(
                        status_code=503,
                        detail="Server overloaded — all retrieval embedding models are currently unavailable. Please try again after some time.",
                    ) from exc
                log.warning(f"RAG retrieval failed ({type(exc).__name__}); continuing without context.")
                retrieval_mode = "error_skipped"
                retrieval_fallback_reason = msg
            except Exception as exc:
                log.warning(f"RAG retrieval failed ({type(exc).__name__}); continuing without context.")
                retrieval_mode = "error_skipped"
                retrieval_fallback_reason = str(exc)

        # 4. Cloud LLM differential generation
        generator = _pipeline_state.get("generator")
        if not generator:
            raise HTTPException(status_code=503, detail="Diagnosis generator not initialized.")

        gen_mode = getattr(generator, "mode", None)
        effective_mode = gen_mode if isinstance(gen_mode, str) else req.mode
        if effective_mode != req.mode:
            log.warning(
                f"Requested mode='{req.mode}' differs from configured generator mode='{effective_mode}'; "
                f"using '{effective_mode}'."
            )

        try:
            if hasattr(generator, "agenerate") and callable(generator.agenerate):
                result = await generator.agenerate(
                    clinical_text=normalized_text,
                    structured_entities=structured_entities,
                    rag_context=rag_context,
                    demographics=req.demographics,
                    chief_complaint=req.chief_complaint,
                    case_id=case_id,
                )
            else:
                result = generator.generate(
                    clinical_text=normalized_text,
                    structured_entities=structured_entities,
                    rag_context=rag_context,
                    demographics=req.demographics,
                    chief_complaint=req.chief_complaint,
                    case_id=case_id,
                )
        except LLMRateLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        elapsed = time.perf_counter() - start_time

        resp_entities = None
        if structured_entities:
            resp_entities = {
                etype: [
                    EntityItem(
                        text=e["text"],
                        label=e["label"],
                        start=e.get("start", -1),
                        end=e.get("end", -1),
                        confidence=e.get("confidence", 1.0),
                        negated=e.get("negated", False),
                        uncertain=e.get("uncertain", False),
                        source=e.get("source", "cloud_llm"),
                        umls_cui=e.get("umls_cui"),
                        umls_name=e.get("umls_name"),
                    )
                    for e in elist
                ]
                for etype, elist in structured_entities.items()
            }

        dx_items = [
            DiagnosisItem(
                rank=dx["rank"],
                diagnosis=dx["diagnosis"],
                icd10=dx.get("icd10"),
                icd10_status=dx.get("icd10_status"),
                icd10_official_desc=dx.get("icd10_official_desc"),
                likelihood=dx.get("likelihood", "unknown"),
                supporting_features=dx.get("supporting_features", []),
                against_features=dx.get("against_features", []),
                next_steps=dx.get("next_steps", ""),
            )
            for dx in result["differential_diagnoses"][:req.top_k]
        ]

        provider = result.get("provider", getattr(generator, "provider", "unknown"))
        model_id = result.get("model_id", getattr(generator, "model_id", "unknown"))

        response_payload = DiagnosisResponse(
            case_id=case_id,
            mode=effective_mode,
            use_rag=req.use_rag,
            differential_diagnoses=dx_items,
            reasoning_steps=result.get("reasoning_steps", []),
            reasoning_summary=result.get("reasoning_summary", ""),
            parse_success=result["parse_success"],
            generation_time_s=round(elapsed, 2),
            structured_entities=resp_entities,
            retrieved_diseases=retrieved_diseases_list,
            cached=False,
            raw_response=result.get("raw_response"),
            provider=provider if isinstance(provider, str) else "unknown",
            model_id=model_id if isinstance(model_id, str) else "unknown",
            retrieval_mode=retrieval_mode,
            retrieval_fallback_reason=retrieval_fallback_reason,
            disclaimer=CDS_DISCLAIMER_TEXT,
        )

        if req.use_cache and cache:
            await cache.set(
                req.clinical_text,
                req.mode,
                req.use_rag,
                req.top_k,
                response_payload.model_dump(),
            )

        record_request(
            mode=effective_mode,
            use_rag=req.use_rag,
            status="success",
            latency_s=elapsed,
            diagnoses_count=len(dx_items),
            parse_success=result["parse_success"],
        )
        return response_payload

    except Exception:
        record_request(
            mode=req.mode,
            use_rag=req.use_rag,
            status="error",
            latency_s=time.perf_counter() - start_time,
        )
        raise
    finally:
        if active_gauge is not None:
            active_gauge.dec()


# ── Inference & Observability Endpoints ───────────────────────────────────────

@app.post("/diagnose", response_model=DiagnosisResponse, tags=["Inference"])
@_rate_limit("60/minute")
async def generate_differential_diagnosis(request: Request, response: Response, req: DiagnosisRequest):
    """Generate a ranked differential diagnosis via cloud LLM + Hybrid RAG."""
    result = await _run_diagnosis(req)
    response.headers["X-Retrieval-Mode"] = result.retrieval_mode
    response.headers["X-LLM-Provider"] = result.provider
    return result


@app.post("/diagnose/stream", tags=["Inference"])
@_rate_limit("30/minute")
async def generate_differential_diagnosis_stream(request: Request, req: DiagnosisRequest):
    """Real-time SSE token streaming endpoint backed by cloud LLM SSE."""
    normalizer = _pipeline_state.get("normalizer")
    normalized_text = normalizer.normalize(req.clinical_text) if normalizer else req.clinical_text

    structured_entities = None
    ner = _pipeline_state.get("ner")
    if req.use_ner and ner:
        try:
            if hasattr(ner, "aextract_grouped") and callable(ner.aextract_grouped):
                structured_entities = await ner.aextract_grouped(normalized_text)
            else:
                structured_entities = ner.extract_grouped(normalized_text)
        except Exception as exc:
            log.warning(f"Stream NER failed ({type(exc).__name__}); continuing without entities.")

    rag_context = None
    retriever = _pipeline_state.get("retriever")
    if req.use_rag and retriever:
        try:
            _, rag_context = retriever.retrieve(
                structured_entities=structured_entities or {},
                patient_text=normalized_text,
            )
        except RuntimeError as exc:
            msg = str(exc)
            if "strict mode" in msg or "Server overloaded" in msg:
                raise HTTPException(
                    status_code=503,
                    detail="Server overloaded — all retrieval embedding models are currently unavailable. Please try again after some time.",
                ) from exc
            log.warning(f"Stream RAG failed ({type(exc).__name__}); continuing without context.")
        except Exception as exc:
            log.warning(f"Stream RAG failed ({type(exc).__name__}); continuing without context.")

    generator = _pipeline_state.get("generator")
    if not generator:
        raise HTTPException(status_code=503, detail="Diagnosis generator not initialized.")

    return StreamingResponse(
        stream_diagnosis(
            generator=generator,
            clinical_text=normalized_text,
            structured_entities=structured_entities,
            rag_context=rag_context,
            demographics=req.demographics,
            chief_complaint=req.chief_complaint,
            case_id=req.case_id or f"case_{uuid.uuid4().hex[:8]}",
            mode=req.mode,
            top_k=req.top_k,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/diagnose/batch", response_model=BatchDiagnosisResponse, tags=["Inference"])
@_rate_limit("15/minute")
async def generate_batch_diagnosis(request: Request, req: BatchDiagnosisRequest):
    """Batch differential diagnosis endpoint with per-case error isolation."""
    start_time = time.perf_counter()
    results: List[DiagnosisResponse] = []

    for case_req in req.cases:
        try:
            results.append(await _run_diagnosis(case_req))
        except Exception as exc:
            case_id = getattr(case_req, "case_id", None) or f"batch_error_{len(results)}"
            log.error(f"Batch case failed (case_id={case_id}): {type(exc).__name__}: {exc}")
            results.append(
                DiagnosisResponse(
                    case_id=case_id,
                    mode=getattr(case_req, "mode", "cot"),
                    use_rag=getattr(case_req, "use_rag", False),
                    differential_diagnoses=[],
                    reasoning_steps=[],
                    reasoning_summary=f"Processing error: {type(exc).__name__}",
                    parse_success=False,
                    generation_time_s=0.0,
                    cached=False,
                    disclaimer=CDS_DISCLAIMER_TEXT,
                )
            )

    elapsed = time.perf_counter() - start_time
    successful = sum(1 for r in results if r.parse_success)
    return BatchDiagnosisResponse(
        total_cases=len(req.cases),
        successful_cases=successful,
        avg_latency_s=round(elapsed / max(len(req.cases), 1), 2),
        results=results,
    )


@app.get("/metrics/prometheus", tags=["Observability"])
async def prometheus_metrics():
    """Prometheus text format metrics export endpoint."""
    content, media_type = get_prometheus_output()
    return Response(content=content, media_type=media_type)


@app.get("/metrics", response_model=MetricsResponse, tags=["Observability"])
async def json_metrics():
    """JSON format metrics and cache statistics."""
    cache = _pipeline_state.get("cache")
    cmetrics = cache.get_metrics() if cache else {"hits": 0, "misses": 0, "hit_rate": 0.0}

    total_req = cmetrics["hits"] + cmetrics["misses"]
    successful_req = 0
    cached_req = 0
    failed_req = 0
    avg_diag = 0.0

    try:
        from src.api.metrics_exporter import DIAGNOSES_COUNT, DIAGNOSIS_REQUESTS_TOTAL

        if PROMETHEUS_AVAILABLE:
            for metric in DIAGNOSIS_REQUESTS_TOTAL.collect():
                for sample in metric.samples:
                    if sample.name == "clinical_diagnosis_requests_total":
                        status_label = sample.labels.get("status", "")
                        if status_label == "success":
                            successful_req += int(sample.value)
                        elif status_label == "cached":
                            cached_req += int(sample.value)
                        elif status_label == "error":
                            failed_req += int(sample.value)
            total_req = max(total_req, successful_req + cached_req + failed_req)

            count_v, sum_v = 0.0, 0.0
            for metric in DIAGNOSES_COUNT.collect():
                for sample in metric.samples:
                    if sample.name == "clinical_diagnoses_generated_count_count":
                        count_v = sample.value
                    elif sample.name == "clinical_diagnoses_generated_count_sum":
                        sum_v = sample.value
            if count_v > 0:
                avg_diag = round(sum_v / count_v, 2)
    except Exception:
        pass

    return MetricsResponse(
        total_requests=total_req,
        successful_requests=successful_req + cached_req,
        failed_requests=failed_req,
        cache_hits=cmetrics["hits"],
        cache_misses=cmetrics["misses"],
        cache_hit_rate=cmetrics["hit_rate"],
        p50_latency_ms=0.0,  # use /metrics/prometheus histogram buckets + Grafana
        p95_latency_ms=0.0,
        p99_latency_ms=0.0,
        avg_diagnoses_per_request=avg_diag,
    )


@app.delete("/cache", tags=["System"])
async def flush_cache():
    """Flush optional Redis response cache."""
    cache = _pipeline_state.get("cache")
    count = await cache.flush() if cache else 0
    return {"status": "success", "flushed_keys": count}


def main():
    """CLI entry point for running the API server."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        log_level=settings.log_level.lower(),
        reload=False,
    )


if __name__ == "__main__":
    main()
