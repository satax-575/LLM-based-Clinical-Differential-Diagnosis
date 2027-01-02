"""
api/metrics_exporter.py

Prometheus metrics exporter for clinical diagnosis request volume, latencies,
RAG retrieval times, cache hits, and diagnostic accuracy indicators.
"""

from __future__ import annotations

import time
from typing import Dict, Any, Optional
from src.utils.logger import get_logger

log = get_logger("api.metrics_exporter")

try:
    from prometheus_client import (
        Counter,
        Histogram,
        Gauge,
        generate_latest,
        CONTENT_TYPE_LATEST,
    )
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    log.warning("prometheus_client not installed — Prometheus metrics disabled")


if PROMETHEUS_AVAILABLE:
    # ── Counter Metrics ──────────────────────────────────────────────────────
    DIAGNOSIS_REQUESTS_TOTAL = Counter(
        "clinical_diagnosis_requests_total",
        "Total differential diagnosis requests received",
        ["mode", "use_rag", "status"],
    )

    CACHE_HITS_TOTAL = Counter(
        "clinical_diagnosis_cache_hits_total",
        "Total cache hits",
        ["cache_type"],
    )

    PARSE_ERRORS_TOTAL = Counter(
        "clinical_diagnosis_parse_errors_total",
        "Total response parsing failures",
        ["mode"],
    )

    LLM_FAILOVERS_TOTAL = Counter(
        "clinical_llm_failovers_total",
        "Total cloud LLM provider failovers",
        ["from_provider", "to_provider", "reason"],
    )

    RETRIEVAL_FALLBACKS_TOTAL = Counter(
        "clinical_retrieval_fallbacks_total",
        "Total RAG retrieval failovers or degradations",
        ["from_mode", "to_mode", "reason"],
    )

    # ── Histogram Metrics ────────────────────────────────────────────────────
    DIAGNOSIS_LATENCY_SECONDS = Histogram(
        "clinical_diagnosis_latency_seconds",
        "End-to-end request latency in seconds",
        ["mode", "use_rag"],
        buckets=(0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0),
    )

    RAG_RETRIEVAL_LATENCY_SECONDS = Histogram(
        "clinical_rag_retrieval_latency_seconds",
        "RAG knowledge base retrieval latency in seconds",
        buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
    )

    NER_LATENCY_SECONDS = Histogram(
        "clinical_ner_latency_seconds",
        "NER extraction latency in seconds",
        buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    )

    DIAGNOSES_COUNT = Histogram(
        "clinical_diagnoses_generated_count",
        "Number of diagnoses generated per request",
        buckets=(1, 3, 5, 10, 15, 20),
    )

    # ── Gauge Metrics ────────────────────────────────────────────────────────
    ACTIVE_REQUESTS = Gauge(
        "clinical_active_requests",
        "Number of currently active in-flight requests",
    )

    KB_INDEX_SIZE = Gauge(
        "clinical_kb_index_diseases",
        "Number of disease entries loaded in the RAG knowledge base index",
    )


def record_request(
    mode: str,
    use_rag: bool,
    status: str,
    latency_s: float,
    diagnoses_count: int = 0,
    parse_success: bool = True,
):
    """Record request counters and latencies."""
    if not PROMETHEUS_AVAILABLE:
        return

    try:
        DIAGNOSIS_REQUESTS_TOTAL.labels(
            mode=mode,
            use_rag=str(use_rag).lower(),
            status=status,
        ).inc()

        DIAGNOSIS_LATENCY_SECONDS.labels(
            mode=mode,
            use_rag=str(use_rag).lower(),
        ).observe(latency_s)

        if diagnoses_count > 0:
            DIAGNOSES_COUNT.observe(diagnoses_count)

        if not parse_success:
            PARSE_ERRORS_TOTAL.labels(mode=mode).inc()
    except Exception as exc:
        log.error(f"Failed to record Prometheus request metric: {exc}")


def record_llm_failover(from_provider: str, to_provider: str, reason: str):
    """Record a cloud LLM provider failover event."""
    if PROMETHEUS_AVAILABLE:
        try:
            LLM_FAILOVERS_TOTAL.labels(
                from_provider=from_provider,
                to_provider=to_provider,
                reason=reason,
            ).inc()
        except Exception:
            pass


def record_retrieval_fallback(from_mode: str, to_mode: str, reason: str):
    """Record a RAG retrieval failover (e.g., hybrid -> hybrid_cohere or lexical_fallback)."""
    if PROMETHEUS_AVAILABLE:
        try:
            RETRIEVAL_FALLBACKS_TOTAL.labels(
                from_mode=from_mode,
                to_mode=to_mode,
                reason=reason[:64],
            ).inc()
        except Exception:
            pass


def record_cache_hit(cache_type: str = "redis"):
    """Record a cache hit."""
    if PROMETHEUS_AVAILABLE:
        try:
            CACHE_HITS_TOTAL.labels(cache_type=cache_type).inc()
        except Exception:
            pass


def record_ner_latency(latency_s: float):
    """Record NER extraction timing."""
    if PROMETHEUS_AVAILABLE:
        try:
            NER_LATENCY_SECONDS.observe(latency_s)
        except Exception:
            pass


def record_rag_latency(latency_s: float):
    """Record RAG vector search timing."""
    if PROMETHEUS_AVAILABLE:
        try:
            RAG_RETRIEVAL_LATENCY_SECONDS.observe(latency_s)
        except Exception:
            pass


def get_prometheus_output() -> tuple[bytes, str]:
    """Export metrics in Prometheus text format."""
    if not PROMETHEUS_AVAILABLE:
        return b"# Prometheus metrics client not installed\n", "text/plain"
    return generate_latest(), CONTENT_TYPE_LATEST
