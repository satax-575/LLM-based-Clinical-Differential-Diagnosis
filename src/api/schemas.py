"""
api/schemas.py

Pydantic data models for the FastAPI Clinical Differential Diagnosis backend.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EntityItem(BaseModel):
    """Extracted clinical entity item."""
    text: str
    label: str
    start: int = -1
    end: int = -1
    confidence: float = 1.0
    negated: bool = False
    uncertain: bool = False
    source: str = "unknown"
    umls_cui: Optional[str] = None
    umls_name: Optional[str] = None


class DiagnosisItem(BaseModel):
    """Ranked differential diagnosis item."""
    rank: int
    diagnosis: str
    icd10: Optional[str] = None
    likelihood: str = "unknown"  # "high" | "moderate" | "low" | "unknown"
    supporting_features: List[str] = Field(default_factory=list)
    against_features: List[str] = Field(default_factory=list)
    next_steps: str = ""


class RetrievedDisease(BaseModel):
    """Disease retrieved from FAISS knowledge base."""
    disease: Dict[str, Any]
    score: float
    rank: int


class DiagnosisRequest(BaseModel):
    """Request schema for generating differential diagnosis for a clinical case."""
    clinical_text: str = Field(
        ...,
        description="Clinical presentation, case report, or history of present illness text.",
        example="A 45-year-old male presents with sudden onset crushing substernal chest pain radiating to left arm, accompanied by diaphoresis and nausea. BP 140/90, HR 105, ECG shows 2mm ST elevation in leads V1-V4."
    )
    demographics: Optional[str] = Field(
        default=None,
        description="Patient demographic summary (e.g. '45-year-old male')",
        example="45-year-old male"
    )
    chief_complaint: Optional[str] = Field(
        default=None,
        description="Chief complaint string",
        example="Substernal chest pain"
    )
    mode: str = Field(
        default="cot",
        description="Reasoning mode: 'cot' (Chain-of-Thought) or 'direct' (baseline)",
        example="cot"
    )
    use_rag: bool = Field(
        default=True,
        description="Whether to retrieve background disease knowledge from FAISS index",
        example=True
    )
    use_cache: bool = Field(
        default=True,
        description="Whether to check and update Redis/memory cache",
        example=True
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Number of ranked differential diagnoses to return",
        example=10
    )
    case_id: Optional[str] = Field(
        default=None,
        description="Optional unique identifier for tracing/logging",
        example="case_001"
    )


class DiagnosisResponse(BaseModel):
    """Response schema containing ranked differential diagnoses and clinical reasoning."""
    case_id: str
    mode: str
    use_rag: bool
    differential_diagnoses: List[DiagnosisItem]
    reasoning_steps: List[str] = Field(default_factory=list)
    reasoning_summary: str = ""
    parse_success: bool = True
    generation_time_s: float
    structured_entities: Optional[Dict[str, List[EntityItem]]] = None
    retrieved_diseases: Optional[List[RetrievedDisease]] = None
    cached: bool = False
    raw_response: Optional[str] = None


class BatchDiagnosisRequest(BaseModel):
    """Request schema for batch diagnosis generation."""
    cases: List[DiagnosisRequest]


class BatchDiagnosisResponse(BaseModel):
    """Response schema for batch diagnosis generation."""
    total_cases: int
    successful_cases: int
    avg_latency_s: float
    results: List[DiagnosisResponse]


class HealthResponse(BaseModel):
    """API health status schema."""
    status: str
    model_id: str
    model_loaded: bool
    device: str
    quantization_4bit: bool
    faiss_index_loaded: bool
    redis_connected: bool
    timestamp: str


class MetricsResponse(BaseModel):
    """Inference metrics schema."""
    total_requests: int
    successful_requests: int
    failed_requests: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    avg_diagnoses_per_request: float
