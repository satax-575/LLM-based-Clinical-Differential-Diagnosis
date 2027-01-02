"""
api/schemas.py

Pydantic v2 request/response models for the Cloud-Only Clinical Differential Diagnosis API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

CDS_DISCLAIMER_TEXT = (
    "Clinical Decision Support Only — NOT a medical diagnosis. Outputs are generated "
    "by an AI model from provided text and must be verified by a licensed clinician "
    "before any clinical decision or action."
)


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
    icd10_status: Optional[str] = None
    icd10_official_desc: Optional[str] = None
    likelihood: str = "unknown"
    supporting_features: List[str] = Field(default_factory=list)
    against_features: List[str] = Field(default_factory=list)
    next_steps: str = ""


class RetrievedDisease(BaseModel):
    """Disease retrieved from the zero-model TF-IDF knowledge base."""
    disease: Dict[str, Any]
    score: float
    rank: int


class DiagnosisRequest(BaseModel):
    """Request schema for generating differential diagnosis for a clinical case."""
    clinical_text: str = Field(
        ...,
        min_length=1,
        max_length=20000,
        description="Clinical presentation, case report, or HPI text (max 20,000 chars).",
    )
    demographics: Optional[str] = Field(default=None, max_length=200)
    chief_complaint: Optional[str] = Field(default=None, max_length=500)
    mode: Literal["cot", "direct"] = Field(
        default="cot",
        description="Reasoning mode: 'cot' (Chain-of-Thought) or 'direct' (baseline).",
    )
    use_ner: bool = Field(
        default=True,
        description="Run cloud LLM entity extraction (set false to halve free-tier API calls).",
    )
    use_rag: bool = Field(
        default=True,
        description="Retrieve background disease knowledge from TF-IDF KB index.",
    )
    use_cache: bool = Field(
        default=True,
        description="Check and update optional Redis cache.",
    )
    top_k: int = Field(default=10, ge=1, le=20)
    case_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("clinical_text")
    @classmethod
    def clinical_text_not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("clinical_text must not be empty or whitespace-only.")
        return v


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
    provider: str = "unknown"
    model_id: str = "unknown"
    retrieval_mode: str = "none"
    retrieval_fallback_reason: Optional[str] = None
    disclaimer: str = CDS_DISCLAIMER_TEXT


class BatchDiagnosisRequest(BaseModel):
    """Request schema for batch diagnosis generation (capped at 20 cases/request)."""
    cases: List[DiagnosisRequest] = Field(..., min_length=1, max_length=20)


class BatchDiagnosisResponse(BaseModel):
    """Response schema for batch diagnosis generation."""
    total_cases: int
    successful_cases: int
    avg_latency_s: float
    results: List[DiagnosisResponse]


class HealthResponse(BaseModel):
    """API health status schema."""
    status: str
    provider: str
    model_id: str
    llm_configured: bool
    model_loaded: bool
    kb_index_loaded: bool
    kb_disease_count: int = 0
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
