"""
Quick verification script for cloud-only module imports and basic contracts.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

errors = []

checks = [
    ("src.utils.settings", "from src.utils.settings import Settings, get_settings"),
    ("src.llm.client", "from src.llm.client import CloudLLMClient, ProviderConfig"),
    ("src.ner.llm_ner", "from src.ner.llm_ner import LLMClinicalNER"),
    ("src.retrieval.tfidf_retriever", "from src.retrieval.tfidf_retriever import TFIDFRetriever"),
    ("src.retrieval.rag_retriever", "from src.retrieval.rag_retriever import RAGRetriever"),
    ("src.diagnosis.differential_generator", "from src.diagnosis.differential_generator import DifferentialDiagnosisGenerator"),
    ("src.api.schemas", "from src.api.schemas import DiagnosisRequest, DiagnosisResponse"),
    ("src.api.auth", "from src.api.auth import APIKeyMiddleware"),
    ("src.api.cache", "from src.api.cache import ResponseCache"),
    ("src.api.streaming", "from src.api.streaming import stream_diagnosis"),
    ("src.api.metrics_exporter", "from src.api.metrics_exporter import record_request, get_prometheus_output"),
    ("src.api.main", "from src.api.main import app"),
    ("src.evaluation.metrics", "from src.evaluation.metrics import top_k_accuracy, mean_reciprocal_rank"),
    ("src.evaluation.error_taxonomy", "from src.evaluation.error_taxonomy import ErrorTaxonomyAnalyzer"),
]

for name, stmt in checks:
    try:
        exec(stmt, {})
        print(f"[OK] {name}")
    except Exception as exc:
        errors.append(f"[FAIL] {name} — {exc}")

print()
if errors:
    for err in errors:
        print(f"  {err}")
    sys.exit(1)
print(f"All {len(checks)} cloud-only import checks passed!")
