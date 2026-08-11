"""
tests/test_api.py

Unit and integration tests for the FastAPI Clinical Differential Diagnosis API.
Runs without GPU requirement using TestClient and mock pipeline state.
"""

import sys
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api.main import app


@pytest.fixture
def client():
    """TestClient fixture with lifespan startup execution."""
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "model_id" in data
        assert "timestamp" in data


class TestMetricsEndpoints:
    """Tests for /metrics and /metrics/prometheus endpoints."""

    def test_json_metrics_returns_200(self, client):
        response = client.get("/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "total_requests" in data
        assert "cache_hit_rate" in data

    def test_prometheus_metrics_returns_200(self, client):
        response = client.get("/metrics/prometheus")
        assert response.status_code == 200


class TestDiagnoseEndpoint:
    """Tests for POST /diagnose endpoint."""

    def test_diagnose_valid_request(self, client):
        payload = {
            "clinical_text": (
                "A 45-year-old male presents with crushing substernal chest pain "
                "radiating to left arm with diaphoresis and ST elevation on ECG."
            ),
            "demographics": "45-year-old male",
            "chief_complaint": "Chest pain",
            "mode": "cot",
            "use_rag": True,
            "top_k": 5,
        }
        response = client.post("/diagnose", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "case_id" in data
        assert data["mode"] == "cot"
        assert len(data["differential_diagnoses"]) > 0
        assert data["differential_diagnoses"][0]["rank"] == 1
        assert "diagnosis" in data["differential_diagnoses"][0]

    def test_diagnose_empty_text_returns_422(self, client):
        payload = {
            "clinical_text": "",
            "mode": "cot",
        }
        response = client.post("/diagnose", json=payload)
        # Validation error or error response
        assert response.status_code in (400, 422)


class TestCacheEndpoint:
    """Tests for DELETE /cache endpoint."""

    def test_flush_cache(self, client):
        response = client.delete("/cache")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "flushed_keys" in data
