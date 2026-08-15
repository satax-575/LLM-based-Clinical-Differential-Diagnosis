"""
conftest.py — Shared pytest fixtures for the Clinical Differential Diagnosis test suite.
"""

import sys
import os
from pathlib import Path

import pytest

# Ensure project root is on PYTHONPATH so imports resolve
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).parent


@pytest.fixture(scope="session")
def pipeline_config_path(project_root) -> Path:
    return project_root / "configs" / "pipeline_config.yaml"


@pytest.fixture(scope="session")
def model_config_path(project_root) -> Path:
    return project_root / "configs" / "model_config.yaml"


@pytest.fixture(scope="session")
def sample_clinical_text() -> str:
    return (
        "A 55-year-old male presents with acute onset substernal chest pain "
        "radiating to the left arm, accompanied by diaphoresis and shortness of breath. "
        "BP 145/90, HR 108, SpO2 94%. ECG shows 2mm ST elevation in leads V2-V5."
    )


@pytest.fixture(scope="session")
def sample_demographics() -> str:
    return "55-year-old male"


@pytest.fixture(scope="session")
def sample_chief_complaint() -> str:
    return "Acute substernal chest pain"
