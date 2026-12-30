"""
src/ner/__init__.py

Cloud LLM-based clinical NER (zero local model weights).
"""

from src.ner.llm_ner import LLMClinicalNER, CANONICAL_LABELS

__all__ = [
    "LLMClinicalNER",
    "CANONICAL_LABELS",
]
