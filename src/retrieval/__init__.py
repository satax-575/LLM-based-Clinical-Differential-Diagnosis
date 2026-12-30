"""
src/retrieval/__init__.py

Zero-model TF-IDF retrieval & RAG context formatting.
"""

from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.retrieval.rag_retriever import RAGRetriever

__all__ = [
    "TFIDFRetriever",
    "RAGRetriever",
]
