"""
retrieval/rag_retriever.py

This module handles RAG (Retrieval-Augmented Generation) for the diagnosis
pipeline. The idea: instead of asking the cloud LLM to diagnose from scratch, we first
fetch the most relevant disease knowledge from our KB index and inject it
into the prompt.
"""

from __future__ import annotations

import contextvars
import re
from typing import Any, Dict, List, Optional, Protocol, Tuple

from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.utils.logger import get_logger

_last_retrieval_mode: contextvars.ContextVar[str] = contextvars.ContextVar(
    "rag_last_retrieval_mode", default="none"
)
_last_fallback_reason: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "rag_last_fallback_reason", default=None
)


class DiseaseIndexer(Protocol):
    """Structural interface satisfied by TFIDFRetriever, BM25Retriever, and HybridRetriever."""

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]: ...
    def search_batch(self, queries: List[str], top_k: int = 5) -> List[List[Tuple[Dict[str, Any], float]]]: ...

log = get_logger("retrieval.rag_retriever")


class RAGRetriever:
    """
    Retrieval-Augmented Generation context provider for differential diagnosis.

    High-level flow:
    1. Turn structured NER entities into a natural-language query string
    2. Query the disease KB index (TF-IDF / BM25 / Hybrid RRF) for top-K entries
    3. Format each result into a clean prompt block the LLM can reason over
    4. Return both the raw hits (for downstream scoring) and the formatted string

    Parameters
    ----------
    indexer : DiseaseIndexer
        A loaded TF-IDF, BM25, or Hybrid retriever backed by the disease KB.
    top_k : int
        How many disease contexts to retrieve per query (default 5).
    max_context_tokens : int
        Rough per-block token budget — keeps the prompt from blowing up.
    include_symptoms : bool
        Whether to include the disease's classic symptom list in context.
    include_diagnostic_criteria : bool
        Whether to include formal diagnostic criteria text.
    include_epidemiology : bool
        Whether to include epidemiological background.
    """

    def __init__(
        self,
        indexer: DiseaseIndexer,
        top_k: int = 5,
        max_context_tokens: int = 512,
        include_symptoms: bool = True,
        include_diagnostic_criteria: bool = True,
        include_epidemiology: bool = True,
    ):
        self.indexer = indexer
        self.top_k = top_k
        self.max_context_tokens = max_context_tokens
        self.include_symptoms = include_symptoms
        self.include_diagnostic_criteria = include_diagnostic_criteria
        self.include_epidemiology = include_epidemiology
        log.info(f"RAGRetriever | top_k={top_k} | max_ctx_tokens={max_context_tokens}")

    def _build_query(
        self, structured_entities: Dict[str, List[Dict[str, Any]]]
    ) -> str:
        """
        Turn structured NER entities into a natural-language retrieval query.

        We only include positive (non-negated) findings so we don't accidentally
        retrieve diseases that were already ruled out. Negated findings are
        appended separately as an "Absent:" clause — still useful context for
        the embedder to steer away from those conditions.

        Parameters
        ----------
        structured_entities : Dict[str, List[Dict]]
            Grouped entity map produced by EntityFuser.

        Returns
        -------
        str
            A short clinical summary ready for embedding-based search.
        """
        query_parts = []

        # Positive symptoms — the most signal-rich part of the query
        symptoms = [
            e["text"] for e in structured_entities.get("SYMPTOM", [])
            if not e.get("negated", False)
        ]
        if symptoms:
            query_parts.append(f"Symptoms: {', '.join(symptoms[:10])}.")

        # Known comorbidities — helpful for ruling in/out overlapping conditions
        diseases = [
            e["text"] for e in structured_entities.get("DISEASE", [])
            if not e.get("negated", False)
        ]
        if diseases:
            query_parts.append(f"Known conditions: {', '.join(diseases[:5])}.")

        # Medications — useful for drug-disease interactions and treatment context
        drugs = [
            e["text"] for e in structured_entities.get("DRUG", [])
            if not e.get("negated", False)
        ]
        if drugs:
            query_parts.append(f"Current medications: {', '.join(drugs[:5])}.")

        # Lab findings — objective data that can strongly narrow the differential
        labs = [
            e["text"] for e in structured_entities.get("LAB", [])
            if not e.get("negated", False)
        ]
        if labs:
            query_parts.append(f"Lab findings: {', '.join(labs[:5])}.")

        # Negated findings — what the patient does NOT have; keeps retrieval honest
        negated = []
        for etype in ["SYMPTOM", "DISEASE"]:
            negated.extend([
                e["text"] for e in structured_entities.get(etype, [])
                if e.get("negated", False)
            ])
        if negated:
            query_parts.append(f"Absent: {', '.join(negated[:5])}.")

        query = " ".join(query_parts)
        log.debug(f"RAG query ({len(query)} chars): {query[:200]}")
        return query

    def _format_disease_context(
        self, disease: Dict[str, Any], rank: int, score: float
    ) -> str:
        """
        Format a single retrieved disease entry into a prompt-ready context block.

        The output is intentionally terse — we want to pack in enough detail
        for the LLM to reason with, but not so much that we blow the context
        window when there are multiple retrieved entries.

        Parameters
        ----------
        disease : Dict
            One entry from the disease knowledge base.
        rank : int
            1-indexed retrieval rank (1 = closest match).
        score : float
            Relevance/similarity score from the configured KB retriever.

        Returns
        -------
        str
            A formatted block ready to paste into the LLM prompt.
        """
        lines = [
            f"--- Retrieved Context #{rank} (similarity: {score:.3f}) ---",
            f"Disease: {disease.get('name', 'Unknown')}",
        ]

        if disease.get("icd10"):
            lines.append(f"ICD-10: {disease['icd10']}")

        if disease.get("description"):
            # Keep it to ~2 sentences so the description doesn't dominate
            desc = disease["description"]
            sentences = re.split(r'(?<=[.!?])\s+', desc)
            lines.append(f"Description: {' '.join(sentences[:2])}")

        if self.include_symptoms and disease.get("symptoms"):
            syms = disease["symptoms"][:10]
            lines.append(f"Classic symptoms: {', '.join(syms)}")

        if self.include_diagnostic_criteria and disease.get("diagnostic_criteria"):
            crit = disease["diagnostic_criteria"]
            if len(crit) > 200:
                crit = crit[:200] + "..."
            lines.append(f"Diagnostic criteria: {crit}")

        if self.include_epidemiology and disease.get("epidemiology"):
            epi = disease["epidemiology"]
            if len(epi) > 150:
                epi = epi[:150] + "..."
            lines.append(f"Epidemiology: {epi}")

        if disease.get("risk_factors"):
            rf = disease["risk_factors"][:5]
            lines.append(f"Risk factors: {', '.join(rf)}")

        return "\n".join(lines)

    @property
    def last_retrieval_mode(self) -> str:
        return _last_retrieval_mode.get()

    @property
    def last_fallback_reason(self) -> Optional[str]:
        return _last_fallback_reason.get()

    def retrieve(
        self,
        structured_entities: Dict[str, List[Dict[str, Any]]],
        patient_text: Optional[str] = None,
    ) -> Tuple[List[Dict], str]:
        """
        Retrieve relevant disease contexts for a single clinical case.

        If the entity map is too sparse to build a meaningful query (< 5 words),
        we fall back to using the raw patient text directly. This handles edge
        cases like very terse admission notes or NER failures.

        Parameters
        ----------
        structured_entities : Dict
            Structured NER entity map (output of EntityFuser).
        patient_text : str, optional
            Full normalized clinical text — used as fallback query.

        Returns
        -------
        Tuple[List[Dict], str]
            A tuple of:
            - List of retrieved disease dicts with rank and score
            - Formatted multi-block context string for LLM prompt injection
        """
        query = self._build_query(structured_entities)

        # Fall back to raw text if NER didn't extract enough signal
        if len(query.split()) < 5 and patient_text:
            log.warning(
                "Entity query too sparse (< 5 words); falling back to raw patient text"
            )
            query = patient_text[:500]

        if hasattr(self.indexer, "search_with_diagnostics") and callable(self.indexer.search_with_diagnostics):
            results, diag = self.indexer.search_with_diagnostics(query, top_k=self.top_k)
            if not results and patient_text:
                results, diag = self.indexer.search_with_diagnostics(patient_text[:800], top_k=self.top_k)
            _last_retrieval_mode.set(str(diag.get("mode", "hybrid")))
            _last_fallback_reason.set(diag.get("fallback_reason"))
        else:
            results = self.indexer.search(query, top_k=self.top_k)
            if not results and patient_text:
                results = self.indexer.search(patient_text[:800], top_k=self.top_k)
            _last_retrieval_mode.set(type(self.indexer).__name__.replace("Retriever", "").lower())
            _last_fallback_reason.set(None)

        context_blocks = []
        retrieved_diseases = []
        for rank, (disease, score) in enumerate(results, 1):
            context_block = self._format_disease_context(disease, rank, score)
            context_blocks.append(context_block)
            retrieved_diseases.append({"disease": disease, "score": score, "rank": rank})

        full_context = "\n\n".join(context_blocks)

        # BUG FIX: the original line `f"top_score={results[0][1]:.3f if results else 0:.3f}"`
        # is invalid Python — a conditional expression can't live inside a format spec.
        # We compute the value first, then format it.
        top_score = results[0][1] if results else 0.0
        log.debug(
            f"RAG retrieved {len(results)} contexts | top_score={top_score:.3f}"
        )
        return retrieved_diseases, full_context

    def retrieve_batch(
        self,
        cases: List[Dict[str, Any]],
    ) -> List[Tuple[List[Dict], str]]:
        """
        Batch retrieval for multiple cases.

        Builds all queries up front, then calls `indexer.search_batch()`.

        Parameters
        ----------
        cases : List[Dict]
            Each dict must have a 'structured_entities' key, and optionally
            a 'patient_text' key for the sparse-entity fallback.

        Returns
        -------
        List[Tuple[List[Dict], str]]
            One (retrieved_diseases, context_string) tuple per input case,
            in the same order as the input list.
        """
        queries = [
            self._build_query(case.get("structured_entities", {}))
            for case in cases
        ]
        batch_results = self.indexer.search_batch(queries, top_k=self.top_k)

        all_outputs = []
        for case_results in batch_results:
            context_blocks = []
            retrieved = []
            for rank, (disease, score) in enumerate(case_results, 1):
                context_blocks.append(
                    self._format_disease_context(disease, rank, score)
                )
                retrieved.append({"disease": disease, "score": score, "rank": rank})
            all_outputs.append((retrieved, "\n\n".join(context_blocks)))

        log.info(f"RAG batch | {len(cases)} cases processed")
        return all_outputs
