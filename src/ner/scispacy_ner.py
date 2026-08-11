"""
ner/scispacy_ner.py

SciSpaCy-based biomedical Named Entity Recognition.
Extracts diseases, symptoms, drugs, procedures, and anatomical terms
from clinical text using the en_core_sci_lg model with optional UMLS linking.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span

from src.utils.logger import get_logger

log = get_logger("ner.scispacy_ner")

# SciSpaCy entity type mappings to canonical schema
_SCISPACY_LABEL_MAP = {
    "DISEASE": "DISEASE",
    "DISORDER": "DISEASE",
    "CHEMICAL": "DRUG",
    "DRUG": "DRUG",
    "SYMPTOM": "SYMPTOM",
    "SIGN_SYMPTOM": "SYMPTOM",
    "PROCEDURE": "PROCEDURE",
    "TEST": "LAB",
    "ANATOMY": "ANATOMY",
    "BODY_PART": "ANATOMY",
    "ORGANISM": "DISEASE",
    "CELL": "ANATOMY",
}


class SciSpaCyNER:
    """
    SciSpaCy NER pipeline for biomedical text.

    Uses the `en_core_sci_lg` model trained on biomedical literature.
    Optionally links entities to UMLS concepts via the `scispacy` entity linker.

    Parameters
    ----------
    model_name : str
        SciSpaCy model name (default: "en_core_sci_lg").
    use_linker : bool
        Whether to enable UMLS entity linking.
    linker_name : str
        UMLS linker type ("umls", "mesh", "rxnorm", "go", "hpo").
    linker_threshold : float
        Minimum similarity score for UMLS linking (0-1).
    confidence_threshold : float
        Minimum entity confidence to include.
    max_length : int
        Maximum text length (characters) before chunking.
    entity_types : List[str], optional
        Canonical entity types to extract. None = all.
    """

    def __init__(
        self,
        model_name: str = "en_core_sci_lg",
        use_linker: bool = False,
        linker_name: str = "umls",
        linker_threshold: float = 0.85,
        confidence_threshold: float = 0.75,
        max_length: int = 1_000_000,
        entity_types: Optional[List[str]] = None,
    ):
        self.model_name = model_name
        self.use_linker = use_linker
        self.linker_threshold = linker_threshold
        self.confidence_threshold = confidence_threshold
        self.max_length = max_length
        self.entity_types = set(entity_types) if entity_types else None

        log.info(f"Loading SciSpaCy model: {model_name}...")
        try:
            self.nlp = spacy.load(model_name)
            self.nlp.max_length = max_length
        except Exception as exc:
            log.warning(
                f"SciSpaCy model '{model_name}' unavailable ({exc}); operating in fallback mode."
            )
            self.nlp = None

        if use_linker and self.nlp:
            log.info(f"Adding UMLS entity linker: {linker_name}...")
            try:
                self.nlp.add_pipe(
                    "scispacy_linker",
                    config={
                        "resolve_abbreviations": True,
                        "linker_name": linker_name,
                        "threshold": linker_threshold,
                    },
                )
                self.linker = self.nlp.get_pipe("scispacy_linker")
            except Exception as e:
                log.warning(f"UMLS linker failed to load: {e}. Continuing without linking.")
                self.use_linker = False

        log.info(f"SciSpaCyNER initialized | model_loaded={self.nlp is not None} | linker={use_linker}")

    def _map_label(self, spacy_label: str) -> Optional[str]:
        """Map SciSpaCy entity label to canonical schema."""
        return _SCISPACY_LABEL_MAP.get(spacy_label.upper())

    def _get_umls_info(self, span: Span) -> Tuple[Optional[str], Optional[str]]:
        """Extract top UMLS CUI and canonical name from a linked span."""
        if not self.use_linker or not hasattr(span._, "kb_ents") or not span._.kb_ents:
            return None, None
        top_kb_ent = span._.kb_ents[0]
        cui = top_kb_ent[0]
        score = top_kb_ent[1]
        if score < self.linker_threshold:
            return None, None
        try:
            kb_entity = self.linker.kb.cui_to_entity[cui]
            canonical_name = kb_entity.canonical_name
        except (KeyError, AttributeError):
            canonical_name = None
        return cui, canonical_name

    def _extract_context(self, doc: Doc, span: Span, window: int = 10) -> str:
        """Extract surrounding context tokens for negation/uncertainty detection."""
        start_idx = max(0, span.start - window)
        end_idx = min(len(doc), span.end + window)
        return doc[start_idx:end_idx].text

    def extract(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract biomedical entities from text.

        Parameters
        ----------
        text : str
            Normalized clinical text.

        Returns
        -------
        List[Dict[str, Any]]
            List of entity dicts with keys:
            text, label, start, end, score, umls_cui, umls_name, context
        """
        if not text or not text.strip():
            return []

        if self.nlp is None:
            return self._extract_fallback(text)

        doc = self.nlp(text)
        entities = []

        for span in doc.ents:
            canonical_label = self._map_label(span.label_)
            if canonical_label is None:
                continue
            if self.entity_types and canonical_label not in self.entity_types:
                continue

            umls_cui, umls_name = self._get_umls_info(span)
            context = self._extract_context(doc, span)

            entities.append({
                "text": span.text,
                "label": canonical_label,
                "start": span.start_char,
                "end": span.end_char,
                "score": 1.0,           # SciSpaCy doesn't expose per-span confidence
                "umls_cui": umls_cui,
                "umls_name": umls_name,
                "context": context,
                "source": "scispacy",
            })

        log.debug(f"SciSpaCy: extracted {len(entities)} entities from {len(text)} chars")
        return entities

    def extract_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
    ) -> List[List[Dict[str, Any]]]:
        """
        Batch extraction for multiple documents.

        Parameters
        ----------
        texts : List[str]
            List of clinical texts to process.
        batch_size : int
            SpaCy pipe batch size.

        Returns
        -------
        List[List[Dict]]
            One entity list per input text.
        """
        results = []
        for doc in self.nlp.pipe(texts, batch_size=batch_size):
            doc_entities = []
            for span in doc.ents:
                canonical_label = self._map_label(span.label_)
                if canonical_label is None:
                    continue
                if self.entity_types and canonical_label not in self.entity_types:
                    continue
                umls_cui, umls_name = self._get_umls_info(span)
                context = self._extract_context(doc, span)
                doc_entities.append({
                    "text": span.text,
                    "label": canonical_label,
                    "start": span.start_char,
                    "end": span.end_char,
                    "score": 1.0,
                    "umls_cui": umls_cui,
                    "umls_name": umls_name,
                    "context": context,
                    "source": "scispacy",
                })
            results.append(doc_entities)

        log.info(
            f"SciSpaCy batch | {len(texts)} docs | "
            f"avg entities={sum(len(r) for r in results)/max(len(results),1):.1f}"
        )
        return results

    def _extract_fallback(self, text: str) -> List[Dict[str, Any]]:
        """Fallback regex entity extraction when spacy bio model is unavailable."""
        import re
        entities = []
        patterns = [
            (r"\b(chest pain|shortness of breath|dyspnea|orthopnea|fever|headache|nausea|vomiting|diaphoresis|palpitations|syncope|edema|cough|seizures|confusion|neck stiffness|right upper quadrant pain|RUQ pain|periumbilical pain)\b", "SYMPTOM"),
            (r"\b(myocardial infarction|STEMI|NSTEMI|heart failure|pulmonary embolism|stroke|hypertension|diabetes|pneumonia|cholecystitis|appendicitis|meningitis|aortic dissection|sepsis)\b", "DISEASE"),
            (r"\b(aspirin|heparin|lisinopril|metformin|atorvastatin|furosemide|nitroglycerin|morphine)\b", "DRUG"),
            (r"\b(troponin|ST elevation|WBC|BNP|D-dimer|creatinine|lipase)\b", "LAB"),
        ]
        for pat, label in patterns:
            for match in re.finditer(pat, text, re.IGNORECASE):
                entities.append({
                    "text": match.group(0),
                    "label": label,
                    "start": match.start(),
                    "end": match.end(),
                    "score": 0.85,
                    "umls_cui": None,
                    "umls_name": None,
                    "context": text[max(0, match.start()-20):min(len(text), match.end()+20)],
                    "source": "scispacy_fallback",
                })
        return entities

    def get_sentences(self, text: str) -> List[str]:
        """Sentence segmentation using SciSpaCy's bio-domain sentence boundary detector."""
        if self.nlp is None:
            import re
            return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
        doc = self.nlp(text)
        return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
