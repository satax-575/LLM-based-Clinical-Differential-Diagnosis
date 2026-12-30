"""
preprocessing/entity_structurer.py

Entity fusion and structuring — merges outputs from SciSpaCy and PubMedBERT NER
into a unified, deduplicated entity schema with span-level conflict resolution.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

log = get_logger("preprocessing.entity_structurer")


@dataclass
class Entity:
    """Canonical entity representation post-fusion."""
    text: str
    label: str
    start: int
    end: int
    confidence: float = 1.0
    negated: bool = False
    uncertain: bool = False
    context: str = ""
    source: str = "unknown"       # "scispacy" | "pubmedbert" | "ensemble"
    umls_cui: Optional[str] = None
    umls_name: Optional[str] = None
    normalized_text: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
            "negated": self.negated,
            "uncertain": self.uncertain,
            "context": self.context,
            "source": self.source,
            "umls_cui": self.umls_cui,
            "umls_name": self.umls_name,
            "normalized_text": self.normalized_text or self.text,
        }


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """Check if two character spans overlap."""
    return not (a_end <= b_start or b_end <= a_start)


def _iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Compute Intersection over Union for two character spans."""
    inter_start = max(a_start, b_start)
    inter_end = min(a_end, b_end)
    intersection = max(0, inter_end - inter_start)
    union = (a_end - a_start) + (b_end - b_start) - intersection
    return intersection / union if union > 0 else 0.0


# ─── Label normalization mappings ─────────────────────────────────────────────

_SCISPACY_TO_CANONICAL = {
    # SciSpaCy entity labels → canonical schema
    "DISEASE": "DISEASE",
    "DISORDER": "DISEASE",
    "CHEMICAL": "DRUG",
    "DRUG": "DRUG",
    "SYMPTOM": "SYMPTOM",
    "SIGN_SYMPTOM": "SYMPTOM",
    "SIGN/SYMPTOM": "SYMPTOM",
    "PROCEDURE": "PROCEDURE",
    "MEDICAL_PROCEDURE": "PROCEDURE",
    "TEST": "LAB",
    "LAB_TEST": "LAB",
    "ANATOMY": "ANATOMY",
    "BODY_PART": "ANATOMY",
    "ORGANISM": "DISEASE",   # pathogens mapped to disease context
}

_PUBMEDBERT_TO_CANONICAL = {
    # BIO-tagged labels (unit tests / raw token output)
    "B-DISEASE": "DISEASE",
    "I-DISEASE": "DISEASE",
    "B-SYMPTOM": "SYMPTOM",
    "I-SYMPTOM": "SYMPTOM",
    "B-DRUG": "DRUG",
    "I-DRUG": "DRUG",
    "B-LAB": "LAB",
    "I-LAB": "LAB",
    "B-PROCEDURE": "PROCEDURE",
    "I-PROCEDURE": "PROCEDURE",
    # Plain canonical labels emitted by PubMedBERTNER._bio_to_entities()
    "DISEASE": "DISEASE",
    "SYMPTOM": "SYMPTOM",
    "DRUG": "DRUG",
    "LAB": "LAB",
    "PROCEDURE": "PROCEDURE",
}


class EntityFuser:
    """
    Merges NER outputs from multiple sources (SciSpaCy + PubMedBERT) into a
    single deduplicated entity list using span-level IoU matching.

    Fusion strategy:
    - PubMedBERT takes priority on overlapping spans (higher confidence for
      biomedical text from domain-specific fine-tuning).
    - SciSpaCy entities are added only if they don't overlap with PubMedBERT
      entities above `iou_threshold`.
    - Duplicate entities (same text, same label) are merged with max confidence.

    Parameters
    ----------
    iou_threshold : float
        IoU threshold above which two spans are considered the same entity.
    priority_source : str
        Which source takes priority on conflicts ("pubmedbert" | "scispacy").
    min_confidence : float
        Minimum confidence to include an entity.
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        priority_source: str = "pubmedbert",
        min_confidence: float = 0.6,
    ):
        self.iou_threshold = iou_threshold
        self.priority_source = priority_source
        self.min_confidence = min_confidence
        log.info(
            f"EntityFuser | iou_threshold={iou_threshold} | "
            f"priority={priority_source} | min_conf={min_confidence}"
        )

    def _normalize_label(self, label: str, source: str) -> Optional[str]:
        """Map source-specific labels to canonical schema."""
        if source == "scispacy":
            return _SCISPACY_TO_CANONICAL.get(label.upper())
        elif source == "pubmedbert":
            # For PubMedBERT BIO tags, strip B-/I- prefix
            canonical = _PUBMEDBERT_TO_CANONICAL.get(label.upper())
            return canonical
        return None

    def _raw_to_entities(
        self, raw: List[Dict[str, Any]], source: str
    ) -> List[Entity]:
        """Convert raw NER output dicts to Entity objects."""
        entities = []
        for item in raw:
            label = self._normalize_label(item.get("label", ""), source)
            if label is None:
                continue
            confidence = item.get("score", item.get("confidence", 1.0))
            if confidence < self.min_confidence:
                continue
            entities.append(Entity(
                text=item.get("text", "").strip(),
                label=label,
                start=item.get("start", -1),
                end=item.get("end", -1),
                confidence=confidence,
                negated=item.get("negated", False),
                uncertain=item.get("uncertain", False),
                context=item.get("context", ""),
                source=source,
                umls_cui=item.get("umls_cui"),
                umls_name=item.get("umls_name"),
            ))
        return entities

    def fuse(
        self,
        pubmedbert_entities: List[Dict[str, Any]],
        scispacy_entities: List[Dict[str, Any]],
    ) -> List[Entity]:
        """
        Fuse two entity lists into a unified, deduplicated list.

        Parameters
        ----------
        pubmedbert_entities : List[Dict]
            Raw entities from PubMedBERT NER.
        scispacy_entities : List[Dict]
            Raw entities from SciSpaCy NER.

        Returns
        -------
        List[Entity]
            Merged entity list.
        """
        primary = self._raw_to_entities(pubmedbert_entities, "pubmedbert")
        secondary = self._raw_to_entities(scispacy_entities, "scispacy")

        if self.priority_source == "scispacy":
            primary, secondary = secondary, primary

        fused: List[Entity] = list(primary)

        # Add secondary entities that don't overlap with primary
        for sec_ent in secondary:
            overlapping = False
            for prim_ent in primary:
                if sec_ent.start < 0 or prim_ent.start < 0:
                    # No span info — deduplicate by normalized text + label
                    if (sec_ent.text.lower() == prim_ent.text.lower()
                            and sec_ent.label == prim_ent.label):
                        overlapping = True
                        break
                else:
                    iou = _iou(sec_ent.start, sec_ent.end, prim_ent.start, prim_ent.end)
                    if iou >= self.iou_threshold:
                        overlapping = True
                        break

            if not overlapping:
                sec_ent.source = "scispacy_only"
                fused.append(sec_ent)

        # Mark ensemble entities (found by both)
        for ent in fused:
            if ent.source == "pubmedbert":
                for sec in secondary:
                    if (sec.text.lower() == ent.text.lower()
                            and sec.label == ent.label):
                        ent.source = "ensemble"
                        # Boost confidence for ensemble agreement
                        ent.confidence = min(1.0, ent.confidence + 0.05)
                        break

        log.debug(
            f"Entity fusion | primary={len(primary)} | secondary={len(secondary)} | "
            f"fused={len(fused)} | "
            f"ensemble={sum(1 for e in fused if e.source == 'ensemble')}"
        )
        return fused

    def to_dataframe(self, entities: List[Entity]) -> pd.DataFrame:
        """Convert fused entity list to a DataFrame for analysis."""
        return pd.DataFrame([e.to_dict() for e in entities])

    def group_by_type(
        self, entities: List[Entity]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Group entities by canonical label type."""
        grouped: Dict[str, List[Dict]] = {}
        for ent in entities:
            grouped.setdefault(ent.label, []).append(ent.to_dict())
        return grouped
