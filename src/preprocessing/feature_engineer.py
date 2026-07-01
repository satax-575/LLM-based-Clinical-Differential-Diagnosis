"""
preprocessing/feature_engineer.py

Feature engineering for clinical NLP — converts structured NER entity outputs
into machine-readable feature vectors for downstream diagnostic models.
"""

from __future__ import annotations

import re
import json
from typing import Dict, List, Optional, Tuple, Any
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.logger import get_logger

log = get_logger("preprocessing.feature_engineer")


# ─── Structured entity schema ──────────────────────────────────────────────────

ENTITY_TYPES = ["DISEASE", "SYMPTOM", "DRUG", "LAB", "PROCEDURE", "ANATOMY"]

# Canonical symptom severity descriptors
SEVERITY_KEYWORDS = {
    "severe": 3, "significant": 3, "marked": 3, "pronounced": 3,
    "moderate": 2, "notable": 2, "considerable": 2,
    "mild": 1, "slight": 1, "minimal": 1, "trace": 1,
    "none": 0, "absent": 0, "no": 0,
}

# Duration keywords → approximate days
DURATION_MAP = {
    "acute": 1, "sudden": 1, "abrupt": 1,
    "subacute": 7, "weeks": 14,
    "chronic": 90, "long-standing": 180, "years": 365,
    "hours": 0.1, "days": 1,
}

# Anatomical location categories
ANATOMICAL_REGIONS = [
    "head", "neck", "chest", "thorax", "abdomen", "pelvis",
    "back", "spine", "upper extremity", "lower extremity",
    "left", "right", "bilateral", "central", "peripheral",
]


class EntityStructurer:
    """
    Converts raw NER entity lists into structured clinical feature records.

    Each entity is normalized, deduplicated, and organized into a canonical
    schema with fields: text, entity_type, negated, uncertain, severity,
    duration, location, umls_cui (if available).
    """

    def __init__(self):
        log.info("EntityStructurer initialized")

    def structure_entities(
        self,
        entities: List[Dict[str, Any]],
        metadata: Optional[Dict] = None,
    ) -> Dict[str, List[Dict]]:
        """
        Structure raw NER entities into a typed, deduplicated entity map.

        Parameters
        ----------
        entities : List[Dict]
            Raw entities from NER pipeline:
            [{"text": "...", "label": "DISEASE", "start": 0, "end": 5,
              "negated": False, "uncertain": False, "score": 0.95}, ...]
        metadata : Dict, optional
            Case metadata (age, sex, etc.)

        Returns
        -------
        Dict[str, List[Dict]]
            Structured entities grouped by type:
            {"DISEASE": [...], "SYMPTOM": [...], "DRUG": [...], ...}
        """
        structured: Dict[str, List[Dict]] = {t: [] for t in ENTITY_TYPES}
        seen: Dict[str, set] = {t: set() for t in ENTITY_TYPES}

        for ent in entities:
            label = ent.get("label", "").upper()
            if label not in ENTITY_TYPES:
                continue

            text = ent.get("text", "").strip().lower()
            if not text or text in seen[label]:
                continue

            seen[label].add(text)
            structured[label].append({
                "text": text,
                "entity_type": label,
                "negated": ent.get("negated", False),
                "uncertain": ent.get("uncertain", False),
                "confidence": ent.get("score", 1.0),
                "severity": self._extract_severity(ent.get("context", "")),
                "duration": self._extract_duration(ent.get("context", "")),
                "location": self._extract_location(ent.get("context", "")),
                "umls_cui": ent.get("umls_cui", None),
                "span": (ent.get("start", -1), ent.get("end", -1)),
            })

        return structured

    def _extract_severity(self, context: str) -> Optional[int]:
        """Extract severity score (0-3) from surrounding context."""
        context_lower = context.lower()
        for keyword, score in sorted(SEVERITY_KEYWORDS.items(), key=lambda x: -x[1]):
            if keyword in context_lower:
                return score
        return None

    def _extract_duration(self, context: str) -> Optional[str]:
        """Extract duration description from context."""
        patterns = [
            r"(\d+)\s*(years?|months?|weeks?|days?|hours?)\s*(?:ago|duration|history)?",
            r"(?:since|for|over)\s+(?:the\s+)?(?:past\s+)?(\d+)\s*(years?|months?|weeks?|days?)",
            r"(acute|subacute|chronic|long-?standing)",
        ]
        for pattern in patterns:
            match = re.search(pattern, context, re.IGNORECASE)
            if match:
                return match.group(0).strip()
        return None

    def _extract_location(self, context: str) -> Optional[str]:
        """Extract anatomical location from context."""
        context_lower = context.lower()
        for region in ANATOMICAL_REGIONS:
            if region in context_lower:
                return region
        return None


class ClinicalFeatureEngineer:
    """
    Transforms structured entity records into ML-ready feature matrices.

    Features engineered:
    - Entity presence/absence vectors (MultiLabelBinarizer)
    - Symptom count and diversity features
    - Severity profile (mean, max, min across symptoms)
    - Temporal features (acute vs. chronic pattern)
    - Demographic features (age, sex)
    - TF-IDF bag-of-symptoms for similarity computations
    - Negation ratio (% of entities that are negated)

    Parameters
    ----------
    max_tfidf_features : int
        Max features for TF-IDF vectorization of symptom texts.
    include_negated : bool
        Whether to include negated entities as features.
    """

    def __init__(
        self,
        max_tfidf_features: int = 500,
        include_negated: bool = False,
    ):
        self.max_tfidf_features = max_tfidf_features
        self.include_negated = include_negated

        self.mlbs: Dict[str, MultiLabelBinarizer] = {}
        self.scaler = StandardScaler()
        self.tfidf = TfidfVectorizer(
            max_features=max_tfidf_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
        )
        self._fitted = False
        log.info(
            f"ClinicalFeatureEngineer | "
            f"max_tfidf={max_tfidf_features} | include_negated={include_negated}"
        )

    def _get_entity_texts(
        self, structured: Dict[str, List[Dict]], entity_type: str
    ) -> List[str]:
        """Get entity texts for a given type, optionally filtering negated."""
        entities = structured.get(entity_type, [])
        if not self.include_negated:
            entities = [e for e in entities if not e["negated"]]
        return [e["text"] for e in entities]

    def _compute_severity_features(
        self, structured: Dict[str, List[Dict]]
    ) -> Dict[str, float]:
        """Compute severity statistics across all symptoms."""
        severities = []
        for etype in ENTITY_TYPES:
            for ent in structured.get(etype, []):
                if ent["severity"] is not None and not ent["negated"]:
                    severities.append(ent["severity"])

        if not severities:
            return {
                "severity_mean": 0.0,
                "severity_max": 0.0,
                "severity_min": 0.0,
                "severity_std": 0.0,
                "n_severe_symptoms": 0,
            }

        return {
            "severity_mean": float(np.mean(severities)),
            "severity_max": float(np.max(severities)),
            "severity_min": float(np.min(severities)),
            "severity_std": float(np.std(severities)),
            "n_severe_symptoms": int(sum(1 for s in severities if s >= 3)),
        }

    def _compute_entity_count_features(
        self, structured: Dict[str, List[Dict]]
    ) -> Dict[str, int]:
        """Count entities per type (positive, negated, uncertain)."""
        features = {}
        for etype in ENTITY_TYPES:
            entities = structured.get(etype, [])
            features[f"n_{etype.lower()}"] = len(entities)
            features[f"n_{etype.lower()}_negated"] = sum(
                1 for e in entities if e["negated"]
            )
            features[f"n_{etype.lower()}_uncertain"] = sum(
                1 for e in entities if e["uncertain"]
            )
        return features

    def _compute_negation_features(
        self, structured: Dict[str, List[Dict]]
    ) -> Dict[str, float]:
        """Compute negation ratio and uncertainty ratio across all entities."""
        all_entities = []
        for etype in ENTITY_TYPES:
            all_entities.extend(structured.get(etype, []))

        n_total = len(all_entities) or 1
        n_negated = sum(1 for e in all_entities if e["negated"])
        n_uncertain = sum(1 for e in all_entities if e["uncertain"])

        return {
            "negation_ratio": n_negated / n_total,
            "uncertainty_ratio": n_uncertain / n_total,
            "n_total_entities": n_total,
        }

    def _compute_symptom_profile_str(
        self, structured: Dict[str, List[Dict]]
    ) -> str:
        """Convert symptoms + diseases to a string for TF-IDF."""
        tokens = []
        for etype in ["SYMPTOM", "DISEASE", "ANATOMY"]:
            tokens.extend(self._get_entity_texts(structured, etype))
        return " ".join(tokens)

    def fit_transform(
        self, records: List[Dict[str, Any]]
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Fit feature engineering pipeline and transform records.

        Parameters
        ----------
        records : List[Dict]
            List of structured entity dicts from EntityStructurer.

        Returns
        -------
        Tuple[np.ndarray, List[str]]
            (feature_matrix, feature_names)
        """
        log.info(f"Fitting feature engineer on {len(records)} records...")

        # 1. MultiLabelBinarizer for each entity type
        mlb_features_list = []
        mlb_feature_names = []
        for etype in ENTITY_TYPES:
            entity_lists = [
                self._get_entity_texts(r.get("structured_entities", {}), etype)
                for r in records
            ]
            mlb = MultiLabelBinarizer()
            mlb_arr = mlb.fit_transform(entity_lists)
            self.mlbs[etype] = mlb
            mlb_features_list.append(mlb_arr)
            mlb_feature_names.extend([f"{etype}::{c}" for c in mlb.classes_])

        # 2. TF-IDF on symptom profile strings
        symptom_strings = [
            self._compute_symptom_profile_str(r.get("structured_entities", {}))
            for r in records
        ]
        tfidf_arr = self.tfidf.fit_transform(symptom_strings).toarray()
        tfidf_names = [f"tfidf::{v}" for v in self.tfidf.get_feature_names_out()]

        # 3. Numeric features
        numeric_rows = []
        for r in records:
            se = r.get("structured_entities", {})
            row = {}
            row.update(self._compute_entity_count_features(se))
            row.update(self._compute_severity_features(se))
            row.update(self._compute_negation_features(se))
            # Demographic features
            row["age"] = r.get("age", 0) or 0
            row["sex_female"] = int(str(r.get("sex", "")).lower() in ("f", "female"))
            numeric_rows.append(row)

        numeric_df = pd.DataFrame(numeric_rows).fillna(0)
        numeric_arr = self.scaler.fit_transform(numeric_df.values)
        numeric_names = [f"num::{c}" for c in numeric_df.columns]

        # Concatenate all features
        X = np.hstack(mlb_features_list + [tfidf_arr, numeric_arr])
        feature_names = mlb_feature_names + tfidf_names + numeric_names

        self._fitted = True
        log.info(f"Feature matrix shape: {X.shape} | {len(feature_names)} features")
        return X, feature_names

    def transform(self, records: List[Dict[str, Any]]) -> np.ndarray:
        """Transform new records using fitted pipeline."""
        if not self._fitted:
            raise RuntimeError("Call fit_transform() first.")

        mlb_features_list = []
        for etype in ENTITY_TYPES:
            entity_lists = [
                self._get_entity_texts(r.get("structured_entities", {}), etype)
                for r in records
            ]
            mlb_arr = self.mlbs[etype].transform(entity_lists)
            mlb_features_list.append(mlb_arr)

        symptom_strings = [
            self._compute_symptom_profile_str(r.get("structured_entities", {}))
            for r in records
        ]
        tfidf_arr = self.tfidf.transform(symptom_strings).toarray()

        numeric_rows = []
        for r in records:
            se = r.get("structured_entities", {})
            row = {}
            row.update(self._compute_entity_count_features(se))
            row.update(self._compute_severity_features(se))
            row.update(self._compute_negation_features(se))
            row["age"] = r.get("age", 0) or 0
            row["sex_female"] = int(str(r.get("sex", "")).lower() in ("f", "female"))
            numeric_rows.append(row)

        numeric_df = pd.DataFrame(numeric_rows).fillna(0)
        numeric_arr = self.scaler.transform(numeric_df.values)

        return np.hstack(mlb_features_list + [tfidf_arr, numeric_arr])

    def get_top_features(
        self, feature_names: List[str], X: np.ndarray, top_n: int = 20
    ) -> pd.DataFrame:
        """
        Return top N most informative features by variance.

        Useful for exploratory analysis and debugging feature quality.
        """
        variances = np.var(X, axis=0)
        top_idx = np.argsort(variances)[::-1][:top_n]
        return pd.DataFrame({
            "feature": [feature_names[i] for i in top_idx],
            "variance": variances[top_idx],
        })
