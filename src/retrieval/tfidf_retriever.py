"""
retrieval/tfidf_retriever.py

Zero-model, zero-pickle TF-IDF disease knowledge base indexer & retriever.
Replaces local SentenceTransformer + FAISS with scikit-learn TF-IDF cosine
similarity (<5 MB RAM, instant startup, zero model downloads, zero API limits).

Artifacts saved (no pickle — safe against deserialization attacks):
- tfidf_matrix.npz   (CSR sparse float32 L2-normalized matrix)
- vectorizer.json    (vocabulary + IDF weights + vectorizer params)
- diseases.json      (disease metadata list)
- index_config.json  (index metadata & timestamp)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.utils.logger import get_logger

log = get_logger("retrieval.tfidf_retriever")

# Clinical synonym expansion applied to both indexed documents and queries
# so lexical retrieval catches common abbreviation/term mismatches.
_CLINICAL_SYNONYMS: Dict[str, str] = {
    "sob": "shortness of breath dyspnea",
    "dyspnea": "shortness of breath dyspnea",
    "mi": "myocardial infarction heart attack",
    "stemi": "st elevation myocardial infarction",
    "pe": "pulmonary embolism",
    "dvt": "deep vein thrombosis",
    "htn": "hypertension high blood pressure",
    "dm": "diabetes mellitus",
    "t1dm": "type 1 diabetes mellitus",
    "t2dm": "type 2 diabetes mellitus",
    "dka": "diabetic ketoacidosis",
    "cad": "coronary artery disease",
    "hf": "heart failure",
    "chf": "congestive heart failure",
    "sah": "subarachnoid hemorrhage",
    "ruq": "right upper quadrant",
    "rlq": "right lower quadrant",
    "jvd": "jugular venous distension",
    "lp": "lumbar puncture",
    "ct": "computed tomography",
    "cxr": "chest x-ray",
    "ecg": "electrocardiogram",
    "ekg": "electrocardiogram",
    "diaphoresis": "sweating diaphoresis",
}


def _expand_synonyms(text: str) -> str:
    """Append canonical synonym tokens for clinical terms present in text."""
    lower = text.lower()
    extras: List[str] = []
    for key, expansion in _CLINICAL_SYNONYMS.items():
        if re.search(rf"\b{re.escape(key)}\b", lower):
            extras.append(expansion)
    if not extras:
        return text
    return f"{text} {' '.join(extras)}"


class TFIDFRetriever:
    """
    Lightweight, zero-model vector retriever over disease_descriptions.jsonl.

    Uses L2-normalized TF-IDF (unigrams + bigrams, sublinear TF), so inner
    product (`linear_kernel`) equals exact cosine similarity.
    """

    def __init__(
        self,
        max_features: int = 10_000,
        ngram_range: Tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
    ):
        self.max_features = max_features
        self.ngram_range = tuple(ngram_range)
        self.sublinear_tf = sublinear_tf
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=self.ngram_range,
            sublinear_tf=sublinear_tf,
            stop_words="english",
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-/]+\b",
        )
        self.matrix: Optional[sparse.csr_matrix] = None
        self.diseases: List[Dict[str, Any]] = []

    @property
    def ntotal(self) -> int:
        return int(self.matrix.shape[0]) if self.matrix is not None else 0

    @staticmethod
    def _build_document(disease: Dict[str, Any]) -> str:
        parts: List[str] = []
        if disease.get("name"):
            parts.append(f"{disease['name']} {disease['name']}")  # mild title boost
        if disease.get("description"):
            parts.append(disease["description"])
        if disease.get("symptoms"):
            parts.append(" ".join(disease["symptoms"]))
        if disease.get("diagnostic_criteria"):
            parts.append(disease["diagnostic_criteria"])
        if disease.get("epidemiology"):
            parts.append(disease["epidemiology"])
        if disease.get("risk_factors"):
            parts.append(" ".join(disease["risk_factors"]))
        return _expand_synonyms(" ".join(parts))

    def build_index(self, diseases: List[Dict[str, Any]]) -> None:
        """Fit TF-IDF vectorizer and build sparse cosine matrix."""
        if not diseases:
            raise ValueError("Cannot build KB index from an empty disease list.")

        self.diseases = list(diseases)
        docs = [self._build_document(d) for d in self.diseases]
        self.matrix = self.vectorizer.fit_transform(docs).astype(np.float32).tocsr()
        log.info(
            f"TF-IDF KB index built | diseases={self.ntotal} | vocab={len(self.vectorizer.vocabulary_)}"
        )

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """Return top-K (disease_dict, cosine_score) pairs sorted descending."""
        if self.matrix is None or not self.diseases:
            raise RuntimeError("KB index not built. Call build_index() or load() first.")
        if not query or not query.strip():
            return []

        q_vec = self.vectorizer.transform([_expand_synonyms(query)]).astype(np.float32)
        scores = linear_kernel(q_vec, self.matrix).ravel()
        k = min(max(top_k, 1), len(self.diseases))
        top_idx = np.argsort(scores)[::-1][:k]
        return [(self.diseases[int(i)], float(scores[int(i)])) for i in top_idx if scores[int(i)] > 0.0]

    def search_batch(
        self, queries: List[str], top_k: int = 5
    ) -> List[List[Tuple[Dict[str, Any], float]]]:
        """Batch similarity search for multiple queries."""
        if self.matrix is None or not self.diseases:
            raise RuntimeError("KB index not built. Call build_index() or load() first.")
        if not queries:
            return []

        expanded = [_expand_synonyms(q or "") for q in queries]
        q_mat = self.vectorizer.transform(expanded).astype(np.float32)
        score_mat = linear_kernel(q_mat, self.matrix)
        k = min(max(top_k, 1), len(self.diseases))

        all_results: List[List[Tuple[Dict[str, Any], float]]] = []
        for row in score_mat:
            top_idx = np.argsort(row)[::-1][:k]
            all_results.append(
                [(self.diseases[int(i)], float(row[int(i)])) for i in top_idx if row[int(i)] > 0.0]
            )
        return all_results

    def save(self, output_dir: str) -> None:
        """Persist index using safe formats only (npz + JSON, no pickle)."""
        if self.matrix is None:
            raise RuntimeError("Nothing to save — call build_index() first.")

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        sparse.save_npz(str(out / "tfidf_matrix.npz"), self.matrix)

        vec_data = {
            "max_features": self.max_features,
            "ngram_range": list(self.ngram_range),
            "sublinear_tf": self.sublinear_tf,
            "vocabulary": {k: int(v) for k, v in self.vectorizer.vocabulary_.items()},
            "idf": [float(x) for x in self.vectorizer.idf_],
        }
        with open(out / "vectorizer.json", "w", encoding="utf-8") as f:
            json.dump(vec_data, f, ensure_ascii=False)

        with open(out / "diseases.json", "w", encoding="utf-8") as f:
            json.dump(self.diseases, f, indent=2, ensure_ascii=False)

        cfg = {
            "index_type": "tfidf_cosine",
            "n_diseases": len(self.diseases),
            "vocab_size": len(self.vectorizer.vocabulary_),
            "ngram_range": list(self.ngram_range),
        }
        with open(out / "index_config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

        log.info(f"TF-IDF KB index saved -> {out}")

    @classmethod
    def load(cls, index_dir: str) -> "TFIDFRetriever":
        """Load a persisted TF-IDF index from disk (safe JSON + npz only)."""
        path = Path(index_dir)
        with open(path / "vectorizer.json", encoding="utf-8") as f:
            vec_data = json.load(f)

        retriever = cls(
            max_features=vec_data["max_features"],
            ngram_range=tuple(vec_data["ngram_range"]),
            sublinear_tf=vec_data["sublinear_tf"],
        )
        vocab = {k: int(v) for k, v in vec_data["vocabulary"].items()}
        idf = np.asarray(vec_data["idf"], dtype=np.float64)

        retriever.vectorizer.vocabulary_ = vocab
        retriever.vectorizer.idf_ = idf
        # Mark internal fitted attributes expected by scikit-learn TfidfTransformer
        retriever.vectorizer._tfidf._idf_diag = sparse.diags(
            idf,
            offsets=0,
            shape=(len(idf), len(idf)),
            format="csr",
            dtype=np.float64,
        )
        retriever.vectorizer.fixed_vocabulary_ = True

        retriever.matrix = sparse.load_npz(str(path / "tfidf_matrix.npz")).tocsr()
        with open(path / "diseases.json", encoding="utf-8") as f:
            retriever.diseases = json.load(f)

        log.info(
            f"TF-IDF KB index loaded | diseases={retriever.ntotal} | vocab={len(vocab)}"
        )
        return retriever
