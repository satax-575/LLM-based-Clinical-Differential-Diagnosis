"""
retrieval/hybrid_retriever.py

Production-grade, zero-pickle Hybrid Retriever combining:
  1. Sparse lexical search:  Okapi BM25 (k1=1.5, b=0.75) + clinical synonym expansion
  2. Dense semantic search:  Google Gemini `models/gemini-embedding-001` via httpx REST
  3. Rank fusion:            Reciprocal Rank Fusion (RRF, k=60)

Design guarantees:
- ZERO pickle: persists passive JSON + NumPy `.npy` only
- Atomic saves: temp file -> os.replace() prevents half-written indexes on crash
- Incremental SHA-256 diff-embedding: never re-embeds unchanged disease records
- Fail-fast integrity check: asserts embedding model name, dim, and row count on load
- Graceful fallback: HTTP 429/timeout/missing API key falls back to lexical BM25 cleanly
- Thread-safe: no mutable per-request state on the retriever instance
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np

from src.retrieval.tfidf_retriever import _expand_synonyms
from src.utils.logger import get_logger

log = get_logger("retrieval.hybrid_retriever")

DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

_STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
    "as", "it", "its", "that", "this", "these", "those", "into", "if", "then",
    "than", "so", "can", "may", "will", "not", "no", "very", "also", "have",
    "has", "had", "do", "does", "did", "all", "any", "both", "each", "more",
    "most", "other", "some", "such", "up", "out", "about", "who", "what", "when",
    # Common prepositions & temporal glue words that create noisy lexical matches
    "after", "before", "during", "between", "over", "under", "since", "until",
    "while", "through", "across", "within", "just", "now", "down", "around",
    "off", "her", "his", "him", "she", "they", "them", "their", "our", "your",
    "even", "still", "later", "time", "day", "days", "week", "weeks",
})
_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\-/]*")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(str(tmp), arr)
    os.replace(tmp, path)


def _disease_document(disease: Dict[str, Any]) -> str:
    """Build canonical searchable card text (1 disease = 1 logical chunk)."""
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


def _content_hash(disease: Dict[str, Any]) -> str:
    doc = _disease_document(disease)
    return hashlib.sha256(doc.encode("utf-8")).hexdigest()


def tokenize_clinical(text: str) -> List[str]:
    """Lowercase, expand clinical synonyms, tokenize, and drop stop-words."""
    if not text or not text.strip():
        return []
    expanded = _expand_synonyms(text).lower()
    return [tok for tok in _TOKEN_RE.findall(expanded) if tok not in _STOP_WORDS and len(tok) > 1]


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else (arr / norm)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class BM25Retriever:
    """
    Lightweight Okapi BM25 lexical retriever (pure Python/JSON, zero pickle).

    Implements term-frequency saturation (k1) and document-length normalization (b):
        score(q, d) = sum_{t in q} IDF(t) * [tf * (k1 + 1)] / [tf + k1 * (1 - b + b * |d| / avgdl)]
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be in [0.0, 1.0]")
        self.k1 = k1
        self.b = b
        self.diseases: List[Dict[str, Any]] = []
        self.doc_freqs: List[Dict[str, int]] = []
        self.doc_lens: List[int] = []
        self.idf: Dict[str, float] = {}
        self.avgdl: float = 0.0

    @property
    def ntotal(self) -> int:
        return len(self.diseases)

    def build_index(self, diseases: List[Dict[str, Any]]) -> None:
        if not diseases:
            raise ValueError("Cannot build BM25 index from an empty disease list.")
        self.diseases = list(diseases)
        self.doc_freqs = []
        self.doc_lens = []
        df: Counter[str] = Counter()

        for d in self.diseases:
            tokens = tokenize_clinical(_disease_document(d))
            counts = Counter(tokens)
            self.doc_freqs.append(dict(counts))
            self.doc_lens.append(len(tokens))
            for term in counts:
                df[term] += 1

        n_docs = len(self.diseases)
        self.avgdl = sum(self.doc_lens) / max(n_docs, 1)
        # Smooth positive IDF (BM25+ floor avoids zero/negative weights on very common words)
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        log.info(f"BM25 index built | diseases={n_docs} | vocab={len(self.idf)} | avgdl={self.avgdl:.1f}")

    def score_all(self, query: str) -> np.ndarray:
        if not self.diseases:
            raise RuntimeError("BM25 index not built. Call build_index() or load() first.")
        tokens = tokenize_clinical(query)
        scores = np.zeros(len(self.diseases), dtype=np.float32)
        if not tokens:
            return scores

        # Use unique query terms (or count-weighted); standard BM25 sums over query occurrences
        denom_base = self.k1 * (1.0 - self.b)
        len_factor = (self.k1 * self.b / self.avgdl) if self.avgdl > 0 else 0.0

        for term in tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf_map in enumerate(self.doc_freqs):
                tf = tf_map.get(term)
                if not tf:
                    continue
                denom = tf + denom_base + len_factor * self.doc_lens[idx]
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        scores = self.score_all(query)
        if not query or not query.strip():
            return []
        k = min(max(top_k, 1), len(self.diseases))
        top_idx = np.argsort(scores)[::-1][:k]
        return [(self.diseases[int(i)], float(scores[int(i)])) for i in top_idx if scores[int(i)] > 0.0]

    def search_batch(
        self, queries: List[str], top_k: int = 5
    ) -> List[List[Tuple[Dict[str, Any], float]]]:
        return [self.search(q, top_k=top_k) for q in queries]

    def save(self, output_dir: str) -> None:
        if not self.diseases:
            raise RuntimeError("Nothing to save — call build_index() first.")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "index_type": "okapi_bm25",
            "k1": self.k1,
            "b": self.b,
            "avgdl": self.avgdl,
            "doc_lens": self.doc_lens,
            "idf": self.idf,
            "doc_freqs": self.doc_freqs,
        }
        _atomic_write_text(out / "bm25_index.json", json.dumps(payload, ensure_ascii=False))
        _atomic_write_text(out / "diseases.json", json.dumps(self.diseases, indent=2, ensure_ascii=False))
        log.info(f"BM25 index saved -> {out}")

    @classmethod
    def load(cls, index_dir: str) -> "BM25Retriever":
        path = Path(index_dir)
        data = json.loads((path / "bm25_index.json").read_text(encoding="utf-8"))
        diseases = json.loads((path / "diseases.json").read_text(encoding="utf-8"))
        bm25 = cls(k1=float(data["k1"]), b=float(data["b"]))
        bm25.diseases = diseases
        bm25.avgdl = float(data["avgdl"])
        bm25.doc_lens = [int(x) for x in data["doc_lens"]]
        bm25.idf = {k: float(v) for k, v in data["idf"].items()}
        bm25.doc_freqs = [{k: int(v) for k, v in d.items()} for d in data["doc_freqs"]]
        return bm25


class GeminiEmbeddingClient:
    """Minimal httpx REST client for Google Gemini embedding models (no extra SDK)."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_EMBEDDING_MODEL,
        timeout_s: float = 20.0,
    ):
        self.api_key = (api_key or "").strip()
        self.model = model if model.startswith("models/") else f"models/{model}"
        self.timeout_s = timeout_s

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def embed_query(self, text: str) -> np.ndarray:
        if not self.configured:
            raise RuntimeError("GEMINI_API_KEY is not configured for dense embeddings.")
        url = f"{GEMINI_API_BASE}/{self.model}:embedContent"
        payload = {
            "model": self.model,
            "content": {"parts": [{"text": text[:4000]}]},
            "taskType": "RETRIEVAL_QUERY",
        }
        # API key passed via header so it never leaks into URL logs
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        values = data["embedding"]["values"]
        return _l2_normalize_rows(np.asarray(values, dtype=np.float32))

    def embed_documents(
        self,
        texts: List[str],
        batch_size: int = 20,
        max_retries: int = 5,
        inter_batch_delay_s: float = 0.8,
    ) -> np.ndarray:
        if not self.configured:
            raise RuntimeError("GEMINI_API_KEY is not configured for dense embeddings.")
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        url = f"{GEMINI_API_BASE}/{self.model}:batchEmbedContents"
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        all_vecs: List[List[float]] = []

        with httpx.Client(timeout=max(self.timeout_s, 45.0)) as client:
            for start in range(0, len(texts), batch_size):
                chunk = texts[start:start + batch_size]
                requests_payload = [
                    {
                        "model": self.model,
                        "content": {"parts": [{"text": t[:6000]}]},
                        "taskType": "RETRIEVAL_DOCUMENT",
                    }
                    for t in chunk
                ]
                data = None
                for attempt in range(max_retries + 1):
                    resp = client.post(url, json={"requests": requests_payload}, headers=headers)
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                        ra = resp.headers.get("Retry-After")
                        wait_s = min(float(ra), 30.0) if (ra and ra.replace(".", "", 1).isdigit()) else min(2.0 * (2 ** attempt), 30.0)
                        log.warning(f"Embedding batch HTTP {resp.status_code} (attempt {attempt + 1}); waiting {wait_s:.1f}s...")
                        time.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    break

                assert data is not None
                embeddings = data.get("embeddings") or []
                if len(embeddings) != len(chunk):
                    raise RuntimeError(
                        f"Embedding count mismatch: sent {len(chunk)}, received {len(embeddings)}"
                    )
                for emb in embeddings:
                    all_vecs.append(emb["values"])
                if start + batch_size < len(texts) and inter_batch_delay_s > 0:
                    time.sleep(inter_batch_delay_s)

        return _l2_normalize_rows(np.asarray(all_vecs, dtype=np.float32))


def reciprocal_rank_fusion(
    ranked_lists: List[Tuple[List[int], float]],
    rrf_k: int = 60,
) -> List[Tuple[int, float]]:
    """
    Fuse multiple ranked lists of doc indices using weighted Reciprocal Rank Fusion.

    Each entry in `ranked_lists` is `(doc_indices_best_first, weight)`.
    Returns sorted list of `(doc_index, fused_score)` descending.
    """
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")
    scores: Dict[int, float] = {}
    for indices, weight in ranked_lists:
        if weight <= 0.0:
            continue
        seen = set()
        for rank, doc_idx in enumerate(indices, start=1):
            if doc_idx in seen:
                continue
            seen.add(doc_idx)
            scores[doc_idx] = scores.get(doc_idx, 0.0) + (weight / (rrf_k + rank))
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class HybridRetriever:
    """
    Hybrid BM25 + Dense (Gemini embeddings) retriever fused with Reciprocal Rank Fusion.

    Implements the same `.search(query, top_k)` and `.search_batch(queries, top_k)`
    contract as `TFIDFRetriever`, so it plugs directly into `RAGRetriever`.
    """

    def __init__(
        self,
        bm25: BM25Retriever,
        embeddings: Optional[np.ndarray] = None,
        embedding_client: Optional[GeminiEmbeddingClient] = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        rrf_k: int = 60,
        sparse_weight: float = 1.0,
        dense_weight: float = 1.0,
        pool_size: int = 20,
        content_hashes: Optional[List[str]] = None,
    ):
        self.bm25 = bm25
        self.diseases = bm25.diseases
        self.embedding_model = (
            embedding_model if embedding_model.startswith("models/") else f"models/{embedding_model}"
        )
        self.embedding_client = embedding_client
        self.rrf_k = rrf_k
        self.sparse_weight = sparse_weight
        self.dense_weight = dense_weight
        self.pool_size = max(pool_size, 1)
        self.content_hashes = list(content_hashes) if content_hashes else []

        if embeddings is not None and embeddings.size > 0:
            arr = np.asarray(embeddings, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] != len(self.diseases):
                raise ValueError(
                    f"Embedding shape mismatch: got {arr.shape}, expected ({len(self.diseases)}, dim)"
                )
            self.embeddings: Optional[np.ndarray] = _l2_normalize_rows(arr)
        else:
            self.embeddings = None

    @property
    def ntotal(self) -> int:
        return len(self.diseases)

    @property
    def dense_ready(self) -> bool:
        return (
            self.embeddings is not None
            and self.embeddings.shape[0] == len(self.diseases)
            and self.embedding_client is not None
            and self.embedding_client.configured
        )

    @classmethod
    def build_index(
        cls,
        diseases: List[Dict[str, Any]],
        embedding_client: Optional[GeminiEmbeddingClient] = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        existing_embeddings: Optional[np.ndarray] = None,
        existing_hashes: Optional[List[str]] = None,
        existing_model: Optional[str] = None,
        rrf_k: int = 60,
        sparse_weight: float = 1.0,
        dense_weight: float = 1.0,
        pool_size: int = 20,
    ) -> "HybridRetriever":
        """Build BM25 + SHA-256 cached dense embedding index."""
        bm25 = BM25Retriever()
        bm25.build_index(diseases)
        hashes = [_content_hash(d) for d in diseases]

        norm_model = (
            embedding_model if embedding_model.startswith("models/") else f"models/{embedding_model}"
        )
        embeddings: Optional[np.ndarray] = None

        if embedding_client is not None and embedding_client.configured:
            # Reuse unchanged vectors if model matches
            cache: Dict[str, np.ndarray] = {}
            if (
                existing_embeddings is not None
                and existing_hashes
                and existing_model == norm_model
                and len(existing_hashes) == existing_embeddings.shape[0]
            ):
                for h, vec in zip(existing_hashes, existing_embeddings):
                    cache[h] = vec

            to_embed_idx: List[int] = []
            to_embed_texts: List[str] = []
            for idx, (d, h) in enumerate(zip(diseases, hashes)):
                if h not in cache:
                    to_embed_idx.append(idx)
                    to_embed_texts.append(_disease_document(d))

            if to_embed_texts:
                log.info(
                    f"Embedding {len(to_embed_texts)} new/changed diseases "
                    f"(reused {len(diseases) - len(to_embed_texts)} from SHA-256 cache)"
                )
                new_vecs = embedding_client.embed_documents(to_embed_texts)
                for idx, vec in zip(to_embed_idx, new_vecs):
                    cache[hashes[idx]] = vec
            else:
                log.info(f"All {len(diseases)} disease embeddings reused from SHA-256 cache!")

            embeddings = _l2_normalize_rows(np.vstack([cache[h] for h in hashes]))
        else:
            log.warning("Building HybridRetriever without dense embeddings (lexical-only fallback).")

        return cls(
            bm25=bm25,
            embeddings=embeddings,
            embedding_client=embedding_client,
            embedding_model=norm_model,
            rrf_k=rrf_k,
            sparse_weight=sparse_weight,
            dense_weight=dense_weight,
            pool_size=pool_size,
            content_hashes=hashes,
        )

    def _dense_scores_from_vector(self, q_vec: np.ndarray) -> np.ndarray:
        if self.embeddings is None:
            raise RuntimeError("Dense embeddings are not loaded.")
        qv = _l2_normalize_rows(np.asarray(q_vec, dtype=np.float32))
        if qv.ndim != 1 or qv.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                f"Query embedding dim mismatch: got {qv.shape}, index expects ({self.embeddings.shape[1]},)"
            )
        return self.embeddings @ qv

    def search_with_diagnostics(
        self,
        query: str,
        top_k: int = 5,
        precomputed_query_vec: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tuple[Dict[str, Any], float]], Dict[str, Any]]:
        """Run hybrid search and return both results and per-stage diagnostics."""
        if not query or not query.strip():
            return [], {"mode": "empty", "hits": []}

        k = min(max(top_k, 1), len(self.diseases))
        pool = min(max(self.pool_size, k), len(self.diseases))

        bm25_scores = self.bm25.score_all(query)
        bm25_order = [int(i) for i in np.argsort(bm25_scores)[::-1][:pool] if bm25_scores[int(i)] > 0.0]
        bm25_rank_map = {idx: r for r, idx in enumerate(bm25_order, start=1)}

        dense_order: List[int] = []
        dense_rank_map: Dict[int, int] = {}
        mode = "lexical_fallback"
        fallback_reason: Optional[str] = None

        if self.embeddings is not None:
            try:
                if precomputed_query_vec is not None:
                    q_vec = precomputed_query_vec
                elif self.embedding_client is not None and self.embedding_client.configured:
                    q_vec = self.embedding_client.embed_query(query)
                else:
                    raise RuntimeError("embedding_client_unconfigured")
                d_scores = self._dense_scores_from_vector(q_vec)
                dense_order = [int(i) for i in np.argsort(d_scores)[::-1][:pool]]
                dense_rank_map = {idx: r for r, idx in enumerate(dense_order, start=1)}
                mode = "hybrid"
            except Exception as exc:
                fallback_reason = f"{type(exc).__name__}: {exc}"
                log.warning(f"Dense retrieval failed ({fallback_reason}); using BM25 lexical fallback.")

        if mode == "hybrid":
            fused = reciprocal_rank_fusion(
                [(bm25_order, self.sparse_weight), (dense_order, self.dense_weight)],
                rrf_k=self.rrf_k,
            )[:k]
        else:
            fused = [(idx, float(bm25_scores[idx])) for idx in bm25_order[:k]]

        results = [(self.diseases[idx], float(score)) for idx, score in fused]
        details = [
            {
                "disease_id": self.diseases[idx].get("disease_id"),
                "name": self.diseases[idx].get("name"),
                "score": float(score),
                "bm25_rank": bm25_rank_map.get(idx),
                "dense_rank": dense_rank_map.get(idx),
            }
            for idx, score in fused
        ]
        return results, {"mode": mode, "fallback_reason": fallback_reason, "hits": details}

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        results, _ = self.search_with_diagnostics(query, top_k=top_k)
        return results

    def search_batch(
        self, queries: List[str], top_k: int = 5
    ) -> List[List[Tuple[Dict[str, Any], float]]]:
        return [self.search(q, top_k=top_k) for q in queries]

    def save(self, output_dir: str) -> None:
        """Persist BM25 + dense embeddings atomically (zero pickle)."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.bm25.save(str(out))

        dim = int(self.embeddings.shape[1]) if self.embeddings is not None else 0
        if self.embeddings is not None:
            _atomic_save_npy(out / "embeddings.npy", self.embeddings)
            meta = {
                "model": self.embedding_model,
                "dim": dim,
                "n_diseases": len(self.diseases),
                "normalized": True,
                "hashes": self.content_hashes or [_content_hash(d) for d in self.diseases],
            }
            _atomic_write_text(out / "embeddings_meta.json", json.dumps(meta, indent=2))

        cfg = {
            "index_type": "hybrid_bm25_rrf" if self.embeddings is not None else "okapi_bm25",
            "n_diseases": len(self.diseases),
            "vocab_size": len(self.bm25.idf),
            "embedding_model": self.embedding_model if self.embeddings is not None else None,
            "embedding_dim": dim,
            "rrf_k": self.rrf_k,
        }
        _atomic_write_text(out / "index_config.json", json.dumps(cfg, indent=2))
        log.info(f"Hybrid KB index saved -> {out} (dense_dim={dim})")

    @classmethod
    def load(
        cls,
        index_dir: str,
        embedding_client: Optional[GeminiEmbeddingClient] = None,
        expected_model: Optional[str] = None,
        rrf_k: int = 60,
        sparse_weight: float = 1.0,
        dense_weight: float = 1.0,
        pool_size: int = 20,
    ) -> "HybridRetriever":
        """Load BM25 + optional dense embeddings with fail-fast integrity checks."""
        path = Path(index_dir)
        bm25 = BM25Retriever.load(str(path))

        emb_path = path / "embeddings.npy"
        meta_path = path / "embeddings_meta.json"
        embeddings: Optional[np.ndarray] = None
        hashes: List[str] = []
        model_name = expected_model or DEFAULT_EMBEDDING_MODEL

        if emb_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            model_name = meta["model"]
            if expected_model:
                norm_exp = expected_model if expected_model.startswith("models/") else f"models/{expected_model}"
                if model_name != norm_exp:
                    raise ValueError(
                        f"Embedding model mismatch: index built with '{model_name}', expected '{norm_exp}'. Rebuild index!"
                    )
            arr = np.load(str(emb_path))
            if arr.ndim != 2 or arr.shape[0] != len(bm25.diseases) or arr.shape[1] != int(meta["dim"]):
                raise ValueError(
                    f"Embedding integrity failure: shape={arr.shape}, "
                    f"expected=({len(bm25.diseases)}, {meta['dim']})"
                )
            embeddings = arr
            hashes = list(meta.get("hashes") or [])
            log.info(
                f"Hybrid KB index loaded | diseases={len(bm25.diseases)} | model={model_name} | dim={arr.shape[1]}"
            )
        else:
            log.warning("embeddings.npy not found; HybridRetriever loaded in BM25 lexical-only mode.")

        return cls(
            bm25=bm25,
            embeddings=embeddings,
            embedding_client=embedding_client,
            embedding_model=model_name,
            rrf_k=rrf_k,
            sparse_weight=sparse_weight,
            dense_weight=dense_weight,
            pool_size=pool_size,
            content_hashes=hashes,
        )
