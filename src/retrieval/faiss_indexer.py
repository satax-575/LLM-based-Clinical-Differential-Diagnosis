"""
retrieval/faiss_indexer.py

FAISS vector index builder for the disease knowledge base.
Encodes disease descriptions using PubMedBERT-based sentence embeddings
and builds an efficient IndexFlatIP (cosine similarity) index.
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from src.utils.logger import get_logger, log_step

log = get_logger("retrieval.faiss_indexer")


class FAISSIndexer:
    """
    Builds and manages a FAISS vector index for disease knowledge retrieval.

    The index stores L2-normalized embeddings of disease descriptions,
    enabling cosine similarity search via IndexFlatIP.

    Knowledge base schema (per disease entry):
    {
        "disease_id": "D001",
        "name": "Pneumonia",
        "icd10": "J18.9",
        "umls_cui": "C0032285",
        "description": "...",
        "symptoms": ["fever", "cough", "dyspnea"],
        "risk_factors": ["age", "immunocompromised"],
        "epidemiology": "...",
        "diagnostic_criteria": "...",
    }

    Parameters
    ----------
    embedding_model : str
        SentenceTransformer model ID.
    embedding_dim : int
        Embedding dimension (768 for PubMedBERT).
    batch_size : int
        Encoding batch size.
    normalize : bool
        L2-normalize embeddings for cosine similarity.
    """

    def __init__(
        self,
        embedding_model: str = "pritamdeka/S-PubMedBert-MS-MARCO",
        embedding_dim: int = 768,
        batch_size: int = 64,
        normalize: bool = True,
        device: str = "cpu",
    ):
        self.embedding_model_name = embedding_model
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size
        self.normalize = normalize
        self.device = device

        self.index: Optional[faiss.IndexFlatIP] = None
        self.diseases: List[Dict[str, Any]] = []
        self.id_to_disease: Dict[int, Dict] = {}

        log.info(f"Loading embedding model: {embedding_model}...")
        self.encoder = SentenceTransformer(embedding_model, device=device)
        log.info(f"FAISSIndexer ready | dim={embedding_dim} | normalize={normalize}")

    def _build_document(self, disease: Dict[str, Any]) -> str:
        """
        Build a rich text representation of a disease for embedding.

        Concatenates multiple fields to create a dense semantic representation.
        """
        parts = []
        if disease.get("name"):
            parts.append(f"Disease: {disease['name']}.")
        if disease.get("description"):
            parts.append(disease["description"])
        if disease.get("symptoms"):
            symptoms = ", ".join(disease["symptoms"])
            parts.append(f"Key symptoms: {symptoms}.")
        if disease.get("diagnostic_criteria"):
            parts.append(f"Diagnostic criteria: {disease['diagnostic_criteria']}")
        if disease.get("epidemiology"):
            parts.append(f"Epidemiology: {disease['epidemiology']}")
        if disease.get("risk_factors"):
            rf = ", ".join(disease["risk_factors"])
            parts.append(f"Risk factors: {rf}.")
        return " ".join(parts)

    def _encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts to L2-normalized embeddings."""
        embeddings = self.encoder.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def build_index(self, diseases: List[Dict[str, Any]]) -> None:
        """
        Build FAISS index from disease knowledge base.

        Parameters
        ----------
        diseases : List[Dict]
            List of disease records (see schema above).
        """
        log.info(f"Building FAISS index for {len(diseases)} diseases...")
        self.diseases = diseases

        with log_step("Encoding disease documents"):
            docs = [self._build_document(d) for d in diseases]
            embeddings = self._encode(docs)

        with log_step("Building FAISS IndexFlatIP"):
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.index.add(embeddings)
            self.id_to_disease = {i: d for i, d in enumerate(diseases)}

        log.info(
            f"FAISS index built | total_vectors={self.index.ntotal} | "
            f"dim={self.embedding_dim}"
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Search the index for the most relevant diseases.

        Parameters
        ----------
        query : str
            Clinical query (symptom summary or entity string).
        top_k : int
            Number of top results to return.

        Returns
        -------
        List[Tuple[Dict, float]]
            List of (disease_dict, similarity_score) tuples.
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        query_embedding = self._encode([query])
        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            results.append((self.id_to_disease[idx], float(dist)))

        return results

    def search_batch(
        self,
        queries: List[str],
        top_k: int = 5,
    ) -> List[List[Tuple[Dict[str, Any], float]]]:
        """Batch search for multiple queries."""
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        query_embeddings = self._encode(queries)
        distances, indices = self.index.search(query_embeddings, top_k)

        all_results = []
        for b in range(len(queries)):
            results = []
            for dist, idx in zip(distances[b], indices[b]):
                if idx >= 0:
                    results.append((self.id_to_disease[idx], float(dist)))
            all_results.append(results)

        return all_results

    def save(self, output_dir: str) -> None:
        """
        Persist FAISS index and disease metadata to disk.

        Parameters
        ----------
        output_dir : str
            Directory to save index artifacts.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, str(output_path / "faiss.index"))
        log.info(f"FAISS index saved → {output_path / 'faiss.index'}")

        # Save disease metadata
        with open(output_path / "diseases.json", "w", encoding="utf-8") as f:
            json.dump(self.diseases, f, indent=2, ensure_ascii=False)

        # Save id_to_disease mapping
        with open(output_path / "id_to_disease.pkl", "wb") as f:
            pickle.dump(self.id_to_disease, f)

        # Save config
        config = {
            "embedding_model": self.embedding_model_name,
            "embedding_dim": self.embedding_dim,
            "normalize": self.normalize,
            "n_diseases": len(self.diseases),
        }
        with open(output_path / "index_config.json", "w") as f:
            json.dump(config, f, indent=2)

        log.info(f"FAISSIndexer saved to {output_path}")

    @classmethod
    def load(cls, index_dir: str, device: str = "cpu") -> "FAISSIndexer":
        """
        Load a saved FAISS indexer from disk.

        Parameters
        ----------
        index_dir : str
            Directory containing saved index artifacts.

        Returns
        -------
        FAISSIndexer
            Loaded indexer with populated index and metadata.
        """
        index_path = Path(index_dir)

        with open(index_path / "index_config.json") as f:
            config = json.load(f)

        indexer = cls(
            embedding_model=config["embedding_model"],
            embedding_dim=config["embedding_dim"],
            normalize=config["normalize"],
            device=device,
        )

        indexer.index = faiss.read_index(str(index_path / "faiss.index"))

        with open(index_path / "diseases.json", encoding="utf-8") as f:
            indexer.diseases = json.load(f)

        with open(index_path / "id_to_disease.pkl", "rb") as f:
            indexer.id_to_disease = pickle.load(f)

        log.info(
            f"FAISSIndexer loaded | n_vectors={indexer.index.ntotal} | "
            f"n_diseases={len(indexer.diseases)}"
        )
        return indexer
