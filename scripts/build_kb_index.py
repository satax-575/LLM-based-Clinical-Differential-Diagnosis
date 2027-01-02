#!/usr/bin/env python
"""
scripts/build_kb_index.py

Zero-pickle knowledge base index builder supporting:
  - tfidf   (default): zero-model scikit-learn TF-IDF cosine similarity (.npz + JSON)
  - bm25:              Okapi BM25 lexical index (bm25_index.json + diseases.json)
  - hybrid:            BM25 + Google Gemini dense embeddings (.npy + SHA-256 cache) + RRF

Usage:
    python scripts/build_kb_index.py --mode hybrid \
        --input data/knowledge_base/disease_descriptions.jsonl \
        --output data/knowledge_base/kb_index
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.hybrid_retriever import (
    BM25Retriever,
    GeminiEmbeddingClient,
    HybridRetriever,
)
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.utils.settings import get_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build pickle-free knowledge base index (TF-IDF, BM25, or Hybrid)."
    )
    parser.add_argument(
        "--input",
        default="data/knowledge_base/disease_descriptions.jsonl",
        help="Path to disease_descriptions.jsonl",
    )
    parser.add_argument(
        "--output",
        default="data/knowledge_base/kb_index",
        help="Output directory for index artifacts",
    )
    parser.add_argument(
        "--mode",
        choices=("tfidf", "bm25", "hybrid", "all"),
        default="tfidf",
        help="Which index artifacts to build ('all' builds TF-IDF + BM25 + Hybrid).",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Gemini embedding model (defaults to settings.embedding_model).",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF smoothing constant k (default: 60).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    input_path = Path(args.input)
    output_dir = Path(args.output)

    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path.resolve()}")
        sys.exit(1)

    diseases = []
    with open(input_path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                diseases.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[WARN] Skipping malformed line {line_num}: {exc}")

    if not diseases:
        print("[ERROR] No valid disease records found.")
        sys.exit(1)

    t0 = time.perf_counter()
    if args.mode in ("tfidf", "all"):
        tfidf = TFIDFRetriever()
        tfidf.build_index(diseases)
        tfidf.save(str(output_dir))
        print(f"[OK] Built TF-IDF index ({len(diseases)} diseases)")

    if args.mode == "bm25":
        bm25 = BM25Retriever()
        bm25.build_index(diseases)
        bm25.save(str(output_dir))
        print(f"[OK] Built BM25 index ({len(diseases)} diseases)")

    if args.mode in ("hybrid", "all"):
        emb_model = args.embedding_model or settings.embedding_model
        emb_client = GeminiEmbeddingClient(
            api_key=settings.gemini_api_key,
            model=emb_model,
        )
        # Load existing SHA-256 cached embeddings (falls back to default kb_index cache to save quota)
        existing_emb = None
        existing_hashes = None
        existing_model = None
        for cache_dir in (output_dir, Path(settings.kb_index_dir)):
            emb_path = cache_dir / "embeddings.npy"
            meta_path = cache_dir / "embeddings_meta.json"
            if emb_path.exists() and meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    existing_emb = np.load(str(emb_path))
                    existing_hashes = meta.get("hashes")
                    existing_model = meta.get("model")
                    break
                except Exception as exc:
                    print(f"[WARN] Could not reuse embedding cache from {cache_dir} ({exc}); recomputing.")

        hybrid = HybridRetriever.build_index(
            diseases=diseases,
            embedding_client=emb_client,
            embedding_model=emb_model,
            existing_embeddings=existing_emb,
            existing_hashes=existing_hashes,
            existing_model=existing_model,
            rrf_k=args.rrf_k,
        )
        hybrid.save(str(output_dir))
        dim = int(hybrid.embeddings.shape[1]) if hybrid.embeddings is not None else 0
        print(f"[OK] Built Hybrid BM25 + Dense index ({len(diseases)} diseases, model={hybrid.embedding_model}, dim={dim})")

    elapsed = time.perf_counter() - t0
    print(f"[OK] Total build time: {elapsed:.2f}s | Output: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
