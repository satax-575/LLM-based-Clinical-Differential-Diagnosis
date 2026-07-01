"""
scripts/build_faiss_index.py

Build the FAISS vector index from a disease knowledge base JSONL file.

Usage:
    python scripts/build_faiss_index.py \
        --data data/knowledge_base/disease_descriptions.jsonl \
        --model pritamdeka/S-PubMedBert-MS-MARCO \
        --output data/knowledge_base/faiss_index/

This script:
    1. Loads disease descriptions from JSONL
    2. Encodes each disease using the PubMedBERT sentence encoder
    3. Builds a FAISS IndexFlatIP (cosine similarity) index
    4. Saves the index + disease metadata to disk
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.faiss_indexer import FAISSIndexer
from src.utils.logger import setup_logger, get_logger

log = get_logger("scripts.build_faiss_index")


def parse_args():
    parser = argparse.ArgumentParser(description="Build FAISS index for disease KB")
    parser.add_argument(
        "--data", "-d",
        default="data/knowledge_base/disease_descriptions.jsonl",
        help="Path to disease descriptions JSONL"
    )
    parser.add_argument(
        "--model", "-m",
        default="pritamdeka/S-PubMedBert-MS-MARCO",
        help="SentenceTransformer model for encoding"
    )
    parser.add_argument(
        "--output", "-o",
        default="data/knowledge_base/faiss_index/",
        help="Output directory for FAISS index"
    )
    parser.add_argument(
        "--batch_size", type=int, default=64,
        help="Encoding batch size"
    )
    parser.add_argument(
        "--device", default="cpu",
        choices=["cpu", "cuda"],
        help="Encoding device"
    )
    return parser.parse_args()


def load_disease_kb(data_path: str):
    """Load disease knowledge base from JSONL file."""
    diseases = []
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                diseases.append(json.loads(line))
    log.info(f"Loaded {len(diseases)} disease records from {data_path}")
    return diseases


def main():
    args = parse_args()
    setup_logger()

    log.info(f"Building FAISS index | model={args.model} | device={args.device}")

    # Load disease knowledge base
    diseases = load_disease_kb(args.data)

    # Build index
    indexer = FAISSIndexer(
        embedding_model=args.model,
        batch_size=args.batch_size,
        device=args.device,
    )
    indexer.build_index(diseases)

    # Save
    indexer.save(args.output)
    log.info(f"FAISS index built and saved to {args.output}")

    # Quick verification
    log.info("Running verification search...")
    test_results = indexer.search("fever, cough, dyspnea, chest pain", top_k=3)
    for disease, score in test_results:
        log.info(f"  [{score:.3f}] {disease.get('name', 'N/A')}")

    log.info("Done!")


if __name__ == "__main__":
    main()
