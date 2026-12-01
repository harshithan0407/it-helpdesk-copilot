"""Day 5: embed the knowledge base once and save it, so search starts instantly.

Usage:
  python src/build_index.py                     # off-the-shelf model
  python src/build_index.py --model finetuned   # your Week 2 model
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from retrievers import EmbeddingRetriever
from search import resolve_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=config.EMBEDDING_MODEL, help="model name/path, or 'finetuned'")
    args = parser.parse_args()
    model_name = resolve_model(args.model)

    kb = pd.read_csv(config.DATA_PROCESSED / "kb.csv")
    print(f"Embedding {len(kb):,} tickets with {model_name} ...")
    emb = EmbeddingRetriever(model_name).encode(kb["text"].tolist())

    np.save(config.INDEX_DIR / "kb_embeddings.npy", emb)
    meta = {"model": model_name, "n_tickets": len(kb), "dim": int(emb.shape[1])}
    (config.INDEX_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {emb.shape} embeddings to {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
