"""Day 5: try the search engine yourself.

Usage:
  python src/search.py "VPN keeps disconnecting when working from home"
  python src/search.py "can't log in to outlook" --method tfidf --k 3
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from retrievers import EmbeddingRetriever, TfidfRetriever


def resolve_model(name):
    """'finetuned' is a shortcut for the model trained in Week 2."""
    return str(config.FINETUNED_MODEL) if name == "finetuned" else name


def load_retriever(method, kb, model_name=config.EMBEDDING_MODEL):
    if method == "tfidf":
        return TfidfRetriever().fit(kb["text"])
    model_name = resolve_model(model_name)
    emb_path = config.INDEX_DIR / "kb_embeddings.npy"
    meta_path = config.INDEX_DIR / "meta.json"
    if emb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["n_tickets"] == len(kb) and meta["model"] == model_name:
            return EmbeddingRetriever(model_name).fit(embeddings=np.load(emb_path))
    print("No saved index for this model (or it is out of date), embedding now ...")
    return EmbeddingRetriever(model_name).fit(kb["text"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--method", choices=["embedding", "tfidf"], default="embedding")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--model", default=config.EMBEDDING_MODEL, help="model name/path, or 'finetuned'")
    args = parser.parse_args()

    kb = pd.read_csv(config.DATA_PROCESSED / "kb.csv")
    retriever = load_retriever(args.method, kb, args.model)

    print(f'\nQuery: "{args.query}"   (method: {args.method})\n' + "=" * 70)
    for rank, (i, score) in enumerate(retriever.search(args.query, args.k), 1):
        row = kb.iloc[i]
        print(f"\n#{rank}  score={score:.3f}  [{row['queue']}]  {row['ticket_id']}")
        print(f"  Problem: {row['text'][:200]}")
        print(f"  Fix:     {row['answer'][:200]}")


if __name__ == "__main__":
    main()
