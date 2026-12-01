"""Week 2, step 3: the before/after comparison for your CV.

Strict test: for every LLM-written query in data/synthetic/eval_queries.csv, can the
search engine find the ONE original ticket it was written from, out of the whole
knowledge base? These eval tickets were never used for training.

Metrics:
  Recall@1 / @5 / @10   the original ticket is in the top 1 / 5 / 10
  MRR@10                1 / rank of the original ticket (0 if not in top 10)

Usage:
  python src/evaluate_retrieval.py
"""
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd

import config
from evaluate import to_markdown
from retrievers import EmbeddingRetriever, TfidfRetriever


def score(retriever, kb, queries, k=10):
    ids = kb["ticket_id"].to_numpy()
    start = time.perf_counter()
    results = retriever.search_many(queries["query"].tolist(), k)
    ms = (time.perf_counter() - start) * 1000 / len(queries)

    ranks = []
    for target, res in zip(queries["ticket_id"], results):
        found = [r for r, (i, _) in enumerate(res, 1) if ids[i] == target]
        ranks.append(found[0] if found else None)
    hit = lambda n: np.mean([r is not None and r <= n for r in ranks])
    return {
        "Recall@1": hit(1), "Recall@5": hit(5), "Recall@10": hit(10),
        "MRR@10": np.mean([1 / r if r else 0 for r in ranks]), "ms/query": ms,
    }


def main():
    kb = pd.read_csv(config.DATA_PROCESSED / "kb.csv")
    queries = pd.read_csv(config.DATA_SYNTHETIC / "eval_queries.csv").dropna()
    meta = json.loads((config.DATA_SYNTHETIC / "meta.json").read_text())
    print(f"Knowledge base: {len(kb):,} tickets | Eval queries: {len(queries)} (mode: {meta['mode']})")
    if meta["mode"] == "subject":
        print("NOTE: subject-line queries are a smoke test; generate LLM queries for real numbers.")

    systems = {
        "TF-IDF (keywords)": lambda: TfidfRetriever().fit(kb["text"]),
        f"{config.EMBEDDING_MODEL} (off-the-shelf)": lambda: EmbeddingRetriever(config.EMBEDDING_MODEL).fit(kb["text"]),
    }
    if config.FINETUNED_MODEL.exists():
        systems["fine-tuned on IT tickets"] = lambda: EmbeddingRetriever(str(config.FINETUNED_MODEL)).fit(kb["text"])
    else:
        print(f"(no fine-tuned model at {config.FINETUNED_MODEL} yet, run finetune_embeddings.py)")

    rows = {}
    for name, build in systems.items():
        print(f"Evaluating {name} ...")
        rows[name] = score(build(), kb, queries)

    table = pd.DataFrame(rows).T
    print("\n" + table.round(3).to_string())

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {"timestamp": stamp, "query_mode": meta["mode"], "n_kb": len(kb), "n_queries": len(queries),
               "results": {n: {k: round(float(v), 4) for k, v in r.items()} for n, r in rows.items()}}
    (config.RESULTS / f"retrieval_{stamp}.json").write_text(json.dumps(payload, indent=2))
    (config.RESULTS / "retrieval_latest.md").write_text(to_markdown(table.round(3)))
    print("\nSaved results/retrieval_latest.md -> paste into your README")


if __name__ == "__main__":
    main()
