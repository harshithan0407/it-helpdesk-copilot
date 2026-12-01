"""Day 7: measure how good the search is. THIS NUMBER IS YOUR BASELINE.

How it works:
  Each held-out test ticket acts as a "new ticket". We search the knowledge base with it.
  A retrieved ticket counts as relevant if it belongs to the same queue (category).
  (Week 2 adds a stricter LLM-generated test set with exact matching tickets.)

Metrics:
  Hit@1       top result is relevant
  Hit@5       at least one of the top 5 is relevant
  P@5         share of the top 5 that are relevant
  MRR@10      1 / rank of the first relevant result (higher = relevant results appear earlier)
  kNN-Acc     predict the queue by majority vote of the top 5 -> free ticket classifier!

Usage:
  python src/evaluate.py                       # both methods
  python src/evaluate.py --methods tfidf
"""
import argparse
import json
import time
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

import config
from search import load_retriever


def evaluate(retriever, kb, test, k=10):
    kb_queues = kb["queue"].to_numpy()
    start = time.perf_counter()
    all_results = retriever.search_many(test["text"].tolist(), k)
    ms_per_query = (time.perf_counter() - start) * 1000 / len(test)

    hit1, hit5, p5, rr, knn_correct = [], [], [], [], []
    for true_queue, results in zip(test["queue"], all_results):
        retrieved = [kb_queues[i] for i, _ in results]
        rel = [q == true_queue for q in retrieved]
        hit1.append(rel[0])
        hit5.append(any(rel[:5]))
        p5.append(sum(rel[:5]) / 5)
        rr.append(next((1 / (r + 1) for r, ok in enumerate(rel) if ok), 0.0))
        knn_correct.append(Counter(retrieved[:5]).most_common(1)[0][0] == true_queue)

    return {
        "Hit@1": np.mean(hit1),
        "Hit@5": np.mean(hit5),
        "P@5": np.mean(p5),
        "MRR@10": np.mean(rr),
        "kNN-Acc": np.mean(knn_correct),
        "ms/query": ms_per_query,
    }


def to_markdown(table: pd.DataFrame) -> str:
    cols = ["Method"] + list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, row in table.iterrows():
        cells = ["" if pd.isna(v) else f"{v:.3f}" for v in row]
        lines.append("| " + " | ".join([str(name)] + cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["tfidf", "embedding"])
    args = parser.parse_args()

    kb = pd.read_csv(config.DATA_PROCESSED / "kb.csv")
    test = pd.read_csv(config.DATA_PROCESSED / "test.csv")
    print(f"Knowledge base: {len(kb):,} | Test queries: {len(test):,} | Queues: {kb['queue'].nunique()}")

    majority = test["queue"].value_counts(normalize=True).iloc[0]
    rows = {"always-majority-queue (sanity floor)": {"Hit@1": majority, "kNN-Acc": majority}}

    for method in args.methods:
        print(f"\nEvaluating {method} ...")
        rows[method] = evaluate(load_retriever(method, kb), kb, test)

    table = pd.DataFrame(rows).T[["Hit@1", "Hit@5", "P@5", "MRR@10", "kNN-Acc", "ms/query"]]
    print("\n" + table.round(3).to_string())

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = config.RESULTS / f"baseline_{stamp}.json"
    payload = {
        "timestamp": stamp,
        "embedding_model": config.EMBEDDING_MODEL,
        "n_kb": len(kb),
        "n_test": len(test),
        "results": {m: {k: round(float(v), 4) for k, v in r.items() if pd.notna(v)} for m, r in rows.items()},
    }
    out.write_text(json.dumps(payload, indent=2))
    (config.RESULTS / "baseline_latest.md").write_text(to_markdown(table.round(3)))
    print(f"\nSaved results to {out} and results/baseline_latest.md (paste that table into your README)")


if __name__ == "__main__":
    main()
