"""Pick the escalation threshold from data instead of guessing.

The copilot escalates when the best-matching past ticket is less similar than a threshold.
Too low  -> it answers off-topic questions ("pizza near the office" matched "Office licence").
Too high -> it escalates real IT tickets it could have solved.

This script measures both, for many thresholds:
  in-domain queries  = held-out IT tickets (+ Week 2 LLM queries if you have them) -> SHOULD answer
  off-topic queries  = the list below                                          -> SHOULD escalate
and recommends the threshold with the best balance.

Usage:
  python src/tune_threshold.py                  # uses config.RETRIEVER
  python src/tune_threshold.py --retriever tfidf
"""
import argparse

import numpy as np
import pandas as pd

import config
from search import load_retriever

OFF_TOPIC = [
    "Can you recommend a good pizza place near the office?",
    "What time does the canteen close on Fridays?",
    "Who won the football match last night?",
    "How many days of annual leave do I have left?",
    "Can I bring my dog to the office?",
    "Where is the nearest train station?",
    "What's the weather going to be like tomorrow?",
    "I want to book a meeting room for the team lunch.",
    "Please update my home address for payroll.",
    "When is the Christmas party this year?",
    "How do I claim back travel expenses?",
    "Is parking free at the new office?",
    "Write me a poem about Mondays.",
    "Can I change my pension contribution?",
    "The coffee machine on floor 2 tastes awful.",
    "What is the capital of Australia?",
    "Help me plan a birthday surprise for a colleague.",
    "Can you translate this sentence into French?",
    "How do I apply for an internal job?",
    "What's the dress code for the client visit?",
]


def best_scores(retriever, queries):
    return np.array([res[0][1] for res in retriever.search_many(queries, 1)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", choices=["embedding", "tfidf"], default=config.RETRIEVER)
    args = parser.parse_args()

    kb = pd.read_csv(config.DATA_PROCESSED / "kb.csv")
    in_domain = pd.read_csv(config.DATA_PROCESSED / "test.csv")["text"].tolist()
    eval_q = config.DATA_SYNTHETIC / "eval_queries.csv"
    if eval_q.exists():
        in_domain += pd.read_csv(eval_q)["query"].dropna().tolist()

    model = str(config.FINETUNED_MODEL) if config.FINETUNED_MODEL.exists() else config.EMBEDDING_MODEL
    retriever = load_retriever(args.retriever, kb, model)
    s_in, s_off = best_scores(retriever, in_domain), best_scores(retriever, OFF_TOPIC)

    print(f"Retriever: {args.retriever} | in-domain queries: {len(s_in)} | off-topic queries: {len(s_off)}")
    print(f"Best-match similarity  in-domain: median {np.median(s_in):.2f} | off-topic: median {np.median(s_off):.2f}\n")
    print(f"{'threshold':>9} {'IT answered':>12} {'off-topic escalated':>20} {'balanced':>9}")

    best = (0, None)
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        answered = np.mean(s_in >= t)
        escalated = np.mean(s_off < t)
        balanced = (answered + escalated) / 2
        print(f"{t:>9.2f} {answered:>12.0%} {escalated:>20.0%} {balanced:>9.2f}")
        if balanced > best[0]:
            best = (balanced, t)

    var = f"MIN_SIMILARITY_{args.retriever.upper()}"
    print(f"\nRecommended threshold: {best[1]}  (current: {config.MIN_SIMILARITY[args.retriever]})")
    print(f"Use it by adding this line to your .env file:\n  {var}={best[1]}")
    print("\nTip: add off-topic questions your real users ask to OFF_TOPIC for a better estimate.")


if __name__ == "__main__":
    main()
