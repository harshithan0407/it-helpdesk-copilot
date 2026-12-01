"""Week 2, step 1: create a STRICT test set and training data with an LLM.

Why: in Week 1 a search result counted as "right" if it was in the same category.
That's too easy. Now an LLM reads a past ticket and writes a NEW message from a
different employee with the same problem, in different words. The search engine
must then find that exact original ticket. This is the realistic test.

Outputs (data/synthetic/):
  eval_queries.csv  -> query, ticket_id    (held-out test set, never used for training)
  train_pairs.csv   -> query, ticket_id, positive   (training data for fine-tuning)

Usage:
  # with an LLM (see config.py for Groq / Ollama / OpenAI settings)
  python src/generate_queries.py --max-train 1500

  # no LLM at all: uses ticket subject lines as queries (only for testing the pipeline)
  python src/generate_queries.py --mode subject
"""
import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import config

PROMPT = """You are helping build a test set for an IT helpdesk search engine.

Here is a past IT support ticket:
---
{ticket}
---

Write {n} different messages that OTHER employees with the SAME underlying problem might send to IT support.
Rules:
- Each message is 1-2 sentences, written like a real person (vary the style: casual, terse, frustrated, detailed).
- Use DIFFERENT wording from the ticket. Do not copy its phrases, ticket numbers, or names.
- Describe the symptom, not the solution.
- Do not mention this original ticket.

Return ONLY a JSON list of {n} strings, nothing else."""


# ---------------------------------------------------------------- LLM helpers
from llm import make_client  # noqa: E402  (shared with the copilot)


def parse_list(text: str, n: int) -> list[str]:
    match = re.search(r"\[.*\]", text, re.DOTALL)  # models sometimes wrap JSON in prose / ```
    if not match:
        raise ValueError(f"No JSON list in: {text[:120]}")
    items = [s.strip() for s in json.loads(match.group(0)) if isinstance(s, str) and s.strip()]
    if not items:
        raise ValueError("Empty list")
    return items[:n]


def ask_llm(client, model, ticket_text: str, n: int, retries: int = 4) -> list[str]:
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": PROMPT.format(ticket=ticket_text[:1500], n=n)}],
                temperature=0.9,
            )
            return parse_list(resp.choices[0].message.content, n)
        except Exception as e:  # rate limits, bad JSON, network blips
            wait = 2 ** attempt
            print(f"  retry {attempt + 1}/{retries} in {wait}s ({type(e).__name__}: {str(e)[:80]})")
            time.sleep(wait)
    return []


# ---------------------------------------------------------------- generation with a resume cache
def generate(rows: pd.DataFrame, n: int, cache_path, workers: int) -> dict[str, list[str]]:
    """Returns {ticket_id: [queries]}. Saves every answer to a .jsonl cache, so if the
    script stops halfway (rate limit, laptop sleeps), rerunning continues where it left off
    and you never pay twice for the same ticket."""
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            rec = json.loads(line)
            done[rec["ticket_id"]] = rec["queries"]
    todo = rows[~rows["ticket_id"].isin(done)]
    print(f"{len(done)} cached, {len(todo)} to generate -> {cache_path.name}")
    if todo.empty:
        return done

    client, model = make_client()
    with open(cache_path, "a") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(ask_llm, client, model, r.text, n): r.ticket_id for r in todo.itertuples()}
        for i, fut in enumerate(as_completed(futures), 1):
            tid, queries = futures[fut], fut.result()
            if queries:
                done[tid] = queries
                f.write(json.dumps({"ticket_id": tid, "queries": queries}) + "\n")
                f.flush()
            if i % 25 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} tickets")
    return done


def subject_queries(rows: pd.DataFrame) -> dict[str, list[str]]:
    """Free fallback: subject line as the query. Easy (subject is inside the ticket text),
    so numbers will look too good. Only for checking the pipeline runs."""
    return {r.ticket_id: [r.subject] for r in rows.itertuples() if isinstance(r.subject, str) and r.subject.strip()}


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["llm", "subject"], default="llm")
    parser.add_argument("--n-eval", type=int, default=config.EVAL_QUERIES_N)
    parser.add_argument("--max-train", type=int, default=1500, help="cap training tickets to control cost/time")
    parser.add_argument("--per-ticket", type=int, default=config.QUERIES_PER_TICKET)
    parser.add_argument("--workers", type=int, default=2, help="parallel LLM calls (keep low on free tiers)")
    args = parser.parse_args()

    kb = pd.read_csv(config.DATA_PROCESSED / "kb.csv")
    rng = random.Random(config.RANDOM_SEED)
    ids = kb["ticket_id"].tolist()
    rng.shuffle(ids)

    n_eval = min(args.n_eval, len(ids) // 4)  # keep at least 3/4 of tickets for training
    eval_ids, train_ids = set(ids[:n_eval]), ids[n_eval:][: args.max_train]
    eval_rows = kb[kb["ticket_id"].isin(eval_ids)]
    train_rows = kb[kb["ticket_id"].isin(train_ids)]
    print(f"Eval tickets: {len(eval_rows)} | Train tickets: {len(train_rows)} (no overlap)")

    out = config.DATA_SYNTHETIC
    if args.mode == "subject":
        eval_q, train_q = subject_queries(eval_rows), subject_queries(train_rows)
    else:
        eval_q = generate(eval_rows, 1, out / "cache_eval.jsonl", args.workers)
        train_q = generate(train_rows, args.per_ticket, out / "cache_train.jsonl", args.workers)

    eval_df = pd.DataFrame([{"query": q[0], "ticket_id": t} for t, q in eval_q.items() if t in eval_ids])
    text_of = dict(zip(kb["ticket_id"], kb["text"]))
    train_df = pd.DataFrame(
        [{"query": q, "ticket_id": t, "positive": text_of[t]} for t, qs in train_q.items() if t in set(train_ids) for q in qs]
    )
    eval_df.to_csv(out / "eval_queries.csv", index=False)
    train_df.to_csv(out / "train_pairs.csv", index=False)
    meta = {"mode": args.mode, "n_eval": len(eval_df), "n_train_pairs": len(train_df), "llm_model": os.getenv("LLM_MODEL")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\nSaved {len(eval_df)} eval queries and {len(train_df)} training pairs to {out}")
    print("\nExamples:")
    for r in eval_df.head(3).itertuples():
        print(f"  QUERY : {r.query}\n  TICKET: {text_of[r.ticket_id][:120]}\n")


if __name__ == "__main__":
    main()
