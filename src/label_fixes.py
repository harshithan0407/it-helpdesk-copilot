"""Which support answers contain a REAL fix? Label with an LLM, check by hand, train a classifier.

Why: in this dataset most answers only ask for more details ("please provide your account
number and a time for a callback"). A keyword rule tried to filter those out, but a manual
check showed it keeps many non-fixes. So we measure properly:

  1. label    the LLM labels a random sample of answers: real fix or not
  2. review   YOU label a few of the same answers, to check the LLM labels can be trusted
  3. train    compare the keyword rule vs the LLM labels (precision / recall), then train a
              small TF-IDF + logistic-regression classifier and compare it too.
              prepare_data.py then uses the classifier automatically.

Usage:
  python src/label_fixes.py label --n 600     # ~60 LLM calls (10 answers per call), resumable
  python src/label_fixes.py review --n 30     # you answer y/n for 30 answers
  python src/label_fixes.py train
"""
import argparse
import hashlib
import json
import random
import re
import time

import numpy as np
import pandas as pd

import config
from prepare_data import clean_frame, has_real_fix

LABELS_CSV = config.DATA_LABELS / "fix_labels.csv"
CACHE = config.DATA_LABELS / "cache_llm_labels.jsonl"
REPORT = config.RESULTS / "fix_filter_report.md"

PROMPT = """You are labelling IT support replies for a dataset.

For EACH numbered reply below, decide whether it contains a REAL FIX:
- REAL FIX (true): at least one concrete action that solves or troubleshoots the problem
  (e.g. "restart the router", "update the driver to version X", "clear the cache", "change setting Y"),
  OR a statement that support has already resolved it (e.g. "we have reset your password").
- NOT A FIX (false): only asks for details or logs, schedules a call, says "we are investigating",
  acknowledges the issue, or makes general promises without a concrete action.

Replies:
{items}

Return ONLY a JSON list, one object per reply, like:
[{{"id": 1, "fix": true, "why": "tells user to restart router"}}, {{"id": 2, "fix": false, "why": "only asks for details"}}]"""


def answer_id(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:10]


def load_answers() -> pd.DataFrame:
    """Unique cleaned answers from English IT tickets: exactly what prepare_data.py filters."""
    raw = config.DATA_RAW / "tickets_raw.csv"
    if not raw.exists():
        raise SystemExit(f"{raw} not found. Run `python src/prepare_data.py` first (it saves the raw copy).")
    df = clean_frame(pd.read_csv(raw), verbose=False)
    ans = df[["answer"]].drop_duplicates().reset_index(drop=True)
    ans["answer_id"] = ans["answer"].map(answer_id)
    return ans


def load_labels() -> pd.DataFrame:
    if LABELS_CSV.exists():
        return pd.read_csv(LABELS_CSV)
    return pd.DataFrame(columns=["answer_id", "answer", "llm_fix", "llm_why", "human_fix"])


# ---------------------------------------------------------------- 1. LLM labelling
def parse_batch(text: str, n: int) -> dict[int, tuple[bool, str]]:
    match = re.search(r"\[.*\]", text or "", re.DOTALL)
    if not match:
        raise ValueError(f"No JSON list in reply: {(text or '')[:100]}")
    out = {}
    for item in json.loads(match.group(0)):
        i, fix = int(item["id"]), item["fix"]
        if isinstance(fix, str):
            fix = fix.strip().lower() == "true"
        if 1 <= i <= n:
            out[i] = (bool(fix), str(item.get("why", ""))[:120])
    if len(out) < n:
        raise ValueError(f"Got {len(out)} of {n} labels")
    return out


def label_batch(client, model, answers: list[str], retries=4):
    items = "\n".join(f"{i}. {a[:600]}" for i, a in enumerate(answers, 1))
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model, temperature=0,
                messages=[{"role": "user", "content": PROMPT.format(items=items)}],
            )
            return parse_batch(resp.choices[0].message.content, len(answers))
        except Exception as e:
            wait = 2 ** attempt * 2
            print(f"  retry {attempt + 1}/{retries} in {wait}s ({type(e).__name__}: {str(e)[:80]})")
            time.sleep(wait)
    return None


def cmd_label(args, client=None):
    from llm import make_client

    answers = load_answers()
    sample = answers.sample(min(args.n, len(answers)), random_state=config.RANDOM_SEED)
    done = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            rec = json.loads(line)
            done[rec["answer_id"]] = rec
    todo = sample[~sample["answer_id"].isin(done)]
    print(f"Unique IT answers: {len(answers):,} | sample: {len(sample)} | cached: {len(sample) - len(todo)} | to label: {len(todo)}")

    if len(todo):
        client, model = client or make_client()
        batches = [todo.iloc[i:i + args.batch] for i in range(0, len(todo), args.batch)]
        with open(CACHE, "a") as f:
            for b, batch in enumerate(batches, 1):
                result = label_batch(client, model, batch["answer"].tolist())
                if result is None:
                    print(f"  batch {b} failed, skipping (re-run later to retry it)")
                    continue
                for (i, row) in enumerate(batch.itertuples(), 1):
                    fix, why = result[i]
                    rec = {"answer_id": row.answer_id, "llm_fix": fix, "llm_why": why}
                    done[row.answer_id] = rec
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"  batch {b}/{len(batches)} labelled")
                time.sleep(args.pause)

    old = load_labels().set_index("answer_id")
    rows = []
    for r in sample.itertuples():
        if r.answer_id in done:
            human = old["human_fix"].get(r.answer_id) if "human_fix" in old else None
            rows.append({"answer_id": r.answer_id, "answer": r.answer, "llm_fix": done[r.answer_id]["llm_fix"],
                         "llm_why": done[r.answer_id]["llm_why"], "human_fix": human})
    labels = pd.DataFrame(rows)
    labels.to_csv(LABELS_CSV, index=False)
    rate = labels["llm_fix"].mean()
    print(f"\nSaved {len(labels)} labels to {LABELS_CSV}")
    print(f"LLM says {labels['llm_fix'].sum()} of {len(labels)} answers ({rate:.0%}) contain a real fix.")
    print("\nExamples:")
    for flag in (True, False):
        for r in labels[labels["llm_fix"] == flag].head(2).itertuples():
            print(f"  [{'FIX' if flag else 'NO FIX'}] ({r.llm_why}) {r.answer[:110]}")


# ---------------------------------------------------------------- 2. human review
def cmd_review(args):
    labels = load_labels()
    if labels.empty:
        raise SystemExit("No labels yet. Run: python src/label_fixes.py label")
    todo = labels[labels["human_fix"].isna()]
    # review a balanced mix, so you see both kinds of LLM decision
    pos, neg = todo[todo["llm_fix"] == True], todo[todo["llm_fix"] == False]  # noqa: E712
    k = args.n // 2
    pick = pd.concat([pos.sample(min(k, len(pos)), random_state=1),
                      neg.sample(min(args.n - min(k, len(pos)), len(neg)), random_state=1)])
    pick = pick.sample(frac=1, random_state=2)
    print("For each reply: does it contain a REAL FIX (a concrete action, or 'we have resolved it')?")
    print("Type y = yes, n = no, s = skip, q = quit and save.\n")
    for n, r in enumerate(pick.itertuples(), 1):
        print(f"--- {n}/{len(pick)} ---\n{r.answer}\n")
        ans = ""
        while ans not in {"y", "n", "s", "q"}:
            ans = input("Real fix? [y/n/s/q] ").strip().lower()
        if ans == "q":
            break
        if ans in {"y", "n"}:
            labels.loc[labels["answer_id"] == r.answer_id, "human_fix"] = ans == "y"
        print()
    labels.to_csv(LABELS_CSV, index=False)
    report_agreement(labels)


def report_agreement(labels):
    both = labels.dropna(subset=["human_fix"])
    if both.empty:
        return None
    h, l = both["human_fix"].astype(bool).to_numpy(), both["llm_fix"].astype(bool).to_numpy()
    from sklearn.metrics import cohen_kappa_score
    acc = (h == l).mean()
    kappa = cohen_kappa_score(h, l) if len(set(h)) > 1 or len(set(l)) > 1 else float("nan")
    print(f"\nYou vs LLM on {len(both)} answers: agreement {acc:.0%}, Cohen's kappa {kappa:.2f}")
    print("(kappa > 0.6 = substantial agreement: the LLM labels are good enough to train on)")
    return acc, kappa, len(both)


# ---------------------------------------------------------------- 3. evaluate + train
def prf(y_true, y_pred):
    from sklearn.metrics import f1_score, precision_score, recall_score
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "kept": float(np.mean(y_pred)),
    }


def build_classifier():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=2000, C=2.0),
    )


def cmd_train(args):
    import joblib
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    labels = load_labels()
    if labels.empty:
        raise SystemExit("No labels yet. Run: python src/label_fixes.py label")
    # human labels win where you gave them
    y = labels["llm_fix"].astype(bool).copy()
    has_human = labels["human_fix"].notna()
    y[has_human] = labels.loc[has_human, "human_fix"].astype(bool)
    X = labels["answer"].tolist()
    print(f"Labelled answers: {len(y)} | real fixes: {y.sum()} ({y.mean():.0%}) | human-checked: {has_human.sum()}")

    if y.sum() < 30:
        print(f"WARNING: only {y.sum()} real fixes to learn from; results will be noisy. "
              "Label more with: python src/label_fixes.py label --n 1500  (cached ones are not re-sent)")

    rows = {"keyword rule (old)": prf(y, labels["answer"].map(has_real_fix))}
    minority = int(min(y.sum(), (~y).sum()))
    if minority < 2:
        raise SystemExit("Need at least 2 examples of each class. Label more: label --n 1000")
    folds = min(5, minority)
    cv = StratifiedKFold(folds, shuffle=True, random_state=config.RANDOM_SEED)
    rows[f"classifier ({folds}-fold CV)"] = prf(y, cross_val_predict(build_classifier(), X, y, cv=cv))
    rows["keep everything"] = prf(y, np.ones(len(y), dtype=bool))
    table = pd.DataFrame(rows).T.round(3)
    print("\nHow well does each filter find real fixes? (truth = LLM labels, human where checked)")
    print(table.to_string())
    print("\nprecision = of the answers KEPT, how many really contain a fix (junk let through lowers it)")
    print("recall    = of the real fixes, how many were kept (good answers thrown away lowers it)")

    clf = build_classifier().fit(X, y)
    joblib.dump(clf, config.FIX_CLASSIFIER)
    print(f"\nTrained on all labels and saved to {config.FIX_CLASSIFIER}")
    print("prepare_data.py now uses it automatically. Re-run:  python src/prepare_data.py && python src/build_index.py")

    agree = report_agreement(labels)
    from evaluate import to_markdown
    md = ["# Fix filter evaluation", "",
          f"- Labelled answers: {len(y)} (random sample of unique English IT answers)",
          f"- Real fixes: {int(y.sum())} ({y.mean():.0%})",
          f"- Labels: LLM for all, human-checked: {int(has_human.sum())} (human label used where given)"]
    if agree:
        md.append(f"- Human vs LLM agreement: {agree[0]:.0%} (Cohen's kappa {agree[1]:.2f}, n={agree[2]})")
    md += ["", to_markdown(table)]
    REPORT.write_text("\n".join(md))
    print(f"Report saved to {REPORT} (paste into your README)")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("label")
    p.add_argument("--n", type=int, default=600, help="answers to label")
    p.add_argument("--batch", type=int, default=10, help="answers per LLM call")
    p.add_argument("--pause", type=float, default=1.0, help="seconds between calls (free-tier rate limits)")
    p = sub.add_parser("review")
    p.add_argument("--n", type=int, default=30)
    sub.add_parser("train")
    args = parser.parse_args()
    {"label": cmd_label, "review": cmd_review, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
