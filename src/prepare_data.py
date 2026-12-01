"""Day 3-4: download, clean and split the ticket data.

Output:
  data/processed/kb.csv    -> "knowledge base": past tickets WITH answers (what we search over)
  data/processed/test.csv  -> held-out "new" tickets (what we use to evaluate search)

Usage:
  python src/prepare_data.py                      # download from Hugging Face, IT queues only
  python src/prepare_data.py --all-queues         # keep every queue
  python src/prepare_data.py --csv data/sample_tickets.csv   # use a local CSV instead (offline test)
"""
import argparse
import re

import pandas as pd
from sklearn.model_selection import train_test_split

import config


def load_raw(csv_path: str | None) -> pd.DataFrame:
    if csv_path:
        print(f"Loading local file {csv_path}")
        return pd.read_csv(csv_path)

    from datasets import load_dataset  # imported here so the offline path works without it

    print(f"Downloading {config.HF_DATASET} from Hugging Face ...")
    ds = load_dataset(config.HF_DATASET)
    split = "train" if "train" in ds else list(ds.keys())[0]
    df = ds[split].to_pandas()
    df.to_csv(config.DATA_RAW / "tickets_raw.csv", index=False)
    print(f"Saved raw copy to {config.DATA_RAW / 'tickets_raw.csv'}")
    return df


def clean_text(text) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\\n", " ").replace("\\t", " ")  # literal "\n" text found in this dataset
    text = re.sub(r"\s+", " ", text)  # collapse real newlines / repeated spaces
    return text.strip()


# Many answers in this (synthetic) dataset only ask for more details ("please provide your
# account number and a time for a callback") and contain no actual fix. A copilot can't learn
# a fix from those, so we drop them by default. This is a simple keyword heuristic:
# an answer counts as a real fix if it contains at least one troubleshooting action.
FIX_ACTIONS = re.compile(
    r"\b(restart|reboot|reinstall|install|update|upgrade|reset|clear|delete|remove|disable|enable|"
    r"configure|reconfigure|change|switch|set|adjust|check|verify|ensure|confirm that|try|run|"
    r"re-?enter|re-?connect|reconnect|log ?out|sign ?out|log ?in again|roll ?back|patch|replace|"
    r"apply|allow|whitelist|open the|go to|navigate|select|click|increase|decrease|renew|"
    r"re-?assign|has been (fixed|resolved|restored|reset|unlocked|updated)|we have (fixed|resolved|restored|reset|unlocked|updated))\b",
    re.IGNORECASE,
)


def has_real_fix(answer: str) -> bool:
    return bool(FIX_ACTIONS.search(answer or ""))


def clean_frame(df: pd.DataFrame, all_queues: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Steps shared with label_fixes.py: English only, clean text, drop empty/short/duplicate
    tickets, keep IT queues. Fix filtering is NOT done here."""
    say = print if verbose else (lambda *a, **k: None)
    if "language" in df.columns:
        df = df[df["language"] == "en"]
        say(f"After English filter: {len(df):,}")
    df = df.copy()
    for col in ("subject", "body", "answer"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].map(clean_text)
    df = df[(df["body"].str.len() >= config.MIN_BODY_CHARS) & (df["answer"].str.len() > 0)]
    df = df.drop_duplicates(subset="body")
    say(f"After cleaning + dedupe: {len(df):,}")
    say("\nTickets per queue:")
    say(df["queue"].value_counts().to_string())
    if not all_queues:
        df = df[df["queue"].isin(config.IT_QUEUES)]
        say(f"\nAfter keeping IT queues {config.IT_QUEUES}: {len(df):,}")
        if len(df) == 0:
            raise SystemExit("No rows left. Check the queue names above and edit IT_QUEUES in config.py")
    return df


def fix_mask(answers: pd.Series, method: str) -> pd.Series:
    """True = the answer contains a real fix.
    method: 'classifier' (trained by label_fixes.py), 'keywords' (FIX_ACTIONS rule) or 'none'."""
    if method == "none":
        return pd.Series(True, index=answers.index)
    if method == "classifier":
        import joblib
        clf = joblib.load(config.FIX_CLASSIFIER)
        return pd.Series(clf.predict(answers.tolist()).astype(bool), index=answers.index)
    return answers.map(has_real_fix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Path to a local CSV instead of downloading")
    parser.add_argument("--all-queues", action="store_true", help="Do not filter to IT queues")
    parser.add_argument("--fix-filter", choices=["auto", "classifier", "keywords", "none"], default="auto",
                        help="How to drop answers with no real fix. auto = classifier if trained, else keywords")
    args = parser.parse_args()

    df = load_raw(args.csv)
    print(f"Raw rows: {len(df):,}")
    print("Columns:", list(df.columns))
    df = clean_frame(df, args.all_queues)

    method = args.fix_filter
    if method == "auto":
        method = "classifier" if config.FIX_CLASSIFIER.exists() else "keywords"
    mask = fix_mask(df["answer"], method)
    print(f"\nFix filter ({method}): real fix {mask.sum():,} | no fix, dropped {(~mask).sum():,}")
    df = df[mask]
    if len(df) == 0:
        raise SystemExit("No tickets left after the fix filter. Try --fix-filter none")

    # 5. One text field to search on
    df["text"] = (df["subject"] + ". " + df["body"]).str.strip(". ")

    keep = [c for c in ("text", "subject", "body", "answer", "queue", "type", "priority") if c in df.columns]
    df = df[keep].reset_index(drop=True)
    df.insert(0, "ticket_id", [f"T{i:05d}" for i in range(len(df))])

    # 6. Split: stratify by queue so every category appears in both sets
    counts = df["queue"].value_counts()
    stratify = df["queue"] if counts.min() >= 2 else None
    kb, test = train_test_split(
        df, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=stratify
    )

    kb.to_csv(config.DATA_PROCESSED / "kb.csv", index=False)
    test.to_csv(config.DATA_PROCESSED / "test.csv", index=False)
    print(f"\nKnowledge base: {len(kb):,} tickets -> {config.DATA_PROCESSED / 'kb.csv'}")
    print(f"Test set:       {len(test):,} tickets -> {config.DATA_PROCESSED / 'test.csv'}")


if __name__ == "__main__":
    main()
