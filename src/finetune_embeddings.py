"""Week 2, step 2: fine-tune the embedding model on IT tickets.

Idea: we show the model (query, correct ticket) pairs. MultipleNegativesRankingLoss
teaches it to pull each query close to its own ticket and push it away from all the
other tickets in the same batch. After training, the model "speaks IT": it learns that
"SSO keeps bouncing me back" and "login redirect loop" mean the same thing.

Runs on CPU for small data, but use a free GPU (Google Colab / Kaggle) for real data:
see notebooks/week2_finetune_colab.ipynb.

Usage:
  python src/finetune_embeddings.py                       # defaults: 3 epochs, batch 32
  python src/finetune_embeddings.py --epochs 1 --batch-size 16
  python src/finetune_embeddings.py --push-to-hub your-username/bge-small-it-helpdesk
"""
import argparse
import json
import random
import time

import pandas as pd

import config


def build_ir_evaluator(pairs: pd.DataFrame, kb: pd.DataFrame, name: str):
    from sentence_transformers.evaluation import InformationRetrievalEvaluator

    queries = {f"q{i}": q for i, q in enumerate(pairs["query"])}
    relevant = {f"q{i}": {t} for i, t in enumerate(pairs["ticket_id"])}
    corpus = dict(zip(kb["ticket_id"], kb["text"]))
    return InformationRetrievalEvaluator(
        queries, corpus, relevant, name=name,
        accuracy_at_k=[1, 5, 10], precision_recall_at_k=[1, 5, 10], mrr_at_k=[10], ndcg_at_k=[10], map_at_k=[10],
        show_progress_bar=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=config.EMBEDDING_MODEL)
    parser.add_argument("--output", default=str(config.FINETUNED_MODEL))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32, help="bigger = more in-batch negatives = usually better")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--val-share", type=float, default=0.1)
    parser.add_argument("--push-to-hub", help="Hugging Face repo id, e.g. yourname/bge-small-it-helpdesk")
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses,
    )
    from sentence_transformers.training_args import BatchSamplers

    kb = pd.read_csv(config.DATA_PROCESSED / "kb.csv")
    pairs = pd.read_csv(config.DATA_SYNTHETIC / "train_pairs.csv").dropna()

    # Validation split BY TICKET (not by row), so no ticket is in both train and validation.
    tickets = sorted(pairs["ticket_id"].unique())
    random.Random(config.RANDOM_SEED).shuffle(tickets)
    val_tickets = set(tickets[: max(1, int(len(tickets) * args.val_share))])
    val = pairs[pairs["ticket_id"].isin(val_tickets)]
    train = pairs[~pairs["ticket_id"].isin(val_tickets)]
    print(f"Train pairs: {len(train)} | Validation pairs: {len(val)} | Device: "
          f"{'GPU' if torch.cuda.is_available() else 'CPU'}")

    model = SentenceTransformer(args.base_model)
    evaluator = build_ir_evaluator(val, kb, "val")
    before = evaluator(model)

    train_ds = Dataset.from_dict({"anchor": train["query"].tolist(), "positive": train["positive"].tolist()})
    loss = losses.MultipleNegativesRankingLoss(model)
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(config.MODELS_DIR / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # same ticket twice in a batch would be a fake "negative"
        save_strategy="no",
        logging_steps=max(1, len(train_ds) // args.batch_size // 5),
        report_to="none",
        seed=config.RANDOM_SEED,
    )
    trainer = SentenceTransformerTrainer(model=model, args=training_args, train_dataset=train_ds, loss=loss)

    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60

    after = evaluator(model)
    model.save_pretrained(args.output)

    keys = ["val_cosine_accuracy@1", "val_cosine_recall@5", "val_cosine_recall@10", "val_cosine_mrr@10"]
    print(f"\nTraining took {minutes:.1f} min. Validation (held-out tickets):")
    print(f"{'metric':<24}{'before':>8}{'after':>8}")
    for k in keys:
        print(f"{k.replace('val_cosine_', ''):<24}{before[k]:>8.3f}{after[k]:>8.3f}")

    summary = {
        "base_model": args.base_model, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "train_pairs": len(train), "val_pairs": len(val), "minutes": round(minutes, 2),
        "val_before": {k: round(before[k], 4) for k in keys}, "val_after": {k: round(after[k], 4) for k in keys},
    }
    (config.RESULTS / "finetune_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nModel saved to {args.output}")

    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub)
        print(f"Pushed to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
