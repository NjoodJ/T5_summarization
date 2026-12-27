import argparse
import json

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from config import (
    BASE_MODEL,
    BATCH_SIZE,
    DATA_PATH,
    EPOCHS,
    LEARNING_RATE,
    MAX_SOURCE_TOKENS,
    MAX_TARGET_TOKENS,
    MODEL_DIR,
    NUM_BEAMS,
    RANDOM_STATE,
    RESULTS_DIR,
    TASK_PREFIX,
)
from rouge import lead_baseline, rouge_scores


def load_data(path, sample=None) -> pd.DataFrame:
    df = pd.read_csv(path, encoding_errors="replace")[["headlines", "text"]]
    df = df.dropna().drop_duplicates(subset=["text"])
    df["text"] = df["text"].str.strip()
    df["headlines"] = df["headlines"].str.strip()

    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=RANDOM_STATE)

    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame):
    train, rest = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    val, test = train_test_split(rest, test_size=0.5, random_state=RANDOM_STATE)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def build_tokenize_fn(tokenizer):
    def tokenize(batch):
        model_inputs = tokenizer(
            [TASK_PREFIX + text for text in batch["text"]],
            max_length=MAX_SOURCE_TOKENS,
            truncation=True,
        )
        labels = tokenizer(text_target=batch["headlines"], max_length=MAX_TARGET_TOKENS, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return tokenize


def build_metrics_fn(tokenizer):
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        return rouge_scores(decoded_preds, decoded_labels)

    return compute_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--epochs", type=float, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = ap.parse_args()

    print("=" * 60)
    print(f"  Headline Generation — fine-tuning {BASE_MODEL}")
    print("=" * 60)

    df = load_data(args.data, args.sample)
    train_df, val_df, test_df = split_data(df)
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
    tokenize = build_tokenize_fn(tokenizer)

    columns = ["headlines", "text"]
    train_ds = Dataset.from_pandas(train_df).map(tokenize, batched=True, remove_columns=columns)
    val_ds = Dataset.from_pandas(val_df).map(tokenize, batched=True, remove_columns=columns)
    test_ds = Dataset.from_pandas(test_df).map(tokenize, batched=True, remove_columns=columns)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(MODEL_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_TOKENS,
        generation_num_beams=NUM_BEAMS,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=RANDOM_STATE,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        processing_class=tokenizer,
        compute_metrics=build_metrics_fn(tokenizer),
    )

    trainer.train()

    test_metrics = trainer.predict(test_ds).metrics
    t5_scores = {key.replace("test_", ""): value for key, value in test_metrics.items() if "rouge" in key}
    lead_scores = rouge_scores(lead_baseline(test_df["text"].tolist()), test_df["headlines"].tolist())

    print("=" * 60)
    print(f"Lead-10 baseline : {lead_scores}")
    print(f"T5 fine-tuned    : {t5_scores}")
    print("=" * 60)

    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "test_rouge.json").write_text(json.dumps({
        "test_size":        len(test_df),
        "lead_10_baseline": lead_scores,
        "t5_small":         t5_scores,
    }, indent=2))

    print(f"Saved : {MODEL_DIR}")


if __name__ == "__main__":
    main()
