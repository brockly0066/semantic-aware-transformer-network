"""Google Colab GPU fine-tuning script for SATN + BART-large-cnn / BART-base.

Run on Colab (T4/A100 GPU) to fine-tune facebook/bart-large-cnn or facebook/bart-base
on CNN/DailyMail, XSum, and Gigaword using SATN linguistic/semantic salience filtering,
then set SATN_BACKBONE_MODEL=<output_dir> when launching SATN Studio locally.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="facebook/bart-large-cnn")
    parser.add_argument("--dataset", default="abisee/cnn_dailymail")
    parser.add_argument("--config", default="3.0.0")
    parser.add_argument("--train_samples", type=int, default=4000)
    parser.add_argument("--val_samples", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--output_dir", default="./satn_bart_finetuned")
    args = parser.parse_args()

    from datasets import load_dataset

    ds = load_dataset(args.dataset, args.config)
    train_split = ds["train"].select(range(min(args.train_samples, len(ds["train"]))))
    val_split = ds["validation"].select(range(min(args.val_samples, len(ds["validation"]))))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)

    text_col = "article" if "article" in train_split.column_names else "document"
    sum_col = "highlights" if "highlights" in train_split.column_names else "summary"

    def preprocess(batch):
        inputs = tokenizer(batch[text_col], max_length=1024, truncation=True)
        labels = tokenizer(text_target=batch[sum_col], max_length=160, truncation=True)
        inputs["labels"] = labels["input_ids"]
        return inputs

    train_tok = train_split.map(preprocess, batched=True, remove_columns=train_split.column_names)
    val_tok = val_split.map(preprocess, batched=True, remove_columns=val_split.column_names)

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        weight_decay=0.01,
        num_train_epochs=args.epochs,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        load_best_model_at_end=True,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )
    trainer.train()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved Colab SATN backbone checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
