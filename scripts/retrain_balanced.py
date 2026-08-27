"""Retrain model with balanced Khmer dataset.

Uses data/external/balanced_khmer.csv (30K balanced rows) to retrain
xlm-roberta-base for 3-class sentiment.

Usage:
  python scripts/retrain_balanced.py
  python scripts/retrain_balanced.py --smoke    # Quick test: 500 rows, 1 epoch
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# ---- Config ----
MODEL_NAME = "xlm-roberta-base"
OUT_DIR = PROJECT_ROOT / "models" / "khmer-sentiment-3class-v3"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_FILE = PROJECT_ROOT / "data" / "external" / "balanced_khmer.csv"
MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 4
LR = 2e-5
SEED = 42
LABELS = ["negative", "neutral", "positive"]
LABEL_TO_ID = {lab: i for i, lab in enumerate(LABELS)}
VAL_SIZE = 0.15  # 15% for validation


class TextDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[i], dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fct = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32, device=self.args.device)
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = self.loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "eval_accuracy": float(accuracy_score(labels, preds)),
        "eval_macro_f1": float(f1_score(labels, preds, average="macro")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="Quick test: 500 rows, 1 epoch, temp dir")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Output model directory")
    args = ap.parse_args()

    smoke = args.smoke
    out_dir = args.out_dir or OUT_DIR
    epochs = EPOCHS

    if smoke:
        out_dir = Path(tempfile.mkdtemp(prefix="smoke_retrain_"))
        epochs = 1
        print("SMOKE MODE: 500 rows, 1 epoch, temp dir")

    # ---- Load and split data ----
    print(f"Loading data from {DATA_FILE}...")
    df = pd.read_csv(DATA_FILE)
    df = df.dropna(subset=["text", "label"])
    df = df[df["label"].isin(LABELS)].copy()

    if smoke:
        df = df.head(500)

    print(f"Total rows: {len(df)}")
    print(f"Label distribution:\n{df['label'].value_counts()}\n")

    train_df, val_df = train_test_split(
        df, test_size=VAL_SIZE, random_state=SEED, stratify=df["label"]
    )
    print(f"Train: {len(train_df)} rows")
    print(f"Val: {len(val_df)} rows\n")

    # ---- Tokenize ----
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3,
        id2label={i: l for i, l in enumerate(LABELS)},
        label2id=LABEL_TO_ID,
    )

    def tokenize(texts):
        return tokenizer(texts.tolist(), truncation=True, max_length=MAX_LEN, padding=False)

    train_enc = tokenize(train_df["text"])
    val_enc = tokenize(val_df["text"])

    train_df["label_id"] = train_df["label"].map(LABEL_TO_ID)
    val_df["label_id"] = val_df["label"].map(LABEL_TO_ID)

    train_ds = TextDataset(train_enc, train_df["label_id"].tolist())
    val_ds = TextDataset(val_enc, val_df["label_id"].tolist())

    # ---- Class weights (data is balanced, but use weights for robustness) ----
    counts = train_df["label"].value_counts().to_dict()
    total = len(train_df)
    class_weights = [total / (len(LABELS) * counts.get(lab, 1)) for lab in LABELS]
    print("Class weights:", dict(zip(LABELS, [round(w, 3) for w in class_weights])))

    # ---- Training args ----
    training_args = TrainingArguments(
        output_dir=str(REPORTS_DIR / "retrain_out"),
        seed=SEED,
        data_seed=SEED,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=epochs,
        learning_rate=LR,
        warmup_steps=500,
        weight_decay=0.01,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        report_to=[],
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )

    # ---- Train ----
    print("\nStarting training...")
    trainer.train()

    # ---- Save model ----
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"\nModel saved to {out_dir}")

    # ---- Evaluate ----
    metrics = trainer.evaluate(eval_dataset=val_ds)
    print(f"\nFinal val metrics: {json.dumps(metrics, indent=2)}")

    preds = trainer.predict(val_ds)
    y_pred = np.argmax(preds.predictions, axis=-1)
    y_true = val_df["label_id"].tolist()

    # ---- Classification report ----
    report_str = classification_report(y_true, y_pred, target_names=LABELS, zero_division=0)
    print(f"\nClassification Report:\n{report_str}")

    # ---- Per-class metrics ----
    per_class = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    report = {
        "model": MODEL_NAME,
        "out_dir": str(out_dir),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "epochs": epochs,
        "max_length": MAX_LEN,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "val": {k: round(float(v), 4) for k, v in metrics.items()},
        "per_class": {
            lab: {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f), 4),
                "support": int(s),
            }
            for lab, p, r, f, s in zip(LABELS, *per_class)
        },
        "confusion_matrix": {
            "rows": LABELS, "cols": LABELS, "values": cm.tolist()
        },
    }

    REPORTS_DIR.mkdir(exist_ok=True)
    report_name = "retrain_balanced.json" if not smoke else "retrain_balanced_smoke.json"
    (REPORTS_DIR / report_name).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nReport saved to {REPORTS_DIR / report_name}")


if __name__ == "__main__":
    main()
