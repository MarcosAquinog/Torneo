"""
Fine-tune XLM-RoBERTa for Vietnamese multilingual fact checking.

Dataset: haisemei/fact-checking-dataset-label (Kaggle)
Labels:  SUPPORTED -> 1, REFUTED -> 0
Input:   [CLS] claim [SEP] evidence [SEP]
"""

import os
import sys
import json
import logging
import pandas as pd
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pass --quick for a fast CPU-friendly run (~25 min, ~2000 samples, length 128)
QUICK = "--quick" in sys.argv

MODEL_NAME = "xlm-roberta-base"
OUTPUT_DIR = "./model"
MAX_LENGTH = 128 if QUICK else 256
BATCH_SIZE = 8  if QUICK else 16
EPOCHS     = 3  if QUICK else 5
LR = 2e-5
SEED = 42

LABEL2ID = {"REFUTED": 0, "SUPPORTED": 1}
ID2LABEL = {0: "REFUTED", 1: "SUPPORTED"}


def download_dataset() -> pd.DataFrame:
    """Download from Kaggle and return a unified DataFrame."""
    import kagglehub

    logger.info("Downloading dataset from Kaggle...")
    path = kagglehub.dataset_download("haisemei/fact-checking-dataset-label")
    logger.info(f"Dataset downloaded to: {path}")

    # Discover CSV/JSON files
    data_path = Path(path)
    frames = []

    for csv_file in data_path.rglob("*.csv"):
        logger.info(f"Loading {csv_file}")
        df = pd.read_csv(csv_file)
        frames.append(df)

    for json_file in data_path.rglob("*.json"):
        logger.info(f"Loading {json_file}")
        try:
            df = pd.read_json(json_file)
            frames.append(df)
        except Exception:
            with open(json_file) as f:
                records = [json.loads(line) for line in f if line.strip()]
            frames.append(pd.DataFrame(records))

    if not frames:
        raise FileNotFoundError(f"No CSV/JSON files found under {path}")

    df = pd.concat(frames, ignore_index=True)
    logger.info(f"Raw dataset shape: {df.shape}")
    logger.info(f"Columns: {df.columns.tolist()}")
    return df


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Map varied column names to canonical: claim, evidence, label."""
    df.columns = [c.lower().strip() for c in df.columns]

    # Claim column
    for candidate in ["claim", "statement", "question", "text"]:
        if candidate in df.columns:
            df = df.rename(columns={candidate: "claim"})
            break

    # Evidence column
    for candidate in ["evidence", "context", "passage", "article", "document"]:
        if candidate in df.columns:
            df = df.rename(columns={candidate: "evidence"})
            break

    # Label column
    for candidate in ["label", "verdict", "tag", "class"]:
        if candidate in df.columns:
            df = df.rename(columns={candidate: "label"})
            break

    required = {"claim", "evidence", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Could not find columns: {missing}. Available: {df.columns.tolist()}")

    df = df[["claim", "evidence", "label"]].copy()
    return df


def clean_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise label strings and drop rows with unknown labels."""
    df["label"] = df["label"].astype(str).str.upper().str.strip()

    # Accept common variants
    mapping = {
        "SUPPORT": "SUPPORTED",
        "SUPPORTS": "SUPPORTED",
        "TRUE": "SUPPORTED",
        "CORRECT": "SUPPORTED",
        "REFUTE": "REFUTED",
        "REFUTES": "REFUTED",
        "FALSE": "REFUTED",
        "INCORRECT": "REFUTED",
    }
    df["label"] = df["label"].replace(mapping)

    before = len(df)
    df = df[df["label"].isin(LABEL2ID)].reset_index(drop=True)
    logger.info(f"Kept {len(df)}/{before} rows with valid labels")
    logger.info(f"Label distribution:\n{df['label'].value_counts()}")
    return df


class FactCheckDataset(Dataset):
    def __init__(self, claims, evidences, labels, tokenizer, max_length=MAX_LENGTH):
        self.encodings = tokenizer(
            list(claims),
            list(evidences),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # --- Data ---
    raw_df = download_dataset()
    df = normalize_dataframe(raw_df)
    df = clean_labels(df)

    df["label_id"] = df["label"].map(LABEL2ID)
    df["claim"] = df["claim"].fillna("").astype(str)
    df["evidence"] = df["evidence"].fillna("").astype(str)

    if QUICK:
        df = df.groupby("label").sample(n=min(1000, df["label"].value_counts().min()), random_state=SEED)
        logger.info(f"Quick mode: using {len(df)} samples")

    train_df, val_df = train_test_split(
        df, test_size=0.1, random_state=SEED, stratify=df["label_id"]
    )
    logger.info(f"Train: {len(train_df)}  Val: {len(val_df)}")

    # --- Tokenizer & Model ---
    logger.info(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    logger.info(f"Loading model: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_dataset = FactCheckDataset(
        train_df["claim"], train_df["evidence"], train_df["label_id"].tolist(), tokenizer
    )
    val_dataset = FactCheckDataset(
        val_df["claim"], val_df["evidence"], val_df["label_id"].tolist(), tokenizer
    )

    # --- Training ---
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=0.01,
        warmup_steps=200,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    logger.info("Starting training...")
    trainer.train()

    # --- Save ---
    logger.info(f"Saving best model to {OUTPUT_DIR}")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Save label mapping so the API can load it
    with open(os.path.join(OUTPUT_DIR, "label_map.json"), "w") as f:
        json.dump({"id2label": ID2LABEL, "label2id": LABEL2ID}, f)

    logger.info("Training complete.")


if __name__ == "__main__":
    main()
