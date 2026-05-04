"""
Fast fact-checking model: TF-IDF (char n-grams) + Logistic Regression.
Trains in < 1 minute on CPU. Supports Vietnamese via character-level features.
Saves a sklearn pipeline to ./model_fast/model.joblib
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import hstack

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "./model_fast"
SEED = 42
LABEL2ID = {"REFUTED": 0, "SUPPORTED": 1}
ID2LABEL  = {0: "REFUTED",  1: "SUPPORTED"}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_dataset() -> pd.DataFrame:
    import kagglehub
    logger.info("Downloading dataset...")
    path = kagglehub.dataset_download("haisemei/fact-checking-dataset-label")
    logger.info(f"Downloaded to: {path}")

    frames = []
    for f in Path(path).rglob("*.json"):
        try:
            df = pd.read_json(f)
            frames.append(df)
            logger.info(f"  {f.name}: {len(df)} rows")
        except Exception:
            with open(f) as fh:
                records = [json.loads(line) for line in fh if line.strip()]
            frames.append(pd.DataFrame(records))

    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.lower() for c in df.columns]
    return df


def _best_evidence(df: pd.DataFrame) -> pd.Series:
    """Pick the richest non-empty evidence column available."""
    for col in ("evidence", "contexts", "seed_context"):
        if col in df.columns:
            s = df[col].astype(str).str.strip()
            non_empty = (s != "") & (s != "nan") & (s != "[]") & (s != "None")
            if non_empty.sum() > len(df) * 0.3:
                logger.info(f"Using '{col}' as evidence ({non_empty.sum()} non-empty rows)")
                return s.where(non_empty, other="")
    logger.warning("No good evidence column found; evidence will be empty")
    return pd.Series([""] * len(df))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    label_map = {
        "SUPPORT": "SUPPORTED", "SUPPORTS": "SUPPORTED", "TRUE": "SUPPORTED",
        "REFUTE":  "REFUTED",   "REFUTES":  "REFUTED",   "FALSE": "REFUTED",
    }
    df["label"] = df["label"].astype(str).str.upper().str.strip().replace(label_map)
    df = df[df["label"].isin(LABEL2ID)].reset_index(drop=True)
    df["claim"]    = df["claim"].fillna("").astype(str).str.strip()
    df["evidence"] = _best_evidence(df)
    # Guard: replace truly empty strings with a placeholder so TF-IDF doesn't fail
    df["claim"]    = df["claim"].replace("", "[EMPTY]")
    df["evidence"] = df["evidence"].replace("", "[EMPTY]")
    logger.info(f"Clean dataset: {len(df)} rows\n{df['label'].value_counts()}")
    return df


# ── Feature engineering ───────────────────────────────────────────────────────

def build_features(claims, evidences, vec_claim=None, vec_evid=None, fit=False):
    """
    Returns a sparse matrix of:
      - TF-IDF char 2-5 grams on claim
      - TF-IDF char 2-5 grams on evidence
      - TF-IDF word 1-2 grams on concatenated claim+evidence
    """
    import numpy as np
    claims    = [str(c) if (c is not None and not (isinstance(c, float) and np.isnan(c))) else "[EMPTY]" for c in claims]
    evidences = [str(e) if (e is not None and not (isinstance(e, float) and np.isnan(e))) else "[EMPTY]" for e in evidences]
    combined  = [f"{c} {e}" for c, e in zip(claims, evidences)]

    if fit:
        vec_claim = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                    max_features=50_000, sublinear_tf=True)
        vec_evid  = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                    max_features=50_000, sublinear_tf=True)
        vec_comb  = TfidfVectorizer(analyzer="word",    ngram_range=(1, 2),
                                    max_features=30_000, sublinear_tf=True)
        X_c = vec_claim.fit_transform(claims)
        X_e = vec_evid.fit_transform(evidences)
        X_w = vec_comb.fit_transform(combined)
        vecs = (vec_claim, vec_evid, vec_comb)
    else:
        vec_claim, vec_evid, vec_comb = vec_claim
        X_c = vec_claim.transform(claims)
        X_e = vec_evid.transform(evidences)
        X_w = vec_comb.transform(combined)
        vecs = (vec_claim, vec_evid, vec_comb)

    return hstack([X_c, X_e, X_w]), vecs


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    df = clean(load_dataset())
    df["label_id"] = df["label"].map(LABEL2ID)

    train_df, val_df = train_test_split(
        df, test_size=0.15, random_state=SEED, stratify=df["label_id"]
    )
    logger.info(f"Train: {len(train_df)}  Val: {len(val_df)}")

    logger.info("Building features...")
    X_train, vecs = build_features(
        train_df["claim"], train_df["evidence"], fit=True
    )
    X_val, _ = build_features(
        val_df["claim"], val_df["evidence"], vec_claim=vecs
    )

    logger.info("Training LogisticRegression...")
    clf = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=SEED,
        n_jobs=-1,
    )
    clf.fit(X_train, train_df["label_id"])

    preds = clf.predict(X_val)
    logger.info("\n" + classification_report(
        val_df["label_id"], preds, target_names=["REFUTED", "SUPPORTED"]
    ))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    joblib.dump({"vectorizers": vecs, "classifier": clf}, f"{OUTPUT_DIR}/model.joblib")
    with open(f"{OUTPUT_DIR}/label_map.json", "w") as f:
        json.dump({"id2label": ID2LABEL, "label2id": LABEL2ID}, f)

    logger.info(f"Model saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
