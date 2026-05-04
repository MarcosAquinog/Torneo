"""
FastAPI inference server for Vietnamese fact checking.

POST /predict
  Body: {"claim": "...", "evidence": "..."}
  Returns: {"predicted_label": "SUPPORTED" | "REFUTED"}

GET /health  -> {"status": "ok"}
"""

import os
import json
import logging
from contextlib import asynccontextmanager
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = os.environ.get("MODEL_DIR", "./model_fast")

_vectorizers = None
_classifier  = None
_id2label: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _vectorizers, _classifier, _id2label
    logger.info(f"Loading model from {MODEL_DIR}")

    artifact = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))
    _vectorizers = artifact["vectorizers"]
    _classifier  = artifact["classifier"]

    with open(os.path.join(MODEL_DIR, "label_map.json")) as f:
        _id2label = json.load(f)["id2label"]

    logger.info(f"Model ready. Labels: {_id2label}")
    yield


app = FastAPI(title="Fact Checking API", version="1.0.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    claim: str
    evidence: str


class PredictResponse(BaseModel):
    predicted_label: str


def _featurize(claim: str, evidence: str):
    vec_claim, vec_evid, vec_comb = _vectorizers
    combined = f"{claim} {evidence}"
    X_c = vec_claim.transform([claim])
    X_e = vec_evid.transform([evidence])
    X_w = vec_comb.transform([combined])
    return hstack([X_c, X_e, X_w])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if _classifier is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    claim    = req.claim.strip()
    evidence = req.evidence.strip()

    if not claim:
        raise HTTPException(status_code=422, detail="'claim' must not be empty")
    if not evidence:
        raise HTTPException(status_code=422, detail="'evidence' must not be empty")

    X = _featurize(claim, evidence)
    predicted_id = int(_classifier.predict(X)[0])
    predicted_label = _id2label.get(str(predicted_id), "REFUTED")

    return PredictResponse(predicted_label=predicted_label)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
