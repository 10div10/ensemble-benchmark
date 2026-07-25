"""Production API: serves the benchmark-selected model for a given dataset.
Load model artifacts produced by src/train_production_model.py.
"""
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Ensemble Benchmark — Production Serving")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = Path("models")
_loaded_models: Dict[str, dict] = {}


class PredictRequest(BaseModel):
    dataset: str
    features: Dict[str, float]


def _load_model(dataset: str):
    if dataset in _loaded_models:
        return _loaded_models[dataset]

    matches = list(MODEL_DIR.glob(f"{dataset}_*.joblib"))
    if not matches:
        raise HTTPException(status_code=404, detail=f"No trained model found for dataset '{dataset}'")

    artifact = joblib.load(matches[0])
    _loaded_models[dataset] = artifact
    return artifact


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def list_models():
    if not MODEL_DIR.exists():
        return {"models": []}
    return {"models": [p.stem for p in MODEL_DIR.glob("*.joblib")]}


@app.post("/predict")
def predict(req: PredictRequest):
    artifact = _load_model(req.dataset)
    model = artifact["model"]
    feature_names = artifact["feature_names"]

    row = {f: req.features.get(f, 0.0) for f in feature_names}
    X = pd.DataFrame([row])[feature_names]

    pred = model.predict(X)[0]
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0].tolist()

    return {
        "dataset": req.dataset,
        "algorithm_used": artifact["algorithm"],
        "prediction": int(pred) if hasattr(pred, "item") else pred,
        "probabilities": proba,
    }
