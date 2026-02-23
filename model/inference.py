"""
SoilHealth AI — model/inference.py
Loads the trained model and returns a raw health score prediction.
"""

import os
import numpy as np
import joblib
from typing import Dict, Any

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "soil_rf_model.pkl")
ENC_PATH   = os.path.join(BASE_DIR, "model", "label_encoders.pkl")

_model    = None
_encoders = None


def _load():
    global _model, _encoders
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run `python model/train.py` first."
            )
        _model    = joblib.load(MODEL_PATH)
        _encoders = joblib.load(ENC_PATH)


def predict_score(features: Dict[str, Any]) -> float:
    """
    Accept a dict of raw soil features and return a health score (0–100).

    Required keys: lat, lon, crop_type, growth_stage, pH, OC, N, P, K, Pb
    """
    _load()

    le_crop  = _encoders["crop"]
    le_stage = _encoders["stage"]

    crop_enc  = le_crop.transform([features["crop_type"]])[0]
    stage_enc = le_stage.transform([features["growth_stage"]])[0]

    X = np.array([[
        features["lat"],
        features["lon"],
        crop_enc,
        stage_enc,
        features["pH"],
        features["OC"],
        features["N"],
        features["P"],
        features["K"],
        features["Pb"],
    ]])

    score = float(np.clip(_model.predict(X)[0], 0, 100))
    return round(score, 2)