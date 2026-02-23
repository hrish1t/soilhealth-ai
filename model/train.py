"""
SoilHealth AI — model/train.py
Generates synthetic soil dataset and trains a Random Forest Regressor
to predict a Soil Health Score (0–100).
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "soil_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "soil_rf_model.pkl")
ENC_PATH   = os.path.join(BASE_DIR, "model", "label_encoders.pkl")

# ── Constants ──────────────────────────────────────────────────────────────────
CROP_TYPES    = ["Rice", "Wheat", "Maize", "Soybean", "Cotton", "Sugarcane"]
GROWTH_STAGES = ["Sowing", "Vegetative", "Flowering"]
N_SAMPLES     = 5000
RANDOM_STATE  = 42

np.random.seed(RANDOM_STATE)


# ── Synthetic Data Generation ─────────────────────────────────────────────────
def generate_dataset(n: int = N_SAMPLES) -> pd.DataFrame:
    """
    Generate a realistic synthetic soil dataset.
    Health score is derived from agronomic rules so the model learns
    meaningful relationships rather than pure noise.
    """
    crop_type    = np.random.choice(CROP_TYPES, n)
    growth_stage = np.random.choice(GROWTH_STAGES, n)

    lat = np.random.uniform(8.0, 37.0, n)     # India-like range
    lon = np.random.uniform(68.0, 97.0, n)

    # Soil parameters with realistic distributions
    pH  = np.random.normal(6.5, 1.2, n).clip(3.5, 9.5)
    OC  = np.random.exponential(0.8, n).clip(0.1, 5.0)   # % organic carbon
    N   = np.random.normal(280, 80, n).clip(50, 600)      # kg/ha
    P   = np.random.normal(25, 15, n).clip(2, 100)        # kg/ha
    K   = np.random.normal(200, 80, n).clip(50, 600)      # kg/ha
    Pb  = np.random.exponential(8, n).clip(0, 120)        # mg/kg lead

    # ── Scoring Rules (agronomic heuristics) ──────────────────────────────────
    # pH score: optimal 6.0–7.0
    ph_score = np.where(
        (pH >= 6.0) & (pH <= 7.0), 25,
        np.where((pH >= 5.5) & (pH < 6.0) | (pH > 7.0) & (pH <= 7.5), 15,
                 np.where((pH >= 5.0) & (pH < 5.5) | (pH > 7.5) & (pH <= 8.0), 8, 2))
    ).astype(float)

    # OC score: higher is better (up to ~3%)
    oc_score = np.clip((OC / 3.0) * 20, 0, 20)

    # N score: optimal 200–400 kg/ha
    n_score = np.where(
        (N >= 200) & (N <= 400), 20,
        np.where((N >= 150) & (N < 200) | (N > 400) & (N <= 500), 12,
                 np.where((N >= 100) & (N < 150), 6, 3))
    ).astype(float)

    # P score: optimal 20–50 kg/ha
    p_score = np.where(
        (P >= 20) & (P <= 50), 15,
        np.where((P >= 10) & (P < 20) | (P > 50) & (P <= 70), 9, 4)
    ).astype(float)

    # K score: optimal 150–350 kg/ha
    k_score = np.where(
        (K >= 150) & (K <= 350), 10,
        np.where((K >= 100) & (K < 150) | (K > 350) & (K <= 450), 6, 2)
    ).astype(float)

    # Lead penalty: safe < 10 mg/kg (WHO guideline)
    pb_penalty = np.where(Pb < 10, 0,
                          np.where(Pb < 30, 5,
                                   np.where(Pb < 60, 12, 20)))

    # Base score with Gaussian noise
    base_score = ph_score + oc_score + n_score + p_score + k_score - pb_penalty
    noise      = np.random.normal(0, 3, n)
    health_score = np.clip(base_score + noise, 0, 100).round(1)

    df = pd.DataFrame({
        "lat": lat.round(4),
        "lon": lon.round(4),
        "crop_type": crop_type,
        "growth_stage": growth_stage,
        "pH": pH.round(2),
        "OC": OC.round(3),
        "N": N.round(1),
        "P": P.round(1),
        "K": K.round(1),
        "Pb": Pb.round(2),
        "health_score": health_score,
    })
    return df


# ── Training ──────────────────────────────────────────────────────────────────
def train():
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    print("▶  Generating synthetic dataset …")
    df = generate_dataset()
    df.to_csv(DATA_PATH, index=False)
    print(f"   Saved {len(df):,} rows → {DATA_PATH}")

    # Encode categoricals
    le_crop  = LabelEncoder().fit(CROP_TYPES)
    le_stage = LabelEncoder().fit(GROWTH_STAGES)
    df["crop_type_enc"]    = le_crop.transform(df["crop_type"])
    df["growth_stage_enc"] = le_stage.transform(df["growth_stage"])

    FEATURES = ["lat", "lon", "crop_type_enc", "growth_stage_enc",
                "pH", "OC", "N", "P", "K", "Pb"]
    TARGET   = "health_score"

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    print("▶  Training Random Forest Regressor …")
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=4,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)
    print(f"   MAE : {mae:.3f}")
    print(f"   R²  : {r2:.4f}")

    # Persist artefacts
    joblib.dump(model, MODEL_PATH)
    joblib.dump({"crop": le_crop, "stage": le_stage}, ENC_PATH)
    print(f"   Model saved → {MODEL_PATH}")
    print(f"   Encoders saved → {ENC_PATH}")
    print("✅  Training complete.")


if __name__ == "__main__":
    train()