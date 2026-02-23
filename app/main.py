"""
SoilHealth AI — app/main.py
Compatible with Pydantic v1.
"""
import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, validator
from typing import List

from model.inference import predict_score
from utils.health_scoring import evaluate

app = FastAPI(
    title="SoilHealth AI",
    description="ML-powered soil health evaluation API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Serve frontend folder as static files ─────────────────────────────────────
FRONTEND_DIR = os.path.join(ROOT, "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

VALID_CROPS  = {"Rice", "Wheat", "Maize", "Soybean", "Cotton", "Sugarcane"}
VALID_STAGES = {"Sowing", "Vegetative", "Flowering"}


class SoilInput(BaseModel):
    lat: float = Field(..., ge=-90,  le=90)
    lon: float = Field(..., ge=-180, le=180)
    crop_type:    str = Field(...)
    growth_stage: str = Field(...)
    pH: float = Field(..., ge=0, le=14)
    OC: float = Field(..., ge=0, le=20)
    N:  float = Field(..., ge=0, le=900)
    P:  float = Field(..., ge=0, le=200)
    K:  float = Field(..., ge=0, le=900)
    Pb: float = Field(..., ge=0, le=500)

    @validator("crop_type")
    @classmethod
    def validate_crop(cls, v):
        if v not in VALID_CROPS:
            raise ValueError(f"crop_type must be one of {sorted(VALID_CROPS)}")
        return v

    @validator("growth_stage")
    @classmethod
    def validate_stage(cls, v):
        if v not in VALID_STAGES:
            raise ValueError(f"growth_stage must be one of {sorted(VALID_STAGES)}")
        return v

    class Config:
        schema_extra = {
            "example": {
                "lat": 20.5937, "lon": 78.9629,
                "crop_type": "Rice", "growth_stage": "Vegetative",
                "pH": 6.4, "OC": 1.2, "N": 280, "P": 22, "K": 190, "Pb": 7.5
            }
        }


class SoilOutput(BaseModel):
    health_score: float
    health_label: str
    suitability:  str
    alerts:       List[str]


# ── Serve index.html at root ──────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/health", tags=["Health"])
def health_check():
    return {"status": "healthy"}


@app.post("/api/predict", response_model=SoilOutput, tags=["Prediction"])
def predict(payload: SoilInput):
    try:
        features  = payload.dict()
        raw_score = predict_score(features)
        result    = evaluate(raw_score, features)
        return SoilOutput(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


@app.get("/api/meta", tags=["Meta"])
def get_meta():
    return {
        "crop_types":    sorted(VALID_CROPS),
        "growth_stages": sorted(VALID_STAGES),
    }