import json
import logging
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import joblib
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("autoworth-api")

app = FastAPI(
    title="AutoWorth — Pakistan Used Car Price Predictor",
    description="FastAPI service serving a saved scikit-learn Linear Regression model for Pakistani used car prices.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"
STATIC_DIR = BASE_DIR / "static"

ALLOWED_MODELS = [
    "Alto",
    "Mehran VXR",
    "Cultus VXR",
    "City IVTEC",
    "Civic",
    "Corolla GLI",
]
ALLOWED_FUELS = ["Petrol", "CNG"]
YEAR_MIN, YEAR_MAX = 2005, 2018
KMS_MIN, KMS_MAX = 1000, 300000
TYPICAL_SPREAD_LAKH = 1.24

# Load saved model artifact once at startup
model = None
expected_columns = []
try:
    bundle = joblib.load(BASE_DIR / "car_price_model.joblib")
    model = bundle["model"]
    expected_columns = bundle["columns"]
    logger.info("Loaded car_price_model.joblib successfully (%d features).", len(expected_columns))
except Exception as exc:
    logger.error("Failed to load car_price_model.joblib: %s", exc)


class CarInput(BaseModel):
    model_name: Literal[
        "Alto",
        "Mehran VXR",
        "Cultus VXR",
        "City IVTEC",
        "Civic",
        "Corolla GLI",
    ] = Field(..., description="Supported Pakistani car model")
    year: int = Field(..., ge=YEAR_MIN, le=YEAR_MAX, description="Manufacturing year (2005–2018)")
    kms_driven: float = Field(..., ge=KMS_MIN, le=KMS_MAX, description="Odometer reading in km (1,000–300,000)")
    fuel: Literal["Petrol", "CNG"] = Field(..., description="Fuel configuration")


class PredictionResponse(BaseModel):
    predicted_price_lakh: float
    currency: str
    spread_lakh: float
    range_lakh: list[float]
    warning: Optional[str] = None


@app.get("/")
def serve_frontend():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/health")
def health_check():
    """Verify the API service and saved joblib model are ready."""
    is_ready = model is not None and len(expected_columns) > 0
    if not is_ready:
        raise HTTPException(status_code=503, detail="Model artifact not loaded")
    return {
        "status": "ok",
        "model_loaded": True,
        "artifact": "car_price_model.joblib",
        "features_count": len(expected_columns),
    }


@app.get("/options")
def get_options():
    """Provide allowed form choices and numeric bounds to the frontend UI."""
    metadata = {}
    meta_path = BASE_DIR / "metadata.json"
    if meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    return {
        "models": ALLOWED_MODELS,
        "fuels": ALLOWED_FUELS,
        "year_range": {"min": YEAR_MIN, "max": YEAR_MAX, "default": 2016},
        "kms_range": {"min": KMS_MIN, "max": KMS_MAX, "default": 60000},
        "currency": "Lakh PKR",
        "spread_lakh": TYPICAL_SPREAD_LAKH,
        "metrics": metadata.get("evaluation_metrics", {"test_mae_lakh": 1.24, "test_r2": 0.90}),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_price(car: CarInput):
    """Validate car details, run the saved regression model, and return estimate + range + caution."""
    if model is None:
        logger.error("Prediction attempted while model is unavailable.")
        raise HTTPException(status_code=503, detail="Saved model is not loaded on the server.")

    age = 2020 - car.year
    km_k = car.kms_driven / 1000.0
    cng = 1 if car.fuel == "CNG" else 0

    raw_df = pd.DataFrame([{
        "Age": age,
        "KM_k": km_k,
        "CNG": cng,
        "Model": car.model_name,
    }])

    encoded_df = pd.get_dummies(raw_df, columns=["Model"], dtype=int)
    final_df = encoded_df.reindex(columns=expected_columns, fill_value=0)

    raw_pred = float(model.predict(final_df)[0])
    predicted_lakh = round(max(0.5, raw_pred), 2)
    low_est = round(max(0.5, predicted_lakh - TYPICAL_SPREAD_LAKH), 2)
    high_est = round(predicted_lakh + TYPICAL_SPREAD_LAKH, 2)

    # Generate a helpful domain caution when inputs sit near the edges of training data
    warnings = []
    if car.kms_driven >= 200000:
        warnings.append("High odometer reading (>200,000 km): actual cash price depends heavily on engine condition.")
    if car.year <= 2006:
        warnings.append("Early model year (2005–2006): fewer market listings exist in this bracket.")
    if car.fuel == "CNG":
        warnings.append("CNG kit valuation varies by cylinder inspection and local fuel availability.")

    warning_msg = " ".join(warnings) if warnings else None

    logger.info(
        "Predict | model=%s year=%d kms=%.0f fuel=%s -> %.2f Lakh PKR",
        car.model_name,
        car.year,
        car.kms_driven,
        car.fuel,
        predicted_lakh,
    )

    return PredictionResponse(
        predicted_price_lakh=predicted_lakh,
        currency="Lakh PKR",
        spread_lakh=TYPICAL_SPREAD_LAKH,
        range_lakh=[low_est, high_est],
        warning=warning_msg,
    )


# Mount 3D model directory so /{slug}.glb works locally and on Vercel CDN
if PUBLIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR)), name="public")
elif STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR)), name="static")