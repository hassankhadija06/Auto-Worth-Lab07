from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="AutoWorth — Pakistan Used Car Price Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR), check_dir=False), name="static")

bundle = joblib.load(BASE_DIR / "car_price_model.joblib")
model = bundle["model"]
expected_columns = bundle["columns"]

MODEL_ALIASES = {
    "alto": ["alto"],
    "mehran": ["mehran", "mehran_vxr"],
    "cultus": ["cultus", "cultus_vxr"],
    "city": ["city", "city_ivtec"],
    "civic": ["civic"],
    "corolla": ["corolla", "corolla_gli"],
}


class CarInput(BaseModel):
    model_name: str
    year: int
    kms_driven: float
    fuel: str


@app.get("/")
def serve_frontend():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/car-model/{slug}")
def serve_car_3d_model(slug: str):
    """Resolve 360-degree 3D car models (.glb / .gltf) stored in static/."""
    safe_slug = "".join(ch for ch in slug.lower() if ch.isalnum() or ch in ("-", "_"))
    candidates = MODEL_ALIASES.get(safe_slug, [safe_slug])

    for name in candidates:
        glb_path = STATIC_DIR / f"{name}.glb"
        if glb_path.is_file():
            return FileResponse(glb_path, media_type="model/gltf-binary")
        gltf_path = STATIC_DIR / f"{name}.gltf"
        if gltf_path.is_file():
            return FileResponse(gltf_path, media_type="model/gltf+json")

    raise HTTPException(status_code=404, detail=f"3D model '{safe_slug}.glb' not found in static/")


@app.get("/car-image/{slug}")
def serve_car_cutout(slug: str):
    """Resolve 2D car cutout images (.png, .webp, .jfif, .jpg) for thumbnails and fallback."""
    safe_slug = "".join(ch for ch in slug.lower() if ch.isalnum() or ch in ("-", "_"))
    candidates = MODEL_ALIASES.get(safe_slug, [safe_slug])
    extensions = (".png", ".webp", ".jfif", ".jpg", ".jpeg")

    for name in candidates:
        for ext in extensions:
            file_path = STATIC_DIR / f"{name}{ext}"
            if file_path.is_file():
                return FileResponse(file_path)

    raise HTTPException(status_code=404, detail=f"Car cutout '{safe_slug}' not found in static/")


@app.post("/predict")
def predict_price(car: CarInput):
    age = 2020 - car.year
    km_k = car.kms_driven / 1000.0
    cng = 1 if car.fuel == "CNG" else 0

    raw_df = pd.DataFrame([{
        "Age": age,
        "KM_k": km_k,
        "CNG": cng,
        "Model": car.model_name
    }])

    encoded_df = pd.get_dummies(raw_df, columns=["Model"], dtype=int)
    final_df = encoded_df.reindex(columns=expected_columns, fill_value=0)

    prediction = model.predict(final_df)[0]
    return {"predicted_price_lakh": round(float(prediction), 2)}