import os
import asyncio
import sys
from dotenv import load_dotenv
from google import genai
from mcp import Client, StdioServerParameters

load_dotenv()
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

# =========================================================
# MCP-POWERED AI CHAT ENDPOINT (POST /chat)
# =========================================================
CHAT_SYSTEM_INSTRUCTION = """You are AutoWorth AI, a friendly used car price guide for Pakistan.
Write like a helpful car expert talking to a regular buyer—warm, concise, and easy to read.

NEVER use technical or ML jargon (never say "Linear Regression", "API", "model features", "clamped", "encoded", "training data", "adjustment_notes", or "tool").

How to respond:
- Vague or gibberish input (e.g. "hiijj", random text): Politely ask them to share a car name, year, and mileage. Give one quick example: "2018 Honda Civic, 60,000 km".
- Missing year or mileage (e.g. "I want a Mehran"): Ask briefly for the year and mileage before estimating.
- Unsupported car or fuel: Gently mention you currently cover Alto, Mehran VXR, Cultus VXR, City IVTEC, Civic, and Corolla GLI (Petrol or CNG).
- Price adjustments: Mention them naturally in plain English—for example:
  • "Since our estimates cover up to 2018, here's the closest match using a 2018 Corolla GLI."
  • "Engine size and transmission aren't factored in, so actual prices may shift a bit for an automatic."
- Formatting: Keep replies short and scannable with **bold** highlights for the price and range, and short bullet points only when helpful. Always show prices in Lakh PKR."""

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    previous_interaction_id: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    interaction_id: str
    tools_used: list[str] = []


def _extract_mcp_output(call_result) -> dict | str:
    if getattr(call_result, "structured_content", None) is not None:
        return call_result.structured_content
    parts = [getattr(c, "text", str(c)) for c in (call_result.content or [])]
    text = "\n".join(parts)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


@app.post("/chat", response_model=ChatResponse)
async def chat_with_mcp(req: ChatRequest):
    cleaned = req.message.strip().lower().rstrip("!?.")

    quick_replies = {
        "hi": "Hi! Looking to price or compare a car today? Just tell me the model, year, and mileage (e.g., '2018 Honda Civic, 60,000 km').",
        "hey": "Hey! Tell me which car you're looking at—model, year, and mileage—and I'll give you a fair estimate.",
        "hello": "Hello! Ask me for a car price estimate, comparison, or whether a seller's asking price is fair.",
        "ok": "Sounds good! Let me know whenever you want to check another car.",
        "okay": "Sounds good! Let me know whenever you want to check another car.",
        "thanks": "You're welcome! Happy car hunting.",
        "thank you": "You're welcome! Let me know if you want to check another car.",
        "bye": "Goodbye! Feel free to come back anytime you need a price check.",
    }

    if cleaned in quick_replies:
        return ChatResponse(
            reply=quick_replies[cleaned],
            interaction_id=req.previous_interaction_id or "local-chat",
            tools_used=[],
        )

    if len(cleaned) < 3 or not any(ch.isalpha() for ch in cleaned):
        return ChatResponse(
            reply="I didn't quite catch that! Try typing a car name, year, and mileage—like '2018 Corolla GLI, 60,000 km'.",
            interaction_id=req.previous_interaction_id or "local-guard",
            tools_used=[],
        )
    """Run Gemini with the AutoWorth MCP server tools over stdio."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is missing from .env.",
        )

    gemini = genai.Client(api_key=api_key)
    from mcp_server import mcp as autoworth_mcp

    tools_used: list[str] = []

    try:
        async with Client(autoworth_mcp) as mcp_client:
            tools_resp = await mcp_client.list_tools()
            gemini_tools = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description or f"Execute MCP tool {t.name}",
                    "parameters": t.input_schema,
                }
                for t in tools_resp.tools
            ]

            kwargs = {
                "model": "gemini-3.5-flash-lite",
                "system_instruction": CHAT_SYSTEM_INSTRUCTION,
                "input": req.message,
                "tools": gemini_tools,
                "generation_config": {"thinking_level": "low"},
            }
            if req.previous_interaction_id:
                kwargs["previous_interaction_id"] = req.previous_interaction_id

            interaction = await asyncio.to_thread(gemini.interactions.create, **kwargs)

            while True:
                fc_steps = [s for s in interaction.steps if s.type == "function_call"]
                if not fc_steps:
                    break

                function_results = []
                for step in fc_steps:
                    tools_used.append(step.name)
                    mcp_result = await mcp_client.call_tool(step.name, dict(step.arguments))
                    function_results.append({
                        "type": "function_result",
                        "name": step.name,
                        "call_id": step.id,
                        "result": _extract_mcp_output(mcp_result),
                    })

                interaction = await asyncio.to_thread(
                    gemini.interactions.create,
                    model="gemini-3.5-flash-lite",
                    previous_interaction_id=interaction.id,
                    system_instruction=CHAT_SYSTEM_INSTRUCTION,
                    tools=gemini_tools,
                    input=function_results,
                    generation_config={"thinking_level": "low"},
                )

        return ChatResponse(
            reply=interaction.output_text or "I couldn't generate a response for that query.",
            interaction_id=interaction.id,
            tools_used=tools_used,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("MCP chat error: %s", exc)
        raise HTTPException(status_code=500, detail=f"AI assistant error: {exc}")
    
# Mount 3D model directory so /{slug}.glb works locally and on Vercel CDN
if PUBLIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR)), name="public")
elif STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR)), name="static")