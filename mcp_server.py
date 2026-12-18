import logging
import os
from typing import Optional

import httpx
from mcp.server import MCPServer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("autoworth-mcp")

API_BASE_URL = os.getenv("AUTOWORTH_API_URL", "http://127.0.0.1:8000").rstrip("/")

SUPPORTED_MODELS = [
    "Alto",
    "Mehran VXR",
    "Cultus VXR",
    "City IVTEC",
    "Civic",
    "Corolla GLI",
]

MODEL_ALIASES = {
    "alto": "Alto",
    "suzuki alto": "Alto",
    "mehran": "Mehran VXR",
    "mehran vxr": "Mehran VXR",
    "suzuki mehran": "Mehran VXR",
    "cultus": "Cultus VXR",
    "cultus vxr": "Cultus VXR",
    "suzuki cultus": "Cultus VXR",
    "city": "City IVTEC",
    "city ivtec": "City IVTEC",
    "honda city": "City IVTEC",
    "civic": "Civic",
    "honda civic": "Civic",
    "corolla": "Corolla GLI",
    "corolla gli": "Corolla GLI",
    "toyota corolla": "Corolla GLI",
    "toyota corolla gli": "Corolla GLI",
}

YEAR_MIN, YEAR_MAX = 2005, 2018
KMS_MIN, KMS_MAX = 1000, 300000

mcp = MCPServer("AutoWorth Car Price Predictor")


def _normalize_model(raw_name: str) -> str:
    key = " ".join(raw_name.strip().lower().split())
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    for alias, canonical in MODEL_ALIASES.items():
        if alias in key or key in alias:
            return canonical
    raise ValueError(
        f"Unsupported model '{raw_name}'. Supported models: {', '.join(SUPPORTED_MODELS)}."
    )


def _normalize_fuel(raw_fuel: Optional[str]) -> str:
    if not raw_fuel:
        return "Petrol"
    cleaned = raw_fuel.strip().lower()
    if cleaned in {"petrol", "gasoline"}:
        return "Petrol"
    if cleaned == "cng":
        return "CNG"
    raise ValueError(f"Unsupported fuel '{raw_fuel}'. Supported values: Petrol, CNG.")


async def _call_predict_api(
    model_name: str,
    year: int,
    kms_driven: float,
    fuel: str = "Petrol",
) -> dict:
    canonical_model = _normalize_model(model_name)
    canonical_fuel = _normalize_fuel(fuel)

    notes: list[str] = []
    if canonical_model.lower() != model_name.strip().lower():
        notes.append(f"Mapped model '{model_name}' to supported variant '{canonical_model}'.")

    api_year = year
    if year > YEAR_MAX:
        api_year = YEAR_MAX
        notes.append(
            f"Requested year {year} is newer than the model's trained range ({YEAR_MIN}-{YEAR_MAX}); "
            f"estimated using {YEAR_MAX} as the nearest supported year."
        )
    elif year < YEAR_MIN:
        api_year = YEAR_MIN
        notes.append(
            f"Requested year {year} is older than the model's trained range ({YEAR_MIN}-{YEAR_MAX}); "
            f"estimated using {YEAR_MIN} as the nearest supported year."
        )

    api_kms = max(KMS_MIN, min(KMS_MAX, float(kms_driven)))
    if api_kms != float(kms_driven):
        notes.append(f"Mileage clamped to supported range {KMS_MIN:,}-{KMS_MAX:,} km.")

    payload = {
        "model_name": canonical_model,
        "year": int(api_year),
        "kms_driven": api_kms,
        "fuel": canonical_fuel,
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(f"{API_BASE_URL}/predict", json=payload)
        resp.raise_for_status()
        data = resp.json()

    return {
        "input_used": payload,
        "predicted_price_lakh": data["predicted_price_lakh"],
        "currency": data["currency"],
        "spread_lakh": data["spread_lakh"],
        "range_lakh": data["range_lakh"],
        "api_warning": data.get("warning"),
        "adjustment_notes": notes,
    }


@mcp.resource("autoworth://options")
async def get_supported_options() -> dict:
    """Return allowed car models, fuel types, numeric bounds, and model metrics from the API."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(f"{API_BASE_URL}/options")
        resp.raise_for_status()
        return resp.json()


@mcp.tool()
async def predict_car_price(
    model_name: str,
    year: int,
    kms_driven: float,
    fuel: str = "Petrol",
    engine_cc: Optional[int] = None,
    transmission: Optional[str] = None,
) -> dict:
    """Estimate the used car price in Lakh PKR using the AutoWorth Linear Regression REST API.

    Args:
        model_name: Car model (e.g., Alto, Mehran VXR, Cultus VXR, City IVTEC, Civic, Corolla GLI).
        year: Manufacturing year (model trained on 2005-2018; out-of-range years use the nearest bound with a note).
        kms_driven: Odometer reading in kilometers (1,000-300,000).
        fuel: Fuel type ('Petrol' or 'CNG'). Defaults to 'Petrol'.
        engine_cc: Optional engine displacement mentioned by the user (not used by the regression model).
        transmission: Optional transmission mentioned by the user (not used by the regression model).
    """
    result = await _call_predict_api(model_name, year, kms_driven, fuel)

    ignored_specs = []
    if engine_cc is not None:
        ignored_specs.append(f"engine_cc ({engine_cc}cc)")
    if transmission:
        ignored_specs.append(f"transmission ({transmission})")
    if ignored_specs:
        result["adjustment_notes"].append(
            f"Note: {', '.join(ignored_specs)} is not a feature in the Linear Regression API, "
            "so it did not directly adjust the estimate."
        )
    return result


@mcp.tool()
async def compare_car_prices(cars: list[dict]) -> dict:
    """Compare estimated prices of 2 or more used cars side by side via the AutoWorth API.

    Each item in `cars` must include:
      - model_name (str)
      - year (int)
      - kms_driven (float)
      - fuel (str, optional, default 'Petrol')
    """
    if len(cars) < 2:
        raise ValueError("Provide at least 2 cars to compare.")

    results = []
    for car in cars:
        pred = await _call_predict_api(
            model_name=car["model_name"],
            year=int(car["year"]),
            kms_driven=float(car["kms_driven"]),
            fuel=car.get("fuel", "Petrol"),
        )
        results.append(pred)

    ranked = sorted(results, key=lambda x: x["predicted_price_lakh"])
    cheapest = ranked[0]
    most_expensive = ranked[-1]

    return {
        "ranked_by_price": ranked,
        "cheapest_option": cheapest["input_used"],
        "most_expensive_option": most_expensive["input_used"],
        "price_gap_lakh": round(
            most_expensive["predicted_price_lakh"] - cheapest["predicted_price_lakh"], 2
        ),
        "currency": "Lakh PKR",
    }


@mcp.tool()
async def analyze_car_value(
    model_name: str,
    year: int,
    kms_driven: float,
    fuel: str = "Petrol",
    asking_price_lakh: Optional[float] = None,
) -> dict:
    """Analyze a car's value using depreciation, mileage impact, and optional asking-price assessment.

    Args:
        model_name: Car model name.
        year: Manufacturing year.
        kms_driven: Odometer reading in km.
        fuel: 'Petrol' or 'CNG'.
        asking_price_lakh: Optional seller asking price in Lakh PKR to evaluate deal fairness.
    """
    base = await _call_predict_api(model_name, year, kms_driven, fuel)
    used_year = base["input_used"]["year"]
    used_kms = base["input_used"]["kms_driven"]
    canonical_model = base["input_used"]["model_name"]
    canonical_fuel = base["input_used"]["fuel"]

    # Estimate 1-year depreciation using the existing API
    next_year_impact = None
    if used_year > YEAR_MIN:
        older = await _call_predict_api(canonical_model, used_year - 1, used_kms, canonical_fuel)
        next_year_impact = round(base["predicted_price_lakh"] - older["predicted_price_lakh"], 2)

    # Estimate impact of an extra 20,000 km driven
    mileage_impact_20k = None
    if used_kms + 20000 <= KMS_MAX:
        higher_km = await _call_predict_api(
            canonical_model, used_year, used_kms + 20000, canonical_fuel
        )
        mileage_impact_20k = round(base["predicted_price_lakh"] - higher_km["predicted_price_lakh"], 2)

    # Deal assessment if seller asking price is supplied
    deal_assessment = None
    if asking_price_lakh is not None:
        low, high = base["range_lakh"]
        diff = round(asking_price_lakh - base["predicted_price_lakh"], 2)
        if asking_price_lakh < low:
            verdict = "Below market range — potentially a strong deal (verify condition & documents)."
        elif asking_price_lakh <= high:
            verdict = "Fairly priced — within the typical market range."
        else:
            verdict = "Overpriced — above the expected market range; room to negotiate."
        deal_assessment = {
            "asking_price_lakh": asking_price_lakh,
            "difference_from_estimate_lakh": diff,
            "verdict": verdict,
        }

    return {
        "valuation": base,
        "estimated_1yr_age_difference_lakh": next_year_impact,
        "estimated_20k_km_wear_drop_lakh": mileage_impact_20k,
        "deal_assessment": deal_assessment,
        "negotiation_target_lakh": base["range_lakh"][0],
    }


if __name__ == "__main__":
    mcp.run()  # Runs over stdio by default