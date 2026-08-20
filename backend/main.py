"""FastAPI entrypoint for the AI Decision Support Platform.

This is a thin, pure API wrapper around the existing Python agents.  It
accepts a business scenario from the React frontend, calls
``backend.pipeline.run_assessment`` (which delegates to the exact same agents
used by the Streamlit dashboard), and returns the identical JSON payload.

Only the POST /api/analyze endpoint is exposed, plus a couple of read-only
helper endpoints (health, city/cuisine options, API schema).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.pipeline import run_assessment
from backend.schemas import BusinessAssessmentRequest, BusinessAssessmentResponse

logger = logging.getLogger("backend.main")

app = FastAPI(
    title="RAMDA AI Decision Support — API",
    version="1.0.0",
    description=(
        "Thin wrapper around the existing multi-agent Python backend "
        "(Prediction, Simulation, Financial, Risk, Decision, RAMDA, Strategy, "
        "Explainability). Outputs are mathematically identical to the original "
        "Streamlit application."
    ),
)

# Allow the Vite dev server (and any frontend origin) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    message: str


@app.get("/", response_model=HealthResponse)
def health() -> HealthResponse:
    """Simple health-check endpoint."""
    return HealthResponse(status="ok", message="RAMDA API is running.")


@app.get("/api/health", response_model=HealthResponse)
def api_health() -> HealthResponse:
    """Simple health-check endpoint."""
    return HealthResponse(status="ok", message="RAMDA API is running.")


# ---------------------------------------------------------------------------
# City / cuisine option helpers (identical dataset-derived lists as app.py)
# ---------------------------------------------------------------------------

from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from src.config import ENHANCED_DATA_PATH, INDIAN_DATA_PATH  # noqa: E402


def _normalize_city_label(value: str) -> str:
    cleaned = " ".join(str(value).strip().split())
    return cleaned.title() if cleaned else ""


@app.get("/api/options/cities", response_model=List[str])
def city_options() -> List[str]:
    """Return the same city list the Streamlit dashboard uses."""
    options = {
        "Bangalore",
        "Mumbai",
        "Delhi",
        "Manipal",
        "Mysore",
        "Hyderabad",
        "Chennai",
        "Pune",
        "Kolkata",
    }
    for dataset_path, column_name in [(ENHANCED_DATA_PATH, "City"), (INDIAN_DATA_PATH, "location")]:
        if not dataset_path.exists():
            continue
        try:
            df = pd.read_csv(dataset_path, usecols=[column_name])
        except ValueError:
            continue
        values = df[column_name].dropna().astype(str)
        options = {_normalize_city_label(v) for v in values}
        options.update({v for v in options if v})
    return sorted(options)


@app.get("/api/options/cuisines", response_model=List[str])
def cuisine_options() -> List[str]:
    """Return the cuisine list used by the Streamlit dashboard."""
    from src.config import DATA_PATH

    reference_df = pd.read_csv(DATA_PATH)
    cuisine_values = (
        reference_df["Cuisine"].dropna().astype(str).str.strip().replace("", pd.NA).dropna()
    )
    common_cuisines = {
        "Indian",
        "Chinese",
        "Italian",
        "South Indian",
        "North Indian",
        "Fast Food",
    }
    cuisine = set(cuisine_values.tolist()) | common_cuisines
    return sorted(cuisine)


# ---------------------------------------------------------------------------
# Main analysis endpoint
# ---------------------------------------------------------------------------


@app.post("/api/analyze", response_model=BusinessAssessmentResponse)
def analyze(request: BusinessAssessmentRequest) -> Dict[str, Any]:
    """Run the full multi-agent pipeline and return identical outputs."""
    try:
        result = run_assessment(
            capacity=request.capacity,
            avg_spend=request.avg_spend,
            footfall=request.footfall,
            competition=request.competition,
            city=request.city,
            cuisine=request.cuisine,
            investment=request.investment,
        )
        return result  # type: ignore[return-value]
    except Exception as exc:  # noqa: BLE001 — return a clean 500 to the UI
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
