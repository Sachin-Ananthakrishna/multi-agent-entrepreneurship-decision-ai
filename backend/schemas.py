"""Pydantic models for the FastAPI wrapper.

These models mirror the exact input domain and output structure of the
existing Python agents. No business logic lives here — this is purely a
wire-format adapter for the React frontend.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# =============================================================================
# Request Models
# =============================================================================


class BusinessAssessmentRequest(BaseModel):
    capacity: int = Field(..., description="Seating capacity (number of seats).", ge=1)
    avg_spend: float = Field(..., description="Average meal price in INR.", gt=0)
    footfall: int = Field(..., description="Expected footfall per day.", ge=1)
    competition: str = Field(
        ...,
        description="Competition level (Low / Medium / High).",
        pattern="^(Low|Medium|High)$",
    )
    city: str = Field(..., description="City / location label.")
    cuisine: str = Field(..., description="Cuisine type.")
    investment: float = Field(..., description="Total investment in INR.", gt=0)


# -------------------------------------------------------------------------
# Response Models
# -------------------------------------------------------------------------


class TopFeature(BaseModel):
    feature: str
    shap_value: float
    impact: str


class RevenueExplanation(BaseModel):
    prediction: float
    top_features: List[TopFeature]
    explainer_type: str
    feature_count: int


class SuccessExplanation(BaseModel):
    prediction: float
    top_features: List[TopFeature]
    explainer_type: str
    feature_count: int


class ExplanationOutput(BaseModel):
    revenue: RevenueExplanation
    success: SuccessExplanation
    text_explanation: str


class ModelInputRow(BaseModel):
    Capacity: int
    Avg_Spend: float
    Footfall_per_Day: int
    Competition: str
    Location: str
    Cuisine: str


class DisplayRow(BaseModel):
    Capacity: int
    AvgMealPriceAverageSpend: float = Field(alias="Avg Meal Price / Average Spend")
    FootfallPerDay: int = Field(alias="Footfall per day")
    Competition: str
    ActualLocationCity: str = Field(alias="Actual Location / City")
    MappedLocation: str = Field(alias="Mapped Location")
    CuisineType: str = Field(alias="Cuisine Type")


class RevenueSample(BaseModel):
    Footfall_per_Day: int
    RevenueRaw: float = Field(alias="Revenue (Raw)")
    RevenueSmoothed: float = Field(alias="Revenue (Smoothed)")
    SuccessProbabilityRaw: float = Field(alias="Success Probability (Raw)")
    SuccessProbabilitySmoothed: float = Field(alias="Success Probability (Smoothed)")


class VoteSummary(BaseModel):
    total_trees: int
    success_votes: float
    failure_votes: float
    success_probability: float


class PredictionOutput(BaseModel):
    location_category: str
    raw_predicted_revenue: float
    model_success_probability: float
    vote_summary: VoteSummary
    raw_success_vote_probability: float
    sensitivity: List[RevenueSample]
    predicted_revenue: float
    success_probability: float
    predicted_revenue_in_inr: float


class SimulationOutput(BaseModel):
    expected_profit: float
    variance: float
    std_dev: float
    profit_probability: float
    normalized_variance: float
    normalized_std_dev: float
    num_simulations: int
    # Lightweight percentiles/buckets for the histogram (computed backend-side).
    histogram_bins: List[float]
    histogram_counts: List[int]


class FinancialOutput(BaseModel):
    total_cost: float
    fixed_cost: float
    variable_cost: float
    roi: float
    payback_period: float
    annual_profit: float


class RiskOutput(BaseModel):
    financial_risk: float
    market_risk: float
    operational_risk: float
    risk_score: float
    risk_level: str


class DecisionOutput(BaseModel):
    profit_norm: float
    demand_norm: float
    competition_norm: float
    risk_norm: float
    weights: List[float]
    D_plus: float
    D_minus: float
    decision_score: float
    decision: str


class RAMDAOutput(BaseModel):
    expected_profit: float
    profit_norm: float
    success_probability: float
    decision_score: float
    variance: float
    normalized_variance: float
    lambda_used: float
    ramda_score: float
    decision: str
    confidence: str
    E_norm: float
    Var_norm: float


class StrategyOutput(BaseModel):
    pricing_strategy: str
    pricing_reason: str
    branding_strategy: str
    branding_reason: str
    promotional_strategy: str
    promotional_reason: str
    differentiation_strategy: str
    differentiation_reason: str
    expansion_strategy: str
    expansion_reason: str
    operational_insight: str
    strategy_confidence: str
    strategic_summary: str
    action_priority: str


class BusinessAssessmentResponse(BaseModel):
    # Echo input for the report / summary section.
    input: Dict[str, Any]
    prediction: PredictionOutput
    simulation: SimulationOutput
    financial: FinancialOutput
    risk: RiskOutput
    decision: DecisionOutput
    ramda: RAMDAOutput
    strategy: StrategyOutput
    explainability: ExplanationOutput
    # Convenience aggregate computed by the pipeline (no AI logic duplicated).
    executive: Dict[str, Any]
