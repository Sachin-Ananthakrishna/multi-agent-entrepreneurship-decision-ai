"""Core orchestration service for the FastAPI wrapper.

This module is a *pure adapter*: it calls the exact same Python agents that
the Streamlit ``app.py`` uses, in the exact same order, with the exact same
parameters and seeds, and returns their raw outputs (JSON-safe).  No AI
calculation, formula, threshold, or model artifact is modified here.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.decision_agent import DecisionAgent
from src.financial_agent import FinancialAgent
from src.prediction_agent import PredictionAgent
from src.ramda_agent import RAMDAAgent
from src.risk_agent import RiskAgent
from src.simulation_agent import MonteCarloSimulator
from src.strategy_agent import StrategyAgent


# ---------------------------------------------------------------------------
# Lazy-cached singletons (identical to app.py's @st.cache_resource approach)
# ---------------------------------------------------------------------------

_prediction_agent: PredictionAgent | None = None


def get_prediction_agent() -> PredictionAgent:
    """Return a cached PredictionAgent instance (models loaded once)."""
    global _prediction_agent
    if _prediction_agent is None:
        _prediction_agent = PredictionAgent(load_on_init=True)
    return _prediction_agent


def _safe_float(value: Any, default: float = float("nan")) -> float:
    """Convert a value to a JSON-safe float, guarding against inf/nan."""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default
    if math.isinf(val) or math.isnan(val):
        return default
    return val


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def build_histogram(
    profit_samples: np.ndarray,
    bins: int = 30,
) -> Dict[str, list]:
    """Build lightweight histogram buckets for the frontend chart.

    This is purely a presentation-adapter step (binning for display).  The
    underlying profit samples and all statistics remain untouched.
    """
    if profit_samples.size == 0:
        return {"bins": [], "counts": []}
    counts, edges = np.histogram(profit_samples, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return {
        "bins": [round(float(v), 2) for v in centers],
        "counts": [int(c) for c in counts],
    }


def run_assessment(
    *,
    capacity: int,
    avg_spend: float,
    footfall: int,
    competition: str,
    city: str,
    cuisine: str,
    investment: float,
) -> Dict[str, Any]:
    """Run the full multi-agent pipeline and return a JSON-serializable dict.

    The order of operations and the arguments passed to every agent are
    copied verbatim from ``app.py::main`` so that outputs are identical.
    """

    # ------------------------------------------------------------------
    # 1. Prediction Agent (includes SHAP explanation)
    # ------------------------------------------------------------------
    prediction_agent = get_prediction_agent()
    prediction_result = prediction_agent.predict(
        seating_capacity=capacity,
        average_meal_price=avg_spend,
        expected_footfall=footfall,
        city=city,
        cuisine=cuisine,
        competition=competition,
    )

    sensitivity_df: pd.DataFrame = prediction_result["sensitivity_df"]
    predicted_revenue = float(prediction_result["predicted_revenue"])
    success_probability = float(prediction_result["success_probability"])
    predicted_revenue_in_inr = float(prediction_result["predicted_revenue_in_inr"])
    raw_predicted_revenue = float(prediction_result["raw_predicted_revenue"])
    raw_success_vote_probability = float(prediction_result["raw_success_vote_probability"])
    model_success_probability = float(prediction_result["model_success_probability"])
    vote_summary = prediction_result["vote_summary"]

    # Serialize sensitivity DataFrame to a compact list of dicts.
    sensitivity = sensitivity_df.to_dict(orient="records")

    prediction_output = {
        "location_category": str(prediction_result["location_category"]),
        "raw_predicted_revenue": raw_predicted_revenue,
        "model_success_probability": model_success_probability,
        "vote_summary": {
            "total_trees": int(vote_summary["total_trees"]),
            "success_votes": float(vote_summary["success_votes"]),
            "failure_votes": float(vote_summary["failure_votes"]),
            "success_probability": float(vote_summary["success_probability"]),
        },
        "raw_success_vote_probability": raw_success_vote_probability,
        "sensitivity": sensitivity,
        "predicted_revenue": predicted_revenue,
        "success_probability": success_probability,
        "predicted_revenue_in_inr": predicted_revenue_in_inr,
    }

    # ------------------------------------------------------------------
    # 2. Simulation Agent (Monte Carlo)
    # ------------------------------------------------------------------
    simulator = MonteCarloSimulator(random_state=42)
    sim_result = simulator.simulate(
        predicted_revenue_in_inr,
        competition=competition,
        return_distribution=True,
    )
    expected_profit = float(sim_result["expected_profit"])
    variance = float(sim_result["variance"])
    std_dev = float(sim_result["std_dev"])
    profit_probability = float(sim_result["profit_probability"])
    profit_distribution = np.asarray(sim_result["profit_distribution"], dtype=float)

    histogram = _scaffold_histogram(profit_distribution)

    simulation_output = {
        "expected_profit": expected_profit,
        "variance": variance,
        "std_dev": std_dev,
        "profit_probability": profit_probability,
        "normalized_variance": float(sim_result["normalized_variance"]),
        "normalized_std_dev": float(sim_result["normalized_std_dev"]),
        "num_simulations": simulator.num_simulations,
        "histogram_bins": histogram["bins"],
        "histogram_counts": histogram["counts"],
    }

    # ------------------------------------------------------------------
    # 3. Financial Agent
    # ------------------------------------------------------------------
    financial_agent = FinancialAgent()
    financial_result = financial_agent.evaluate(
        predicted_revenue=predicted_revenue_in_inr,
        expected_profit=expected_profit,
        investment=investment,
    )
    financial_output = {
        "total_cost": float(financial_result["total_cost"]),
        "fixed_cost": float(financial_result["fixed_cost"]),
        "variable_cost": float(financial_result["variable_cost"]),
        "roi": float(financial_result["roi"]),
        "payback_period": _safe_float(financial_result["payback_period"], default=0.0),
        "annual_profit": expected_profit * 12.0,
    }

    # ------------------------------------------------------------------
    # 4. Risk Agent
    # ------------------------------------------------------------------
    risk_agent = RiskAgent()
    risk_result = risk_agent.assess(
        std_dev=std_dev,
        expected_profit=expected_profit,
        roi=float(financial_result["roi"]),
        competition=competition,
        capacity=capacity,
        footfall=footfall,
    )
    risk_output = {
        "financial_risk": float(risk_result["financial_risk"]),
        "market_risk": float(risk_result["market_risk"]),
        "operational_risk": float(risk_result["operational_risk"]),
        "risk_score": float(risk_result["risk_score"]),
        "risk_level": str(risk_result["risk_level"]),
    }

    # ------------------------------------------------------------------
    # 5. Decision Agent (AHP + TOPSIS)
    # ------------------------------------------------------------------
    decision_agent = DecisionAgent()
    decision_result = decision_agent.evaluate(
        expected_profit=expected_profit,
        success_probability=success_probability,
        competition=competition,
        risk_score=float(risk_result["risk_score"]),
        max_profit=max(expected_profit, 1.0),
    )
    decision_output = {
        "profit_norm": float(decision_result["profit_norm"]),
        "demand_norm": float(decision_result["demand_norm"]),
        "competition_norm": float(decision_result["competition_norm"]),
        "risk_norm": float(decision_result["risk_norm"]),
        "weights": [float(w) for w in decision_result["weights"]],
        "D_plus": float(decision_result["D_plus"]),
        "D_minus": float(decision_result["D_minus"]),
        "decision_score": float(decision_result["decision_score"]),
        "decision": str(decision_result["decision"]),
    }

    # ------------------------------------------------------------------
    # 6. RAMDA Agent
    # ------------------------------------------------------------------
    ramda_agent = RAMDAAgent()
    ramda_result = ramda_agent.evaluate(
        expected_profit=expected_profit,
        success_probability=success_probability,
        decision_score=float(decision_result["decision_score"]),
        variance=variance,
        risk_score=float(risk_result["risk_score"]),
        roi=float(financial_result["roi"]),
    )
    ramda_output = {
        "expected_profit": float(ramda_result["expected_profit"]),
        "profit_norm": float(ramda_result["profit_norm"]),
        "success_probability": float(ramda_result["success_probability"]),
        "decision_score": float(ramda_result["decision_score"]),
        "variance": float(ramda_result["variance"]),
        "normalized_variance": float(ramda_result["normalized_variance"]),
        "lambda_used": float(ramda_result["lambda_used"]),
        "ramda_score": float(ramda_result["ramda_score"]),
        "decision": str(ramda_result["decision"]),
        "confidence": str(ramda_result["confidence"]),
        "E_norm": float(ramda_result["E_norm"]),
        "Var_norm": float(ramda_result["Var_norm"]),
    }

    # ------------------------------------------------------------------
    # 7. Strategy Agent
    # ------------------------------------------------------------------
    strategy_agent = StrategyAgent()
    strategy_result = strategy_agent.generate_strategy(
        expected_profit=expected_profit,
        roi=float(financial_result["roi"]),
        risk_level=str(risk_result["risk_level"]),
        risk_score=float(risk_result["risk_score"]),
        final_decision=str(ramda_result["decision"]),
        competition=competition,
        avg_spend=avg_spend,
        success_probability=success_probability,
        capacity=capacity,
        footfall=footfall,
    )
    strategy_output = {
        "pricing_strategy": str(strategy_result["pricing_strategy"]),
        "pricing_reason": str(strategy_result["pricing_reason"]),
        "branding_strategy": str(strategy_result["branding_strategy"]),
        "branding_reason": str(strategy_result["branding_reason"]),
        "promotional_strategy": str(strategy_result["promotional_strategy"]),
        "promotional_reason": str(strategy_result["promotional_reason"]),
        "differentiation_strategy": str(strategy_result["differentiation_strategy"]),
        "differentiation_reason": str(strategy_result["differentiation_reason"]),
        "expansion_strategy": str(strategy_result["expansion_strategy"]),
        "expansion_reason": str(strategy_result["expansion_reason"]),
        "operational_insight": str(strategy_result["operational_insight"]),
        "strategy_confidence": str(strategy_result["strategy_confidence"]),
        "strategic_summary": str(strategy_result["strategic_summary"]),
        "action_priority": str(strategy_result["action_priority"]),
    }

    # ------------------------------------------------------------------
    # 8. Explainability (already attached in PredictionAgent.predict())
    # ------------------------------------------------------------------
    explanation = dict(prediction_result["explanation"])
    explanation_output = {
        "revenue": {
            "prediction": float(explanation["revenue"]["prediction"]),
            "top_features": [
                {
                    "feature": str(item["feature"]),
                    "shap_value": float(item["shap_value"]),
                    "impact": str(item["impact"]),
                }
                for item in explanation["revenue"]["top_features"]
            ],
            "explainer_type": str(explanation["revenue"]["explainer_type"]),
            "feature_count": int(explanation["revenue"]["feature_count"]),
        },
        "success": {
            "prediction": float(explanation["success"]["prediction"]),
            "top_features": [
                {
                    "feature": str(item["feature"]),
                    "shap_value": float(item["shap_value"]),
                    "impact": str(item["impact"]),
                }
                for item in explanation["success"]["top_features"]
            ],
            "explainer_type": str(explanation["success"]["explainer_type"]),
            "feature_count": int(explanation["success"]["feature_count"]),
        },
        "text_explanation": str(explanation["text_explanation"]),
    }

    # ------------------------------------------------------------------
    # Convenience executive summary (computed values only, no AI logic)
    # ------------------------------------------------------------------
    utilization = float(footfall) / max(float(capacity), 1.0)
    roi_value = float(financial_result["roi"])
    total_cost = float(financial_result["total_cost"])
    decision_label = str(ramda_result["decision"])
    risk_score_value = float(risk_result["risk_score"])

    executive = {
        "decision": decision_label,
        "ramda_score": float(ramda_result["ramda_score"]),
        "predicted_revenue": predicted_revenue_in_inr,
        "expected_profit": expected_profit,
        "roi": roi_value,
        "success_probability": success_probability,
        "risk_score": risk_score_value,
        "risk_level": str(risk_result["risk_level"]),
        "confidence": str(ramda_result["confidence"]),
        "payback_period": _safe_float(financial_output["payback_period"], default=0.0),
        "decision_score": float(decision_result["decision_score"]),
        "total_cost": total_cost,
        "profit_probability": profit_probability,
        "utilization": utilization,
    }

    return {
        "input": {
            "capacity": capacity,
            "avg_spend": avg_spend,
            "footfall": footfall,
            "competition": competition,
            "city": city,
            "cuisine": cuisine,
            "investment": investment,
        },
        "prediction": prediction_output,
        "simulation": simulation_output,
        "financial": financial_output,
        "risk": risk_output,
        "decision": decision_output,
        "ramda": ramda_output,
        "strategy": strategy_output,
        "explainability": explanation_output,
        "executive": executive,
    }


def _scaffold_histogram(profit_samples: np.ndarray, bins: int = 30) -> Dict[str, list]:
    """Build lightweight histogram buckets for the frontend chart."""
    if profit_samples.size == 0:
        return {"bins": [], "counts": []}
    counts, edges = np.histogram(profit_samples, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return {
        "bins": [round(float(c), 2) for c in centers],
        "counts": [int(c) for c in counts],
    }
