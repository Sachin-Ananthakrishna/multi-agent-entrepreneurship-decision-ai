from __future__ import annotations

from typing import Dict, List


class DecisionAgent:
    """Compute a decision score using AHP weights and TOPSIS distance."""

    def __init__(
        self,
        *,
        weights: List[float] | None = None,
        default_max_profit: float = 1.0,
    ) -> None:
        default_weights = [0.35, 0.25, 0.20, 0.20]
        self.weights = list(weights) if weights is not None else default_weights
        if len(self.weights) != 4:
            raise ValueError("weights must contain exactly 4 values.")
        if abs(sum(self.weights) - 1.0) > 1e-6:
            raise ValueError("weights must sum to 1.")

        if default_max_profit <= 0:
            raise ValueError("default_max_profit must be positive.")
        self.default_max_profit = float(default_max_profit)

    def evaluate(
        self,
        *,
        expected_profit: float,
        success_probability: float,
        competition: str,
        risk_score: float,
        max_profit: float | None = None,
    ) -> Dict[str, float | str | List[float]]:
        max_profit_value = float(max_profit) if max_profit is not None else self.default_max_profit
        if max_profit_value <= 0:
            max_profit_value = self.default_max_profit

        # Normalize inputs to 0-1 with safe bounds.
        profit_raw = max(float(expected_profit), 0.0)
        profit_norm = min(profit_raw / max_profit_value, 1.0)

        demand_norm = min(max(float(success_probability), 0.0), 1.0)

        competition_label = str(competition).strip().lower()
        if "high" in competition_label:
            competition_norm = 0.3
        elif "medium" in competition_label:
            competition_norm = 0.6
        else:
            competition_norm = 1.0

        risk_value = min(max(float(risk_score), 0.0), 1.0)
        risk_norm = 1.0 - risk_value

        vector = [profit_norm, demand_norm, competition_norm, risk_norm]
        weights = self.weights

        d_plus = 0.0
        d_minus = 0.0
        for weight, value in zip(weights, vector):
            d_plus += weight * (value - 1.0) ** 2
            d_minus += weight * (value - 0.0) ** 2

        d_plus = d_plus ** 0.5
        d_minus = d_minus ** 0.5

        denom = d_plus + d_minus
        decision_score = (d_minus / denom) if denom > 0 else 0.0
        decision_score = min(max(decision_score, 0.0), 1.0)

        if decision_score > 0.7:
            decision = "Strongly Recommended"
        elif decision_score > 0.5:
            decision = "Moderately Recommended"
        else:
            decision = "Not Recommended"

        return {
            "profit_norm": float(profit_norm),
            "demand_norm": float(demand_norm),
            "competition_norm": float(competition_norm),
            "risk_norm": float(risk_norm),
            "weights": list(weights),
            "D_plus": float(d_plus),
            "D_minus": float(d_minus),
            "decision_score": float(decision_score),
            "decision": decision,
        }
