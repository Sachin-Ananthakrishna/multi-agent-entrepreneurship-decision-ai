from __future__ import annotations

import math
from typing import Dict


class RAMDAAgent:
    """Compute the final RAMDA investment score."""

    def __init__(
        self,
        risk_lambda: float = 0.08,
        max_profit: float = 1_000_000,
        max_variance: float = 1_000_000_000,
    ) -> None:
        if risk_lambda < 0:
            raise ValueError("risk_lambda must be non-negative.")
        if max_profit <= 0:
            raise ValueError("max_profit must be positive.")
        if max_variance <= 0:
            raise ValueError("max_variance must be positive.")

        self.risk_lambda = float(risk_lambda)
        self.max_profit = float(max_profit)
        self.max_variance = float(max_variance)

    def evaluate(
        self,
        expected_profit: float,
        success_probability: float,
        decision_score: float,
        variance: float,
        risk_score: float | None = None,
        roi: float | None = None,
    ) -> Dict[str, float | str]:
        profit_value = max(float(expected_profit), 0.0)
        variance_value = max(float(variance), 0.0)

        profit_denom = math.log1p(self.max_profit) if self.max_profit > 0 else 1.0
        profit_norm = math.log1p(profit_value) / profit_denom if profit_denom > 0 else 0.0
        max_variance_denom = math.log1p(self.max_variance) if self.max_variance > 0 else 1.0
        var_norm = math.log1p(variance_value) / max_variance_denom if max_variance_denom > 0 else 0.0
        var_norm = min(max(var_norm, 0.0), 1.0)

        success_value = min(max(float(success_probability), 0.0), 1.0)
        decision_value = min(max(float(decision_score), 0.0), 1.0)

        roi_value = float(roi) if roi is not None else None
        hard_risk = risk_score is not None and float(risk_score) > 0.75
        quality_fail = (
            profit_value < 150_000
            or (roi_value is not None and roi_value < 15.0)
            or success_value < 0.6
            or decision_value < 0.55
            or hard_risk
        )

        numerator = profit_norm * success_value * decision_value
        denominator = 1.0 + self.risk_lambda * var_norm
        ramda_score = numerator / denominator if denominator > 0 else 0.0
        if decision_value < 0.5:
            ramda_score *= 0.8
        ramda_score = max(0.0, min(ramda_score, 1.0))

        if quality_fail:
            ramda_score = 0.0
            decision = "DO NOT INVEST"
            confidence = "Low"
        else:
            decision = "INVEST" if ramda_score > 0.25 else "DO NOT INVEST"
            if ramda_score > 0.5:
                confidence = "High"
            elif ramda_score >= 0.25:
                confidence = "Medium"
            else:
                confidence = "Low"

        if not quality_fail:
            if profit_value > 300_000 and decision_value < 0.4 and ramda_score < 0.1:
                ramda_score = 0.1
                if decision == "DO NOT INVEST":
                    decision = "INVEST"
                    confidence = "Medium"

        return {
            "expected_profit": float(profit_value),
            "profit_norm": float(profit_norm),
            "success_probability": float(success_value),
            "decision_score": float(decision_value),
            "variance": float(variance_value),
            "normalized_variance": float(var_norm),
            "lambda_used": float(self.risk_lambda),
            "ramda_score": float(ramda_score),
            "decision": decision,
            "confidence": confidence,
            "E_norm": float(profit_norm),
            "Var_norm": float(var_norm),
        }
