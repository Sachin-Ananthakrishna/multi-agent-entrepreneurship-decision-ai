from __future__ import annotations

from typing import Dict


class RiskAgent:
    """Compute financial, market, and operational risk from model outputs."""

    def __init__(
        self,
        *,
        financial_weight: float = 0.4,
        market_weight: float = 0.35,
        operational_weight: float = 0.25,
    ) -> None:
        total = financial_weight + market_weight + operational_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError("Risk weights must sum to 1.")

        self.financial_weight = float(financial_weight)
        self.market_weight = float(market_weight)
        self.operational_weight = float(operational_weight)

    def assess(
        self,
        *,
        std_dev: float,
        expected_profit: float,
        roi: float,
        competition: str,
        capacity: int,
        footfall: int,
    ) -> Dict[str, float | str]:
        _ = roi
        profit = float(expected_profit)
        deviation = float(std_dev)

        if profit <= 0:
            financial_risk = 1.0
        else:
            financial_risk = min(deviation / profit, 1.0)

        competition_label = str(competition).strip().lower()
        if "high" in competition_label:
            market_risk = 1.0
        elif "medium" in competition_label:
            market_risk = 0.6
        else:
            market_risk = 0.3

        capacity_value = max(int(capacity), 1)
        utilization = float(footfall) / float(capacity_value)
        if utilization < 0.5:
            operational_risk = 0.8
        elif utilization < 0.8:
            operational_risk = 0.5
        else:
            operational_risk = 0.3

        risk_score = (
            self.financial_weight * financial_risk
            + self.market_weight * market_risk
            + self.operational_weight * operational_risk
        )

        if risk_score < 0.4:
            risk_level = "Low Risk"
        elif risk_score < 0.7:
            risk_level = "Medium Risk"
        else:
            risk_level = "High Risk"

        return {
            "financial_risk": float(financial_risk),
            "market_risk": float(market_risk),
            "operational_risk": float(operational_risk),
            "risk_score": float(risk_score),
            "risk_level": risk_level,
        }
