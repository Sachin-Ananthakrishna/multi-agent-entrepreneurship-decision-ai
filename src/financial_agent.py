from __future__ import annotations

from typing import Dict


class FinancialAgent:
    """Compute cost structure, ROI, and payback from model outputs."""

    def __init__(self, fixed_cost_ratio: float = 0.4, variable_cost_ratio: float = 0.6) -> None:
        if not 0.0 < fixed_cost_ratio < 1.0:
            raise ValueError("fixed_cost_ratio must be between 0 and 1.")
        if not 0.0 < variable_cost_ratio < 1.0:
            raise ValueError("variable_cost_ratio must be between 0 and 1.")
        if abs((fixed_cost_ratio + variable_cost_ratio) - 1.0) > 1e-6:
            raise ValueError("fixed_cost_ratio and variable_cost_ratio must sum to 1.")

        self.fixed_cost_ratio = float(fixed_cost_ratio)
        self.variable_cost_ratio = float(variable_cost_ratio)

    def evaluate(
        self,
        *,
        predicted_revenue: float,
        expected_profit: float,
        investment: float,
    ) -> Dict[str, float]:
        revenue = float(predicted_revenue)
        profit = float(expected_profit)
        investment_value = float(investment)

        total_cost = revenue - profit
        fixed_cost = self.fixed_cost_ratio * total_cost
        variable_cost = self.variable_cost_ratio * total_cost

        roi = (profit / investment_value) * 100.0 if investment_value > 0 else 0.0
        annual_profit = profit * 12.0
        payback_period = investment_value / annual_profit if annual_profit > 0 else float("inf")

        return {
            "total_cost": float(total_cost),
            "fixed_cost": float(fixed_cost),
            "variable_cost": float(variable_cost),
            "roi": float(roi),
            "payback_period": float(payback_period),
        }
