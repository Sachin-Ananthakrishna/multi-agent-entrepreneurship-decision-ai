from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


class MonteCarloSimulator:
    """Run Monte Carlo simulation for revenue, cost, and profit uncertainty.

    All monetary values are expected in INR.
    """

    def __init__(
        self,
        *,
        cost_ratio: float = 0.7,
        num_simulations: int = 1000,
        revenue_uncertainty: float = 0.1,
        cost_uncertainty: float = 0.1,
        random_state: Optional[int] = None,
        clip_negative: bool = True,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.cost_ratio = cost_ratio
        self.num_simulations = num_simulations
        self.revenue_uncertainty = revenue_uncertainty
        self.cost_uncertainty = cost_uncertainty
        self.random_state = random_state
        self.clip_negative = clip_negative
        self.logger = logger or logging.getLogger(__name__)

        self._validate_ratio("cost_ratio", self.cost_ratio)
        self._validate_ratio("revenue_uncertainty", self.revenue_uncertainty)
        self._validate_ratio("cost_uncertainty", self.cost_uncertainty)
        self._validate_positive("num_simulations", float(self.num_simulations))

    def simulate(
        self,
        predicted_revenue: float,
        *,
        cost_ratio: Optional[float] = None,
        num_simulations: Optional[int] = None,
        revenue_uncertainty: Optional[float] = None,
        cost_uncertainty: Optional[float] = None,
        competition: Optional[str] = None,
        return_distribution: bool = False,
    ) -> Dict[str, Any]:
        """Simulate profit outcomes from predicted revenue.

        Args:
            predicted_revenue: Mean revenue prediction in INR.
            cost_ratio: Optional override for cost ratio.
            num_simulations: Optional override for simulation count.
            revenue_uncertainty: Optional override for revenue sigma fraction.
            cost_uncertainty: Optional override for cost sigma fraction.
            competition: Optional competition level for deterministic uncertainty mapping.
            return_distribution: Include profit sample array in the output.
        """
        self._validate_positive("predicted_revenue", predicted_revenue)

        use_cost_ratio = self.cost_ratio if cost_ratio is None else float(cost_ratio)
        use_num_simulations = (
            self.num_simulations if num_simulations is None else int(num_simulations)
        )
        use_rev_uncertainty = (
            self.revenue_uncertainty
            if revenue_uncertainty is None
            else float(revenue_uncertainty)
        )
        use_cost_uncertainty = (
            self.cost_uncertainty
            if cost_uncertainty is None
            else float(cost_uncertainty)
        )

        if competition is not None:
            mapped_rev, mapped_cost, mapped_ratio = self._resolve_uncertainty(competition)
            if cost_ratio is None:
                use_cost_ratio = mapped_ratio
            if revenue_uncertainty is None:
                use_rev_uncertainty = mapped_rev
            if cost_uncertainty is None:
                use_cost_uncertainty = mapped_cost

        self._validate_ratio("cost_ratio", use_cost_ratio)
        self._validate_ratio("revenue_uncertainty", use_rev_uncertainty)
        self._validate_ratio("cost_uncertainty", use_cost_uncertainty)
        self._validate_positive("num_simulations", float(use_num_simulations))

        mu_revenue = predicted_revenue
        sigma_revenue = use_rev_uncertainty * mu_revenue
        sigma_revenue = max(sigma_revenue, 0.05 * mu_revenue)
        mu_cost = use_cost_ratio * mu_revenue
        sigma_cost = use_cost_uncertainty * mu_cost

        rng = np.random.default_rng(self.random_state)
        revenue_samples = rng.normal(mu_revenue, sigma_revenue, use_num_simulations)
        cost_samples = rng.normal(mu_cost, sigma_cost, use_num_simulations)

        if self.clip_negative:
            revenue_samples = np.clip(revenue_samples, a_min=0.0, a_max=None)
            cost_samples = np.clip(cost_samples, a_min=0.0, a_max=None)

        profit_samples = revenue_samples - cost_samples

        expected_profit = float(np.mean(profit_samples))
        variance = float(np.var(profit_samples, ddof=0))
        std_dev = float(np.std(profit_samples, ddof=0))
        profit_probability = float(np.mean(profit_samples > 0))
        normalized_variance = float(np.log1p(variance))
        std_denom = max(abs(expected_profit), 1e-6)
        normalized_std_dev = float(std_dev / std_denom)

        result: Dict[str, Any] = {
            "expected_profit": expected_profit,
            "variance": variance,
            "std_dev": std_dev,
            "profit_probability": profit_probability,
            "normalized_variance": normalized_variance,
            "normalized_std_dev": normalized_std_dev,
        }

        if return_distribution:
            result["profit_distribution"] = profit_samples
            result["revenue_distribution"] = revenue_samples
            result["cost_distribution"] = cost_samples

        self.logger.debug(
            "Monte Carlo simulation completed. Expected=%s Variance=%s Std=%s Prob=%s",
            expected_profit,
            variance,
            std_dev,
            profit_probability,
        )

        return result

    def plot_profit_distribution(
        self,
        profit_samples: np.ndarray,
        *,
        bins: int = 30,
        title: Optional[str] = None,
        output_path: Optional[Path | str] = None,
    ):
        """Plot a histogram for profit samples."""
        import matplotlib.pyplot as plt

        if profit_samples.size == 0:
            raise ValueError("profit_samples must contain at least one value.")

        figure, axis = plt.subplots(figsize=(10, 6))
        axis.hist(profit_samples, bins=bins, color="#1f7a8c", alpha=0.85)
        axis.set_xlabel("Profit (INR)")
        axis.set_ylabel("Frequency")
        axis.set_title(title or "Profit Distribution")
        axis.grid(alpha=0.2)
        plt.tight_layout()

        if output_path is not None:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_file, dpi=300)

        return figure

    @staticmethod
    def _validate_ratio(name: str, value: float) -> None:
        if not 0.0 < float(value) < 1.0:
            raise ValueError(f"{name} must be between 0 and 1 (exclusive).")

    @staticmethod
    def _validate_positive(name: str, value: float) -> None:
        if float(value) <= 0:
            raise ValueError(f"{name} must be positive.")

    @staticmethod
    def _resolve_uncertainty(competition: str) -> tuple[float, float, float]:
        label = str(competition).strip().lower()
        if "high" in label:
            return 0.20, 0.25, 0.80
        if "medium" in label:
            return 0.12, 0.17, 0.70
        return 0.08, 0.13, 0.65
