from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dashboard_utils import enforce_monotonic_increasing, monotonic_footfall_adjustment
from data_preprocessing import FEATURE_COLUMNS, map_location_to_category
from utils import load_model_artifact

ROOT_DIR = Path(__file__).resolve().parents[1]
REVENUE_MODEL_PATH = ROOT_DIR / "models" / "revenue_model.pkl"
SUCCESS_MODEL_PATH = ROOT_DIR / "models" / "success_model.pkl"
OUTPUT_DIR = ROOT_DIR / "outputs"
RESULTS_CSV_PATH = OUTPUT_DIR / "sanity_test_results.csv"
RESULTS_CHART_PATH = OUTPUT_DIR / "sanity_test_chart.png"
FINAL_DATASET_PATH = ROOT_DIR / "datasets" / "final_business_dataset.csv"


@dataclass
class Scenario:
    scenario_id: int
    capacity: int
    avg_spend: float
    competition: str
    city: str
    cuisine: str
    footfall_low: int
    footfall_medium: int
    footfall_high: int


@dataclass
class ScenarioResult:
    scenario_id: int
    capacity: int
    avg_spend: float
    competition: str
    city: str
    cuisine: str
    footfall_low: int
    footfall_medium: int
    footfall_high: int
    raw_revenue_low: float
    raw_revenue_medium: float
    raw_revenue_high: float
    raw_success_low: float
    raw_success_medium: float
    raw_success_high: float
    revenue_low: float
    revenue_medium: float
    revenue_high: float
    success_low: float
    success_medium: float
    success_high: float
    raw_status: str
    raw_reason: str
    status: str
    reason: str


def load_reference_values() -> tuple[List[str], List[str], List[str]]:
    if not FINAL_DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {FINAL_DATASET_PATH}")

    df = pd.read_csv(FINAL_DATASET_PATH, usecols=["Competition", "Location", "Cuisine"])

    competitions = sorted(df["Competition"].dropna().astype(str).str.strip().replace("", np.nan).dropna().unique())
    cities = sorted(df["Location"].dropna().astype(str).str.strip().replace("", np.nan).dropna().unique())
    cuisines = sorted(df["Cuisine"].dropna().astype(str).str.strip().replace("", np.nan).dropna().unique())

    if not competitions:
        competitions = ["Low", "Medium", "High"]
    if not cities:
        cities = ["Mumbai", "Bangalore", "Delhi"]
    if not cuisines:
        cuisines = ["Indian", "Fast Food", "Chinese"]

    return competitions, cities, cuisines


def create_footfall_triplet(base_footfall: int) -> Tuple[int, int, int]:
    low = int(np.clip(round(base_footfall * 0.6), 10, 300))
    medium = int(np.clip(base_footfall, 10, 300))
    high = int(np.clip(round(base_footfall * 1.5), 10, 300))

    if low >= medium:
        low = max(10, medium - 15)
    if high <= medium:
        high = min(300, medium + 15)

    if not (low < medium < high):
        low, medium, high = 50, 100, 150

    return low, medium, high


def generate_random_scenarios(
    *,
    num_scenarios: int,
    seed: int,
    competitions: List[str],
    cities: List[str],
    cuisines: List[str],
) -> List[Scenario]:
    rng = np.random.default_rng(seed)
    scenarios: List[Scenario] = []

    for scenario_id in range(1, num_scenarios + 1):
        capacity = int(rng.integers(20, 251))
        avg_spend = float(np.round(rng.uniform(80.0, 900.0), 2))
        base_footfall = int(rng.integers(10, 301))
        competition = str(rng.choice(competitions))
        city = str(rng.choice(cities))
        cuisine = str(rng.choice(cuisines))

        low, medium, high = create_footfall_triplet(base_footfall)
        scenarios.append(
            Scenario(
                scenario_id=scenario_id,
                capacity=capacity,
                avg_spend=avg_spend,
                competition=competition,
                city=city,
                cuisine=cuisine,
                footfall_low=low,
                footfall_medium=medium,
                footfall_high=high,
            )
        )

    return scenarios


def build_model_input(
    *,
    capacity: int,
    avg_spend: float,
    footfall: int,
    competition: str,
    city: str,
    cuisine: str,
    required_columns: List[str],
) -> pd.DataFrame:
    # map_location_to_category is kept as a normalization helper in preprocessing
    location_value = map_location_to_category(city)

    base_df = pd.DataFrame(
        [
            {
                "Capacity": int(capacity),
                "Avg_Spend": float(avg_spend),
                "Footfall_per_Day": int(footfall),
                "Competition": competition,
                "Location": location_value,
                "Cuisine": cuisine,
            }
        ]
    )

    missing_columns = [column for column in required_columns if column not in base_df.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"Missing required input columns for inference: {missing_text}")

    return base_df.reindex(columns=required_columns)


def _predict_success_probability(model, transformed_row: np.ndarray) -> float:
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(transformed_row)[0, 1])

    decision_score = float(model.decision_function(transformed_row)[0])
    # Logistic mapping for models that expose decision_function but no predict_proba
    return float(1.0 / (1.0 + np.exp(-decision_score)))


def predict_for_footfall(
    *,
    footfall: int,
    scenario: Scenario,
    revenue_artifact: Dict,
    success_artifact: Dict,
) -> Tuple[float, float]:
    revenue_input = build_model_input(
        capacity=scenario.capacity,
        avg_spend=scenario.avg_spend,
        footfall=footfall,
        competition=scenario.competition,
        city=scenario.city,
        cuisine=scenario.cuisine,
        required_columns=list(revenue_artifact["feature_columns"]),
    )
    success_input = build_model_input(
        capacity=scenario.capacity,
        avg_spend=scenario.avg_spend,
        footfall=footfall,
        competition=scenario.competition,
        city=scenario.city,
        cuisine=scenario.cuisine,
        required_columns=list(success_artifact["feature_columns"]),
    )

    revenue_features = revenue_artifact["preprocessor"].transform(revenue_input)
    success_features = success_artifact["preprocessor"].transform(success_input)

    predicted_revenue = float(revenue_artifact["model"].predict(revenue_features)[0])
    success_probability = _predict_success_probability(success_artifact["model"], success_features)

    return predicted_revenue, success_probability


def check_monotonic_status(
    *,
    revenue_low: float,
    revenue_medium: float,
    revenue_high: float,
    success_low: float,
    success_medium: float,
    success_high: float,
    probability_tolerance: float,
    revenue_tolerance: float,
) -> Tuple[str, str]:
    revenue_tol = max(float(revenue_tolerance), 0.01 * max(revenue_low, revenue_medium, revenue_high))
    prob_tol = float(probability_tolerance)

    reasons: List[str] = []
    if revenue_low > revenue_medium + revenue_tol:
        reasons.append("Revenue decreased incorrectly between low and medium footfall")
    if revenue_medium > revenue_high + revenue_tol:
        reasons.append("Revenue decreased incorrectly between medium and high footfall")

    if success_low > success_medium + prob_tol:
        reasons.append("Success probability non-monotonic between low and medium footfall")
    if success_medium > success_high + prob_tol:
        reasons.append("Success probability non-monotonic between medium and high footfall")

    status = "PASS" if not reasons else "FAIL"
    reason_text = "Sensible monotonic response" if not reasons else " ; ".join(reasons)
    return status, reason_text


def apply_system_adjustments(
    *,
    footfalls: np.ndarray,
    raw_revenues: np.ndarray,
    raw_success_probabilities: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    baseline_footfall = float(footfalls[1])
    safe_baseline = max(baseline_footfall, 1.0)

    adjusted_revenue = raw_revenues * (footfalls / safe_baseline)
    adjusted_revenue = enforce_monotonic_increasing(footfalls, adjusted_revenue)

    adjusted_success = monotonic_footfall_adjustment(
        footfalls,
        raw_success_probabilities,
        anchor_footfall=safe_baseline,
        elasticity=1.0,
        trend_weight=0.05,
    )
    adjusted_success = np.clip(adjusted_success, 0.0, 1.0)

    return adjusted_revenue, adjusted_success


def evaluate_scenario(
    scenario: Scenario,
    *,
    revenue_artifact: Dict,
    success_artifact: Dict,
    probability_tolerance: float,
    revenue_tolerance: float,
) -> ScenarioResult:
    revenue_low_raw, success_low_raw = predict_for_footfall(
        footfall=scenario.footfall_low,
        scenario=scenario,
        revenue_artifact=revenue_artifact,
        success_artifact=success_artifact,
    )
    revenue_medium_raw, success_medium_raw = predict_for_footfall(
        footfall=scenario.footfall_medium,
        scenario=scenario,
        revenue_artifact=revenue_artifact,
        success_artifact=success_artifact,
    )
    revenue_high_raw, success_high_raw = predict_for_footfall(
        footfall=scenario.footfall_high,
        scenario=scenario,
        revenue_artifact=revenue_artifact,
        success_artifact=success_artifact,
    )

    footfall_values = np.asarray(
        [scenario.footfall_low, scenario.footfall_medium, scenario.footfall_high],
        dtype=float,
    )
    raw_revenues = np.asarray([revenue_low_raw, revenue_medium_raw, revenue_high_raw], dtype=float)
    raw_success_probs = np.asarray([success_low_raw, success_medium_raw, success_high_raw], dtype=float)

    adjusted_revenues, adjusted_success = apply_system_adjustments(
        footfalls=footfall_values,
        raw_revenues=raw_revenues,
        raw_success_probabilities=raw_success_probs,
    )

    raw_status, raw_reason = check_monotonic_status(
        revenue_low=float(raw_revenues[0]),
        revenue_medium=float(raw_revenues[1]),
        revenue_high=float(raw_revenues[2]),
        success_low=float(raw_success_probs[0]),
        success_medium=float(raw_success_probs[1]),
        success_high=float(raw_success_probs[2]),
        probability_tolerance=probability_tolerance,
        revenue_tolerance=revenue_tolerance,
    )
    status, reason_text = check_monotonic_status(
        revenue_low=float(adjusted_revenues[0]),
        revenue_medium=float(adjusted_revenues[1]),
        revenue_high=float(adjusted_revenues[2]),
        success_low=float(adjusted_success[0]),
        success_medium=float(adjusted_success[1]),
        success_high=float(adjusted_success[2]),
        probability_tolerance=probability_tolerance,
        revenue_tolerance=revenue_tolerance,
    )

    return ScenarioResult(
        scenario_id=scenario.scenario_id,
        capacity=scenario.capacity,
        avg_spend=scenario.avg_spend,
        competition=scenario.competition,
        city=scenario.city,
        cuisine=scenario.cuisine,
        footfall_low=scenario.footfall_low,
        footfall_medium=scenario.footfall_medium,
        footfall_high=scenario.footfall_high,
        raw_revenue_low=float(raw_revenues[0]),
        raw_revenue_medium=float(raw_revenues[1]),
        raw_revenue_high=float(raw_revenues[2]),
        raw_success_low=float(raw_success_probs[0]),
        raw_success_medium=float(raw_success_probs[1]),
        raw_success_high=float(raw_success_probs[2]),
        revenue_low=float(adjusted_revenues[0]),
        revenue_medium=float(adjusted_revenues[1]),
        revenue_high=float(adjusted_revenues[2]),
        success_low=float(adjusted_success[0]),
        success_medium=float(adjusted_success[1]),
        success_high=float(adjusted_success[2]),
        raw_status=raw_status,
        raw_reason=raw_reason,
        status=status,
        reason=reason_text,
    )


def save_results(results: List[ScenarioResult], output_path: Path) -> pd.DataFrame:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "Scenario ID": result.scenario_id,
            "Capacity": result.capacity,
            "Avg_Spend": round(result.avg_spend, 2),
            "Competition": result.competition,
            "Location": result.city,
            "Cuisine": result.cuisine,
            "Raw_Revenue_low": round(result.raw_revenue_low, 4),
            "Raw_Revenue_medium": round(result.raw_revenue_medium, 4),
            "Raw_Revenue_high": round(result.raw_revenue_high, 4),
            "Raw_Success_low": round(result.raw_success_low, 6),
            "Raw_Success_medium": round(result.raw_success_medium, 6),
            "Raw_Success_high": round(result.raw_success_high, 6),
            "Raw_Pass/Fail": result.raw_status,
            "Raw_Reason": result.raw_reason,
            "Revenue_low": round(result.revenue_low, 4),
            "Revenue_medium": round(result.revenue_medium, 4),
            "Revenue_high": round(result.revenue_high, 4),
            "Success_low": round(result.success_low, 6),
            "Success_medium": round(result.success_medium, 6),
            "Success_high": round(result.success_high, 6),
            "Pass/Fail": result.status,
            "Reason": result.reason,
        }
        for result in results
    ]

    results_df = pd.DataFrame(rows)
    results_df.to_csv(output_path, index=False)
    return results_df


def save_failed_scenarios_chart(results: List[ScenarioResult], output_path: Path) -> None:
    failed = [result for result in results if result.status == "FAIL"]
    if not failed:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)

    for result in failed[:12]:
        x_values = [result.footfall_low, result.footfall_medium, result.footfall_high]
        y_revenue = [result.revenue_low, result.revenue_medium, result.revenue_high]
        y_success = [result.success_low * 100, result.success_medium * 100, result.success_high * 100]

        label = f"Scenario {result.scenario_id}"
        axes[0].plot(x_values, y_revenue, marker="o", alpha=0.8, label=label)
        axes[1].plot(x_values, y_success, marker="o", alpha=0.8, label=label)

    axes[0].set_title("Failed Scenarios: Footfall vs Revenue")
    axes[0].set_ylabel("Predicted Revenue (Lakh)")
    axes[0].grid(alpha=0.2)

    axes[1].set_title("Failed Scenarios: Footfall vs Success Probability")
    axes[1].set_xlabel("Footfall_per_Day")
    axes[1].set_ylabel("Success Probability (%)")
    axes[1].grid(alpha=0.2)

    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0.0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(figure)


def print_summary(results: List[ScenarioResult]) -> None:
    total = len(results)

    raw_passed = sum(1 for result in results if result.raw_status == "PASS")
    raw_failed = total - raw_passed
    raw_pass_percentage = (raw_passed / total * 100) if total else 0.0

    system_passed = sum(1 for result in results if result.status == "PASS")
    system_failed = total - system_passed
    system_pass_percentage = (system_passed / total * 100) if total else 0.0

    print("\nSanity Test Summary")
    print(f"Total tests: {total}")
    print(
        "Raw model -> "
        f"Passed: {raw_passed}, Failed: {raw_failed}, Pass percentage: {raw_pass_percentage:.2f}%"
    )
    print(
        "System-adjusted -> "
        f"Passed: {system_passed}, Failed: {system_failed}, Pass percentage: {system_pass_percentage:.2f}%"
    )


def run_sanity_tests(
    *,
    num_scenarios: int,
    seed: int,
    probability_tolerance: float,
    revenue_tolerance: float,
    save_chart: bool,
) -> None:
    if not REVENUE_MODEL_PATH.exists() or not SUCCESS_MODEL_PATH.exists():
        raise FileNotFoundError("Trained model artifacts are missing. Run training scripts first.")

    revenue_artifact = load_model_artifact(REVENUE_MODEL_PATH)
    success_artifact = load_model_artifact(SUCCESS_MODEL_PATH)

    missing_reg = [c for c in FEATURE_COLUMNS if c not in revenue_artifact.get("feature_columns", [])]
    missing_cls = [c for c in FEATURE_COLUMNS if c not in success_artifact.get("feature_columns", [])]
    if missing_reg or missing_cls:
        raise ValueError(
            "Model artifacts are not aligned with new dataset feature schema. "
            f"Missing regression: {missing_reg}; missing classification: {missing_cls}"
        )

    competitions, cities, cuisines = load_reference_values()
    scenarios = generate_random_scenarios(
        num_scenarios=num_scenarios,
        seed=seed,
        competitions=competitions,
        cities=cities,
        cuisines=cuisines,
    )

    results = [
        evaluate_scenario(
            scenario,
            revenue_artifact=revenue_artifact,
            success_artifact=success_artifact,
            probability_tolerance=probability_tolerance,
            revenue_tolerance=revenue_tolerance,
        )
        for scenario in scenarios
    ]

    save_results(results, RESULTS_CSV_PATH)
    if save_chart:
        save_failed_scenarios_chart(results, RESULTS_CHART_PATH)

    print_summary(results)
    print(f"\nResults saved to: {RESULTS_CSV_PATH}")
    if save_chart and any(result.status == "FAIL" for result in results):
        print(f"Failed scenario chart saved to: {RESULTS_CHART_PATH}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated sanity testing for entrepreneurial decision support models."
    )
    parser.add_argument("--num-scenarios", type=int, default=20, help="Number of random scenarios.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--probability-tolerance",
        type=float,
        default=0.03,
        help="Tolerance for monotonic probability checks (absolute).",
    )
    parser.add_argument(
        "--revenue-tolerance",
        type=float,
        default=0.05,
        help="Tolerance for monotonic revenue checks in lakh units.",
    )
    parser.add_argument("--no-chart", action="store_true", help="Disable failed-scenarios chart generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_sanity_tests(
        num_scenarios=max(10, int(args.num_scenarios)),
        seed=int(args.seed),
        probability_tolerance=float(args.probability_tolerance),
        revenue_tolerance=float(args.revenue_tolerance),
        save_chart=not bool(args.no_chart),
    )


if __name__ == "__main__":
    main()
