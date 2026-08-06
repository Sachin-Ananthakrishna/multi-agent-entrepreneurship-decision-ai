"""Regression test verifying the refactored PredictionAgent is behaviorally identical
to the pre-refactor prediction pipeline that lived inside app.py.

The baseline pipeline is reproduced here exactly as it existed in ``app.py`` before
the refactor (commit 326f00f, branch main). No value is changed.

Usage:
    python tests/test_prediction_refactor.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Ensure project root is on sys.path.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    FEATURE_COLUMNS,
    REVENUE_MODEL_PATH,
    SUCCESS_MODEL_PATH,
)
from src.dashboard_utils import (
    classification_forest_vote_probability_vector,
    classification_forest_vote_summary,
    interpolate_curve_value,
    monotonic_footfall_adjustment,
    to_dense_array,
)
from src.data_preprocessing import add_engineered_features, map_location_to_category
from src.prediction_agent import PredictionAgent
from src.utils import load_model_artifact

# =============================================================================
# Baseline (pre-refactor) pipeline — replicated verbatim from app.py @ main (326f00f)
# =============================================================================


def baseline_get_success_probability(model, transformed_features: np.ndarray) -> float:
    """Baseline: compute success probability from a classification model."""
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(transformed_features)[0, 1])

    decision_score = float(model.decision_function(transformed_features)[0])
    return float(1.0 / (1.0 + np.exp(-decision_score)))


def baseline_get_success_probability_vector(
    model,
    transformed_features: np.ndarray,
) -> np.ndarray:
    """Baseline: compute success-vote probability vector from a classification model."""
    if hasattr(model, "estimators_"):
        return classification_forest_vote_probability_vector(model, transformed_features)

    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(transformed_features)[:, 1], dtype=float)

    decision_scores = np.asarray(model.decision_function(transformed_features), dtype=float)
    return 1.0 / (1.0 + np.exp(-decision_scores))


def baseline_get_vote_summary(model, transformed_features: np.ndarray) -> Dict[str, float]:
    """Baseline: return forest vote summary."""
    if hasattr(model, "estimators_"):
        return classification_forest_vote_summary(model, transformed_features)

    probability = baseline_get_success_probability(model, transformed_features)
    return {
        "total_trees": 0,
        "success_votes": float(probability),
        "failure_votes": float(1.0 - probability),
        "success_probability": float(probability),
    }


def baseline_build_input_row(
    *,
    seating_capacity: int,
    average_meal_price: float,
    expected_footfall: int,
    city: str,
    cuisine: str,
    competition: str = "Medium",
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Baseline: build model and display DataFrames."""
    location_category = map_location_to_category(city)

    model_row = {
        "Capacity": seating_capacity,
        "Avg_Spend": average_meal_price,
        "Footfall_per_Day": expected_footfall,
        "Competition": competition,
        "Location": location_category,
        "Cuisine": cuisine,
    }
    model_input_df = pd.DataFrame([model_row])
    model_input_df = add_engineered_features(model_input_df)
    model_input_df = model_input_df.reindex(columns=FEATURE_COLUMNS)

    display_row = {
        "Capacity": seating_capacity,
        "Avg Meal Price / Average Spend": average_meal_price,
        "Footfall per day": expected_footfall,
        "Competition": competition,
        "Actual Location / City": city,
        "Mapped Location": location_category,
        "Cuisine Type": cuisine,
    }
    display_df = pd.DataFrame([display_row])

    return model_input_df, display_df, location_category


def baseline_align_input_to_artifact_feature_order(
    input_df: pd.DataFrame,
    artifact: Dict,
    *,
    model_name: str,
) -> Tuple[pd.DataFrame, bool, List[str], List[str]]:
    """Baseline: align inference input to training feature order."""
    trained_feature_order = list(artifact.get("feature_columns", FEATURE_COLUMNS))
    inference_feature_order = input_df.columns.tolist()

    missing_features = [name for name in trained_feature_order if name not in input_df.columns]
    if missing_features:
        missing_text = ", ".join(missing_features)
        raise ValueError(f"{model_name} inference input is missing features: {missing_text}")

    aligned_input_df = input_df.reindex(columns=trained_feature_order)
    order_matches = inference_feature_order == trained_feature_order
    return aligned_input_df, order_matches, trained_feature_order, inference_feature_order


def baseline_generate_footfall_sensitivity_df(
    *,
    seating_capacity: int,
    average_meal_price: float,
    city: str,
    cuisine: str,
    selected_footfall: int,
    competition: str,
    revenue_artifact: Dict,
    success_artifact: Dict,
) -> pd.DataFrame:
    """Baseline: evaluate model response across a fixed footfall range."""
    location_category = map_location_to_category(city)

    footfall_grid = np.arange(20, 201, 10, dtype=int)
    if selected_footfall not in footfall_grid:
        footfall_grid = np.sort(np.unique(np.append(footfall_grid, selected_footfall)))

    sensitivity_rows = [
        {
            "Capacity": seating_capacity,
            "Avg_Spend": average_meal_price,
            "Footfall_per_Day": int(footfall),
            "Competition": competition,
            "Location": location_category,
            "Cuisine": cuisine,
        }
        for footfall in footfall_grid
    ]

    base_df = pd.DataFrame(sensitivity_rows)
    base_df = add_engineered_features(base_df)

    revenue_input_df = base_df.reindex(
        columns=list(revenue_artifact.get("feature_columns", FEATURE_COLUMNS))
    )
    success_input_df = base_df.reindex(
        columns=list(success_artifact.get("feature_columns", FEATURE_COLUMNS))
    )

    revenue_transformed = to_dense_array(
        revenue_artifact["preprocessor"].transform(revenue_input_df)
    )
    success_transformed = to_dense_array(
        success_artifact["preprocessor"].transform(success_input_df)
    )

    revenue_raw = np.asarray(
        revenue_artifact["model"].predict(revenue_transformed),
        dtype=float,
    )
    success_vote_raw = baseline_get_success_probability_vector(
        success_artifact["model"], success_transformed
    )

    revenue_smoothed = monotonic_footfall_adjustment(
        footfall_grid,
        revenue_raw,
        anchor_footfall=100.0,
        elasticity=0.9,
        trend_weight=0.75,
    )
    success_smoothed = monotonic_footfall_adjustment(
        footfall_grid,
        success_vote_raw,
        anchor_footfall=100.0,
        elasticity=1.0,
        trend_weight=0.05,
    )
    success_smoothed = np.clip(success_smoothed, 0.0, 1.0)

    return pd.DataFrame(
        {
            "Footfall_per_Day": footfall_grid,
            "Revenue (Raw)": revenue_raw,
            "Revenue (Smoothed)": revenue_smoothed,
            "Success Probability (Raw)": success_vote_raw,
            "Success Probability (Smoothed)": success_smoothed,
        }
    )


def baseline_predict(
    *,
    seating_capacity: int,
    average_meal_price: float,
    expected_footfall: int,
    city: str,
    cuisine: str,
    competition: str,
) -> Dict[str, object]:
    """Run the complete pre-refactor prediction pipeline (verbatim from app.py)."""
    revenue_artifact = load_model_artifact(REVENUE_MODEL_PATH)
    success_artifact = load_model_artifact(SUCCESS_MODEL_PATH)

    # 1. Input row.
    input_df, _, mapped_category = baseline_build_input_row(
        seating_capacity=seating_capacity,
        average_meal_price=average_meal_price,
        expected_footfall=expected_footfall,
        city=city,
        cuisine=cuisine,
        competition=competition,
    )

    # 2. Align + transform.
    aligned_revenue_input, _, _, _ = baseline_align_input_to_artifact_feature_order(
        input_df,
        revenue_artifact,
        model_name="Revenue model",
    )
    aligned_success_input, _, _, _ = baseline_align_input_to_artifact_feature_order(
        input_df,
        success_artifact,
        model_name="Success model",
    )

    revenue_features = to_dense_array(
        revenue_artifact["preprocessor"].transform(aligned_revenue_input)
    )
    success_features = to_dense_array(
        success_artifact["preprocessor"].transform(aligned_success_input)
    )

    # 3. Raw predictions.
    raw_predicted_revenue = float(revenue_artifact["model"].predict(revenue_features)[0])
    model_success_probability = baseline_get_success_probability(
        success_artifact["model"], success_features
    )
    vote_summary = baseline_get_vote_summary(success_artifact["model"], success_features)
    raw_success_vote_probability = float(vote_summary["success_probability"])

    # 4. Sensitivity curve.
    sensitivity_df = baseline_generate_footfall_sensitivity_df(
        seating_capacity=seating_capacity,
        average_meal_price=average_meal_price,
        city=city,
        cuisine=cuisine,
        selected_footfall=expected_footfall,
        competition=competition,
        revenue_artifact=revenue_artifact,
        success_artifact=success_artifact,
    )

    # 5. Interpolation.
    predicted_revenue = interpolate_curve_value(
        sensitivity_df["Footfall_per_Day"],
        sensitivity_df["Revenue (Smoothed)"],
        float(expected_footfall),
    )
    success_probability = interpolate_curve_value(
        sensitivity_df["Footfall_per_Day"],
        sensitivity_df["Success Probability (Smoothed)"],
        float(expected_footfall),
    )
    predicted_revenue_in_inr = predicted_revenue * 100000.0

    return {
        "raw_predicted_revenue": raw_predicted_revenue,
        "model_success_probability": model_success_probability,
        "vote_summary": vote_summary,
        "raw_success_vote_probability": raw_success_vote_probability,
        "sensitivity_df": sensitivity_df,
        "predicted_revenue": predicted_revenue,
        "success_probability": success_probability,
        "predicted_revenue_in_inr": predicted_revenue_in_inr,
        "location_category": mapped_category,
    }


# =============================================================================
# Test Scenarios
# =============================================================================

SCENARIOS: List[Dict[str, object]] = [
    {
        "seating_capacity": 50,
        "average_meal_price": 250.0,
        "expected_footfall": 100,
        "city": "Mumbai",
        "cuisine": "Indian",
        "competition": "Medium",
    },
    {
        "seating_capacity": 120,
        "average_meal_price": 380.0,
        "expected_footfall": 160,
        "city": "Bangalore",
        "cuisine": "Fine Dining",
        "competition": "Low",
    },
    {
        "seating_capacity": 100,
        "average_meal_price": 180.0,
        "expected_footfall": 50,
        "city": "Delhi",
        "cuisine": "Cafe",
        "competition": "High",
    },
    {
        "seating_capacity": 30,
        "average_meal_price": 80.0,
        "expected_footfall": 40,
        "city": "Kolkata",
        "cuisine": "Fast Food",
        "competition": "High",
    },
    {
        "seating_capacity": 150,
        "average_meal_price": 600.0,
        "expected_footfall": 250,
        "city": "Chennai",
        "cuisine": "North Indian",
        "competition": "Low",
    },
    {
        "seating_capacity": 60,
        "average_meal_price": 300.0,
        "expected_footfall": 75,
        "city": "Pune",
        "cuisine": "South Indian",
        "competition": "Medium",
    },
]

TOLERANCE = 1e-6
SENSITIVITY_COLUMNS = [
    "Footfall_per_Day",
    "Revenue (Raw)",
    "Revenue (Smoothed)",
    "Success Probability (Raw)",
    "Success Probability (Smoothed)",
]


def compare_results(
    baseline: Dict[str, object],
    refactored: Dict[str, object],
    scenario: Dict[str, object],
) -> List[str]:
    """Compare baseline vs refactored outputs; return list of failure reasons."""
    failures: List[str] = []
    label = f"Scenario({scenario['city']}, cap={scenario['seating_capacity']}, spend={scenario['average_meal_price']}, footfall={scenario['expected_footfall']}, comp={scenario['competition']})"

    scalar_keys = [
        "raw_predicted_revenue",
        "model_success_probability",
        "raw_success_vote_probability",
        "predicted_revenue",
        "success_probability",
        "predicted_revenue_in_inr",
    ]
    for key in scalar_keys:
        baseline_value = float(baseline[key])
        refactored_value = float(refactored[key])
        if abs(baseline_value - refactored_value) > TOLERANCE:
            failures.append(
                f"{label} | {key}: baseline={baseline_value!r}, refactored={refactored_value!r}"
            )

    # Vote summary comparison.
    baseline_votes = baseline["vote_summary"]
    refactored_votes = refactored["vote_summary"]
    for key in ["total_trees", "success_votes", "failure_votes", "success_probability"]:
        bv = baseline_votes[key]
        rv = refactored_votes[key]
        if abs(float(bv) - float(rv)) > TOLERANCE:
            failures.append(
                f"{label} | vote_summary[{key}]: baseline={bv!r}, refactored={rv!r}"
            )

    # Sensitivity DataFrame comparison.
    baseline_df = baseline["sensitivity_df"]
    refactored_df = refactored["sensitivity_df"]
    if list(baseline_df.columns) != list(refactored_df.columns):
        failures.append(f"{label} | sensitivity columns differ: {list(baseline_df.columns)} vs {list(refactored_df.columns)}")
    if len(baseline_df) != len(refactored_df):
        failures.append(f"{label} | sensitivity length differs: {len(baseline_df)} vs {len(refactored_df)}")
    else:
        for column in SENSITIVITY_COLUMNS:
            baseline_vals = baseline_df[column].to_numpy(dtype=float)
            refactored_vals = refactored_df[column].to_numpy(dtype=float)
            max_diff = float(np.max(np.abs(baseline_vals - refactored_vals))) if len(baseline_vals) else 0.0
            if max_diff > TOLERANCE:
                failures.append(
                    f"{label} | sensitivity[{column}]: max_diff={max_diff!r} > {TOLERANCE}"
                )

    # Location category.
    if baseline["location_category"] != refactored.get("location_category"):
        failures.append(
            f"{label} | location_category: baseline={baseline['location_category']!r}, refactored={refactored.get('location_category')!r}"
        )

    return failures


def main() -> int:
    """Run regression comparisons and print PASS/FAIL per scenario."""
    print("Loading refactored PredictionAgent...")
    agent = PredictionAgent(load_on_init=True)
    print("Models loaded OK.\n")

    all_failures: List[str] = []

    for scenario in SCENARIOS:
        print(f"Running scenario: {scenario['city']}, cap={scenario['seating_capacity']}, "
              f"footfall={scenario['expected_footfall']}, competition={scenario['competition']}")

        baseline_result = baseline_predict(
            seating_capacity=scenario["seating_capacity"],
            average_meal_price=scenario["average_meal_price"],
            expected_footfall=scenario["expected_footfall"],
            city=scenario["city"],
            cuisine=scenario["cuisine"],
            competition=scenario["competition"],
        )

        refactored_result = agent.predict(
            seating_capacity=scenario["seating_capacity"],
            average_meal_price=scenario["average_meal_price"],
            expected_footfall=scenario["expected_footfall"],
            city=scenario["city"],
            cuisine=scenario["cuisine"],
            competition=scenario["competition"],
        )

        failures = compare_results(baseline_result, refactored_result, scenario)
        if failures:
            print("  FAIL")
            for failure in failures:
                print(f"    - {failure}")
                all_failures.append(failure)
        else:
            print("  PASS")

    print()
    if all_failures:
        print(f"TOTAL: {len(SCENARIOS)} scenarios, {len(SCENARIOS) - len(set(all_failures))} PASS, "
              f"{len(set(all_failures))} FAIL")
        return 1

    print(f"TOTAL: {len(SCENARIOS)} scenarios, ALL PASS (within tolerance {TOLERANCE})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())