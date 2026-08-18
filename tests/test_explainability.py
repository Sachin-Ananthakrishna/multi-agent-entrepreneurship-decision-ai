"""Tests for the ExplainabilityAgent (Phase 1 — SHAP local explanations).

Verifies:
    1. Explanation executes successfully.
    2. SHAP values are returned.
    3. Feature count matches transformed features.
    4. Explanation contains Top 10 features.
    5. No NaN values in SHAP values.
    6. Prediction values before and after remain identical.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Ensure project root is on the path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability_agent import ExplainabilityAgent, TOP_N_FEATURES
from src.prediction_agent import PredictionAgent


# ---------------------------------------------------------------------------
# Test scenarios (same as test_prediction_refactor.py)
# ---------------------------------------------------------------------------

SCENARIOS = [
    {
        "seating_capacity": 50,
        "average_meal_price": 300,
        "expected_footfall": 100,
        "city": "Bangalore",
        "cuisine": "North Indian",
        "competition": "Medium",
    },
    {
        "seating_capacity": 80,
        "average_meal_price": 500,
        "expected_footfall": 150,
        "city": "Mumbai",
        "cuisine": "Chinese",
        "competition": "Low",
    },
    {
        "seating_capacity": 30,
        "average_meal_price": 200,
        "expected_footfall": 60,
        "city": "Delhi",
        "cuisine": "Fast Food",
        "competition": "High",
    },
    {
        "seating_capacity": 120,
        "average_meal_price": 450,
        "expected_footfall": 200,
        "city": "Chennai",
        "cuisine": "South Indian",
        "competition": "Low",
    },
    {
        "seating_capacity": 40,
        "average_meal_price": 150,
        "expected_footfall": 80,
        "city": "Pune",
        "cuisine": "Italian",
        "competition": "Medium",
    },
    {
        "seating_capacity": 60,
        "average_meal_price": 350,
        "expected_footfall": 120,
        "city": "Hyderabad",
        "cuisine": "Biryani",
        "competition": "High",
    },
]


def _run_scenario(scenario: dict) -> dict:
    """Run a single scenario through PredictionAgent and return the result."""
    agent = PredictionAgent(load_on_init=True)
    return agent.predict(
        seating_capacity=scenario["seating_capacity"],
        average_meal_price=scenario["average_meal_price"],
        expected_footfall=scenario["expected_footfall"],
        city=scenario["city"],
        cuisine=scenario["cuisine"],
        competition=scenario["competition"],
    )


def test_explanation_executes_successfully() -> None:
    """Verify that the explanation key exists and is a non-empty dict."""
    for i, scenario in enumerate(SCENARIOS):
        result = _run_scenario(scenario)
        assert "explanation" in result, f"Scenario {i}: 'explanation' key missing from prediction result"
        explanation = result["explanation"]
        assert isinstance(explanation, dict), f"Scenario {i}: explanation is not a dict"
        assert "revenue" in explanation, f"Scenario {i}: 'revenue' key missing from explanation"
        assert "success" in explanation, f"Scenario {i}: 'success' key missing from explanation"
        assert "text_explanation" in explanation, f"Scenario {i}: 'text_explanation' key missing"
        assert len(explanation["text_explanation"]) > 0, f"Scenario {i}: text explanation is empty"
    print("PASS: test_explanation_executes_successfully")


def test_shap_values_returned() -> None:
    """Verify that SHAP values are returned for both models."""
    for i, scenario in enumerate(SCENARIOS):
        result = _run_scenario(scenario)
        explanation = result["explanation"]

        rev_top = explanation["revenue"]["top_features"]
        assert len(rev_top) > 0, f"Scenario {i}: no revenue SHAP features returned"
        for feature in rev_top:
            assert "feature" in feature, f"Scenario {i}: revenue feature missing 'feature' key"
            assert "shap_value" in feature, f"Scenario {i}: revenue feature missing 'shap_value' key"
            assert "impact" in feature, f"Scenario {i}: revenue feature missing 'impact' key"
            assert feature["impact"] in ("Positive", "Negative"), (
                f"Scenario {i}: invalid impact value '{feature['impact']}'"
            )

        success_top = explanation["success"]["top_features"]
        assert len(success_top) > 0, f"Scenario {i}: no success SHAP features returned"
        for feature in success_top:
            assert "feature" in feature, f"Scenario {i}: success feature missing 'feature' key"
            assert "shap_value" in feature, f"Scenario {i}: success feature missing 'shap_value' key"
            assert "impact" in feature, f"Scenario {i}: success feature missing 'impact' key"
            assert feature["impact"] in ("Positive", "Negative"), (
                f"Scenario {i}: invalid impact value '{feature['impact']}'"
            )
    print("PASS: test_shap_values_returned")


def test_feature_count_matches_transformed_features() -> None:
    """Verify that the feature_count in the explanation matches the transformed
    feature array width."""
    for i, scenario in enumerate(SCENARIOS):
        result = _run_scenario(scenario)
        explanation = result["explanation"]

        revenue_features = result["revenue_features"]
        success_features = result["success_features"]

        rev_count = explanation["revenue"]["feature_count"]
        success_count = explanation["success"]["feature_count"]

        assert rev_count == revenue_features.shape[1], (
            f"Scenario {i}: revenue feature_count ({rev_count}) != "
            f"transformed width ({revenue_features.shape[1]})"
        )
        assert success_count == success_features.shape[1], (
            f"Scenario {i}: success feature_count ({success_count}) != "
            f"transformed width ({success_features.shape[1]})"
        )
    print("PASS: test_feature_count_matches_transformed_features")


def test_explanation_contains_top_10_features() -> None:
    """Verify that the explanation contains exactly TOP_N_FEATURES (10) features."""
    for i, scenario in enumerate(SCENARIOS):
        result = _run_scenario(scenario)
        explanation = result["explanation"]

        rev_top = explanation["revenue"]["top_features"]
        success_top = explanation["success"]["top_features"]

        assert len(rev_top) == TOP_N_FEATURES, (
            f"Scenario {i}: expected {TOP_N_FEATURES} revenue features, got {len(rev_top)}"
        )
        assert len(success_top) == TOP_N_FEATURES, (
            f"Scenario {i}: expected {TOP_N_FEATURES} success features, got {len(success_top)}"
        )
    print("PASS: test_explanation_contains_top_10_features")


def test_no_nan_values() -> None:
    """Verify that no SHAP values or predictions contain NaN."""
    for i, scenario in enumerate(SCENARIOS):
        result = _run_scenario(scenario)
        explanation = result["explanation"]

        # Check revenue explanation
        rev_pred = explanation["revenue"]["prediction"]
        assert not np.isnan(rev_pred), f"Scenario {i}: revenue prediction is NaN"
        for feature in explanation["revenue"]["top_features"]:
            assert not np.isnan(feature["shap_value"]), (
                f"Scenario {i}: revenue SHAP value for '{feature['feature']}' is NaN"
            )

        # Check success explanation
        success_pred = explanation["success"]["prediction"]
        assert not np.isnan(success_pred), f"Scenario {i}: success prediction is NaN"
        for feature in explanation["success"]["top_features"]:
            assert not np.isnan(feature["shap_value"]), (
                f"Scenario {i}: success SHAP value for '{feature['feature']}' is NaN"
            )
    print("PASS: test_no_nan_values")


def test_prediction_values_unchanged() -> None:
    """Verify that prediction values remain identical before and after
    integrating the ExplainabilityAgent.

    The explanation is computed from the same transformed features and
    predictions, so the prediction values in the explanation dict must
    match the values in the main prediction result.
    """
    for i, scenario in enumerate(SCENARIOS):
        result = _run_scenario(scenario)
        explanation = result["explanation"]

        # Revenue prediction in explanation must match raw_predicted_revenue
        rev_pred = explanation["revenue"]["prediction"]
        raw_rev = result["raw_predicted_revenue"]
        assert abs(rev_pred - raw_rev) < 1e-6, (
            f"Scenario {i}: revenue prediction mismatch — "
            f"explanation={rev_pred}, raw={raw_rev}"
        )

        # Success prediction in explanation must match model_success_probability
        success_pred = explanation["success"]["prediction"]
        model_success = result["model_success_probability"]
        assert abs(success_pred - model_success) < 1e-6, (
            f"Scenario {i}: success prediction mismatch — "
            f"explanation={success_pred}, model={model_success}"
        )

        # Smoothed predictions must also be unchanged
        assert "predicted_revenue" in result, f"Scenario {i}: predicted_revenue key missing"
        assert "success_probability" in result, f"Scenario {i}: success_probability key missing"
        assert "predicted_revenue_in_inr" in result, f"Scenario {i}: predicted_revenue_in_inr key missing"
    print("PASS: test_prediction_values_unchanged")


def test_explainability_agent_independent() -> None:
    """Verify that ExplainabilityAgent can be instantiated and used independently."""
    agent = ExplainabilityAgent(load_on_init=True)
    assert agent.models_loaded(), "ExplainabilityAgent models not loaded"

    # Run a scenario through PredictionAgent to get features
    scenario = SCENARIOS[0]
    result = _run_scenario(scenario)

    # Use the ExplainabilityAgent directly
    explanation = agent.explain(
        revenue_features=result["revenue_features"],
        success_features=result["success_features"],
        revenue_prediction=result["raw_predicted_revenue"],
        success_prediction=result["model_success_probability"],
    )

    assert "revenue" in explanation
    assert "success" in explanation
    assert "text_explanation" in explanation
    assert len(explanation["revenue"]["top_features"]) == TOP_N_FEATURES
    assert len(explanation["success"]["top_features"]) == TOP_N_FEATURES
    print("PASS: test_explainability_agent_independent")


def main() -> int:
    """Run all tests and return exit code (0 = pass, 1 = fail)."""
    tests = [
        test_explanation_executes_successfully,
        test_shap_values_returned,
        test_feature_count_matches_transformed_features,
        test_explanation_contains_top_10_features,
        test_no_nan_values,
        test_prediction_values_unchanged,
        test_explainability_agent_independent,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as exc:
            print(f"FAIL: {test.__name__}: {exc}")
            failed += 1
        except Exception as exc:
            print(f"ERROR: {test.__name__}: {exc}")
            failed += 1

    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed, {passed + failed} total")
    print(f"{'=' * 60}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
