from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.data_preprocessing import FEATURE_COLUMNS, add_engineered_features, map_location_to_category
from src.simulation_agent import MonteCarloSimulator
from src.utils import load_model_artifact

ROOT_DIR = Path(__file__).resolve().parent
REVENUE_MODEL_PATH = ROOT_DIR / "models" / "revenue_model.pkl"
SUCCESS_MODEL_PATH = ROOT_DIR / "models" / "success_model.pkl"
OUTPUT_PATH = ROOT_DIR / "simulation_sanity_test.csv"


@dataclass
class Scenario:
    scenario_id: int
    capacity: int
    avg_spend: float
    footfall: int
    competition: str
    location: str
    cuisine: str
    group: str


@dataclass
class ScenarioResult:
    scenario_id: int
    capacity: int
    avg_spend: float
    footfall: int
    competition: str
    revenue_inr: float
    success_prob: float
    expected_profit: float
    std_dev: float
    profit_prob: float
    status: str
    reason: str


def build_input_row(scenario: Scenario) -> pd.DataFrame:
    location_value = map_location_to_category(scenario.location)
    row = {
        "Capacity": scenario.capacity,
        "Avg_Spend": scenario.avg_spend,
        "Footfall_per_Day": scenario.footfall,
        "Competition": scenario.competition,
        "Location": location_value,
        "Cuisine": scenario.cuisine,
    }
    df = pd.DataFrame([row])
    df = add_engineered_features(df)
    return df.reindex(columns=FEATURE_COLUMNS)


def predict_scenario(
    *,
    scenario: Scenario,
    revenue_artifact: Dict,
    success_artifact: Dict,
) -> tuple[float, float]:
    input_df = build_input_row(scenario)
    revenue_input = input_df.reindex(columns=revenue_artifact["feature_columns"])
    success_input = input_df.reindex(columns=success_artifact["feature_columns"])

    revenue_features = revenue_artifact["preprocessor"].transform(revenue_input)
    success_features = success_artifact["preprocessor"].transform(success_input)

    revenue_pred_lakh = float(revenue_artifact["model"].predict(revenue_features)[0])

    model = success_artifact["model"]
    if hasattr(model, "predict_proba"):
        success_prob = float(model.predict_proba(success_features)[0, 1])
    else:
        decision_score = float(model.decision_function(success_features)[0])
        success_prob = float(1.0 / (1.0 + np.exp(-decision_score)))

    revenue_inr = revenue_pred_lakh * 100000.0
    return revenue_inr, success_prob


def build_scenarios() -> List[Scenario]:
    base = {
        "capacity": 50,
        "avg_spend": 250.0,
        "footfall": 100,
        "competition": "Medium",
        "location": "Mumbai",
        "cuisine": "Indian",
    }

    scenarios: List[Scenario] = []
    scenario_id = 1

    def add_scenario(group: str, **overrides: object) -> None:
        nonlocal scenario_id
        values = {**base, **overrides}
        scenarios.append(
            Scenario(
                scenario_id=scenario_id,
                capacity=int(values["capacity"]),
                avg_spend=float(values["avg_spend"]),
                footfall=int(values["footfall"]),
                competition=str(values["competition"]),
                location=str(values["location"]),
                cuisine=str(values["cuisine"]),
                group=group,
            )
        )
        scenario_id += 1

    add_scenario("base")

    for footfall in (50, 100, 150, 200):
        add_scenario("footfall", footfall=footfall)

    for spend in (100, 250, 500):
        add_scenario("spend", avg_spend=spend)

    for capacity in (30, 50, 100):
        add_scenario("capacity", capacity=capacity)

    for competition in ("Low", "Medium", "High"):
        add_scenario("competition", competition=competition)

    add_scenario(
        "extreme_low",
        capacity=20,
        avg_spend=80.0,
        footfall=40,
        competition="High",
    )
    add_scenario(
        "extreme_high",
        capacity=120,
        avg_spend=600.0,
        footfall=220,
        competition="Low",
    )

    return scenarios


def check_monotonic(
    *,
    results: Dict[int, ScenarioResult],
    scenarios: List[Scenario],
    group: str,
    key_fn,
    value_fn,
    tolerance_ratio: float,
    reason_label: str,
    failures: Dict[int, List[str]],
) -> None:
    group_items = [s for s in scenarios if s.group == group]
    if len(group_items) < 2:
        return

    sorted_items = sorted(group_items, key=key_fn)
    for previous, current in zip(sorted_items, sorted_items[1:]):
        prev_value = value_fn(results[previous.scenario_id])
        current_value = value_fn(results[current.scenario_id])
        threshold = prev_value * (1.0 - tolerance_ratio)
        if current_value < threshold:
            failures[current.scenario_id].append(reason_label)


def run_sanity_test() -> pd.DataFrame:
    if not REVENUE_MODEL_PATH.exists() or not SUCCESS_MODEL_PATH.exists():
        raise FileNotFoundError("Model artifacts are missing. Train models first.")

    revenue_artifact = load_model_artifact(REVENUE_MODEL_PATH)
    success_artifact = load_model_artifact(SUCCESS_MODEL_PATH)

    missing_reg = [c for c in FEATURE_COLUMNS if c not in revenue_artifact.get("feature_columns", [])]
    missing_cls = [c for c in FEATURE_COLUMNS if c not in success_artifact.get("feature_columns", [])]
    if missing_reg or missing_cls:
        raise ValueError(
            "Model artifacts do not match expected feature schema. "
            f"Missing regression: {missing_reg}; missing classification: {missing_cls}"
        )

    scenarios = build_scenarios()
    simulator = MonteCarloSimulator(random_state=42)

    results: Dict[int, ScenarioResult] = {}
    failures: Dict[int, List[str]] = {scenario.scenario_id: [] for scenario in scenarios}

    for scenario in scenarios:
        revenue_inr, success_prob = predict_scenario(
            scenario=scenario,
            revenue_artifact=revenue_artifact,
            success_artifact=success_artifact,
        )

        sim_result = simulator.simulate(revenue_inr)
        expected_profit = float(sim_result["expected_profit"])
        std_dev = float(sim_result["std_dev"])
        profit_prob = float(sim_result["profit_probability"])

        theoretical_profit = revenue_inr * (1.0 - simulator.cost_ratio)
        std_error = std_dev / max(np.sqrt(simulator.num_simulations), 1.0)
        tolerance = max(std_error * 3.0, abs(theoretical_profit) * 0.01)
        if abs(expected_profit - theoretical_profit) > tolerance:
            failures[scenario.scenario_id].append("Expected profit deviates from revenue-cost logic")

        if not 0.0 <= profit_prob <= 1.0:
            failures[scenario.scenario_id].append("Profit probability out of bounds")

        results[scenario.scenario_id] = ScenarioResult(
            scenario_id=scenario.scenario_id,
            capacity=scenario.capacity,
            avg_spend=scenario.avg_spend,
            footfall=scenario.footfall,
            competition=scenario.competition,
            revenue_inr=revenue_inr,
            success_prob=success_prob,
            expected_profit=expected_profit,
            std_dev=std_dev,
            profit_prob=profit_prob,
            status="PASS",
            reason="",
        )

    check_monotonic(
        results=results,
        scenarios=scenarios,
        group="footfall",
        key_fn=lambda s: s.footfall,
        value_fn=lambda r: r.revenue_inr,
        tolerance_ratio=0.01,
        reason_label="Revenue did not increase with footfall",
        failures=failures,
    )
    check_monotonic(
        results=results,
        scenarios=scenarios,
        group="spend",
        key_fn=lambda s: s.avg_spend,
        value_fn=lambda r: r.revenue_inr,
        tolerance_ratio=0.01,
        reason_label="Revenue did not increase with spend",
        failures=failures,
    )
    check_monotonic(
        results=results,
        scenarios=scenarios,
        group="capacity",
        key_fn=lambda s: s.capacity,
        value_fn=lambda r: r.revenue_inr,
        tolerance_ratio=0.01,
        reason_label="Revenue did not increase with capacity",
        failures=failures,
    )

    revenue_sorted = sorted(results.values(), key=lambda r: r.revenue_inr)
    for previous, current in zip(revenue_sorted, revenue_sorted[1:]):
        threshold = previous.std_dev * 0.95
        if current.std_dev < threshold:
            failures[current.scenario_id].append("Risk (std dev) did not increase with revenue")

    base_result = next((r for r in results.values() if r.scenario_id == 1), None)
    extreme_low = next(
        (results[s.scenario_id] for s in scenarios if s.group == "extreme_low"),
        None,
    )
    extreme_high = next(
        (results[s.scenario_id] for s in scenarios if s.group == "extreme_high"),
        None,
    )

    if base_result and extreme_low:
        if extreme_low.revenue_inr >= base_result.revenue_inr:
            failures[extreme_low.scenario_id].append("Extreme low revenue not below base")
        if extreme_low.expected_profit >= base_result.expected_profit:
            failures[extreme_low.scenario_id].append("Extreme low profit not below base")
        if extreme_low.success_prob >= base_result.success_prob:
            failures[extreme_low.scenario_id].append("Extreme low success not below base")

    if base_result and extreme_high:
        if extreme_high.revenue_inr <= base_result.revenue_inr:
            failures[extreme_high.scenario_id].append("Extreme high revenue not above base")
        if extreme_high.expected_profit <= base_result.expected_profit:
            failures[extreme_high.scenario_id].append("Extreme high profit not above base")
        if extreme_high.success_prob <= base_result.success_prob:
            failures[extreme_high.scenario_id].append("Extreme high success not above base")

    rows: List[Dict[str, object]] = []
    for scenario in scenarios:
        result = results[scenario.scenario_id]
        reason_list = failures[scenario.scenario_id]
        status = "PASS" if not reason_list else "FAIL"
        reason_text = " | ".join(reason_list) if reason_list else "OK"
        rows.append(
            {
                "Scenario_ID": result.scenario_id,
                "Capacity": result.capacity,
                "Avg_Spend": round(result.avg_spend, 2),
                "Footfall": result.footfall,
                "Competition": result.competition,
                "Revenue": round(result.revenue_inr, 2),
                "Success_Prob": round(result.success_prob, 4),
                "Expected_Profit": round(result.expected_profit, 2),
                "Std_Dev": round(result.std_dev, 2),
                "Profit_Prob": round(result.profit_prob, 4),
                "Pass/Fail": status,
                "Reason": reason_text,
            }
        )

    results_df = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    total = len(results_df)
    failed = int((results_df["Pass/Fail"] == "FAIL").sum())
    passed = total - failed
    pass_pct = (passed / total * 100.0) if total else 0.0

    print("Simulation Sanity Test Summary")
    print(f"Total scenarios: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Pass %: {pass_pct:.2f}%")
    print(f"Results saved to: {OUTPUT_PATH}")

    if failed:
        reason_counts = results_df.loc[results_df["Pass/Fail"] == "FAIL", "Reason"].value_counts()
        print("\nFailure patterns:")
        for reason, count in reason_counts.items():
            print(f"- {reason} -> {count}")
        print("\nInterpretation:")
        print("- Revenue not increasing with footfall/spend/capacity -> model or data monotonicity issue")
        print("- Profit probability out of bounds -> simulation logic issue")
        print("- Profit expectation mismatch -> simulation noise or configuration issue")
        print("- Risk not increasing with revenue -> uncertainty or sampling behavior issue")

    return results_df


if __name__ == "__main__":
    run_sanity_test()
