from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data_preprocessing import FEATURE_COLUMNS, add_engineered_features, map_location_to_category
from src.decision_agent import DecisionAgent
from src.financial_agent import FinancialAgent
from src.ramda_agent import RAMDAAgent
from src.risk_agent import RiskAgent
from src.simulation_agent import MonteCarloSimulator
from src.strategy_agent import StrategyAgent
from src.utils import load_model_artifact

ROOT_DIR = Path(__file__).resolve().parent
REVENUE_MODEL_PATH = ROOT_DIR / "models" / "revenue_model.pkl"
SUCCESS_MODEL_PATH = ROOT_DIR / "models" / "success_model.pkl"
OUTPUT_PATH = ROOT_DIR / "full_system_test_results.csv"

RANDOM_SEED = 42

CAPACITIES = [20, 40, 60, 100, 150]
AVG_SPENDS = [80, 150, 300, 500, 800]
FOOTFALLS = [20, 50, 100, 150, 250]
COMPETITIONS = ["Low", "Medium", "High"]
LOCATIONS = ["Mumbai", "Delhi", "Bangalore", "rural", "urban"]
CUISINES = ["Indian", "Chinese", "Fast Food", "General"]


@dataclass(frozen=True)
class Scenario:
    scenario_id: int
    capacity: int
    avg_spend: float
    footfall: int
    competition: str
    location: str
    cuisine: str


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
) -> Tuple[float, float]:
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


def generate_scenarios(sample_size: int, rng: random.Random) -> List[Scenario]:
    all_combinations = list(
        product(CAPACITIES, AVG_SPENDS, FOOTFALLS, COMPETITIONS, LOCATIONS, CUISINES)
    )
    rng.shuffle(all_combinations)
    selected = all_combinations[: min(sample_size, len(all_combinations))]

    scenarios: List[Scenario] = []
    for idx, (capacity, avg_spend, footfall, competition, location, cuisine) in enumerate(
        selected, start=1
    ):
        scenarios.append(
            Scenario(
                scenario_id=idx,
                capacity=int(capacity),
                avg_spend=float(avg_spend),
                footfall=int(footfall),
                competition=str(competition),
                location=str(location),
                cuisine=str(cuisine),
            )
        )
    return scenarios


def check_monotonic(
    *,
    results: List[Dict[str, object]],
    group_fields: List[str],
    key_field: str,
    value_field: str,
    reason_label: str,
    failures: Dict[int, List[str]],
    tolerance_ratio: float = 0.01,
) -> None:
    groups: Dict[Tuple[object, ...], List[Dict[str, object]]] = {}
    for row in results:
        key = tuple(row[field] for field in group_fields)
        groups.setdefault(key, []).append(row)

    for group_items in groups.values():
        if len(group_items) < 2:
            continue
        sorted_items = sorted(group_items, key=lambda r: r[key_field])
        for previous, current in zip(sorted_items, sorted_items[1:]):
            prev_value = float(previous[value_field])
            current_value = float(current[value_field])
            threshold = prev_value * (1.0 - tolerance_ratio)
            if current_value < threshold:
                failures[int(current["Scenario_ID"])].append(reason_label)


def run_full_system_test() -> pd.DataFrame:
    if not REVENUE_MODEL_PATH.exists() or not SUCCESS_MODEL_PATH.exists():
        raise FileNotFoundError("Model artifacts are missing. Train models first.")

    revenue_artifact = load_model_artifact(REVENUE_MODEL_PATH)
    success_artifact = load_model_artifact(SUCCESS_MODEL_PATH)

    if "feature_columns" not in revenue_artifact or "feature_columns" not in success_artifact:
        raise ValueError("Model artifacts missing feature_columns metadata.")

    rng = random.Random(RANDOM_SEED)
    scenarios = generate_scenarios(30, rng)

    simulator = MonteCarloSimulator(random_state=RANDOM_SEED)
    financial_agent = FinancialAgent()
    risk_agent = RiskAgent()
    strategy_agent = StrategyAgent()

    base_results: List[Dict[str, object]] = []
    for scenario in scenarios:
        predicted_revenue, success_probability = predict_scenario(
            scenario=scenario,
            revenue_artifact=revenue_artifact,
            success_artifact=success_artifact,
        )

        sim_result = simulator.simulate(predicted_revenue, competition=scenario.competition)
        expected_profit = float(sim_result["expected_profit"])
        variance = float(sim_result["variance"])
        std_dev = float(sim_result["std_dev"])
        profit_probability = float(sim_result["profit_probability"])

        investment = float(rng.randint(500_000, 2_000_000))
        financial_result = financial_agent.evaluate(
            predicted_revenue=predicted_revenue,
            expected_profit=expected_profit,
            investment=investment,
        )

        risk_result = risk_agent.assess(
            std_dev=std_dev,
            expected_profit=expected_profit,
            roi=float(financial_result["roi"]),
            competition=scenario.competition,
            capacity=scenario.capacity,
            footfall=scenario.footfall,
        )


        base_results.append(
            {
                "Scenario_ID": scenario.scenario_id,
                "Capacity": scenario.capacity,
                "Avg_Spend": scenario.avg_spend,
                "Footfall": scenario.footfall,
                "Competition": scenario.competition,
                "Location": scenario.location,
                "Cuisine": scenario.cuisine,
                "Predicted_Revenue": predicted_revenue,
                "Success_Probability": success_probability,
                "Expected_Profit": expected_profit,
                "Variance": variance,
                "Std_Dev": std_dev,
                "Profit_Probability": profit_probability,
                "Investment": investment,
                "Total_Cost": float(financial_result["total_cost"]),
                "Fixed_Cost": float(financial_result["fixed_cost"]),
                "Variable_Cost": float(financial_result["variable_cost"]),
                "ROI": float(financial_result["roi"]),
                "Payback_Period": float(financial_result["payback_period"]),
                "Financial_Risk": float(risk_result["financial_risk"]),
                "Market_Risk": float(risk_result["market_risk"]),
                "Operational_Risk": float(risk_result["operational_risk"]),
                "Risk_Score": float(risk_result["risk_score"]),
                "Risk_Level": str(risk_result["risk_level"]),
            }
        )

    max_profit_seen = max((row["Expected_Profit"] for row in base_results), default=1.0)
    max_variance_seen = max((row["Variance"] for row in base_results), default=1.0)

    decision_agent = DecisionAgent()
    ramda_agent = RAMDAAgent(max_profit=max_profit_seen, max_variance=max_variance_seen)

    results: List[Dict[str, object]] = []
    failures: Dict[int, List[str]] = {row["Scenario_ID"]: [] for row in base_results}

    for row in base_results:
        decision_result = decision_agent.evaluate(
            expected_profit=float(row["Expected_Profit"]),
            success_probability=float(row["Success_Probability"]),
            competition=str(row["Competition"]),
            risk_score=float(row["Risk_Score"]),
            max_profit=max_profit_seen,
        )
        ramda_result = ramda_agent.evaluate(
            expected_profit=float(row["Expected_Profit"]),
            success_probability=float(row["Success_Probability"]),
            decision_score=float(decision_result["decision_score"]),
            variance=float(row["Variance"]),
            risk_score=float(row["Risk_Score"]),
            roi=float(row["ROI"]),
        )

        row.update(
            {
                "Decision_Score": float(decision_result["decision_score"]),
                "Decision_Label": str(decision_result["decision"]),
                "RAMDA_Score": float(ramda_result["ramda_score"]),
                "Final_Decision": str(ramda_result["decision"]),
            }
        )

        strategy_result = strategy_agent.generate_strategy(
            expected_profit=float(row["Expected_Profit"]),
            roi=float(row["ROI"]),
            risk_level=str(row["Risk_Level"]),
            risk_score=float(row["Risk_Score"]),
            final_decision=str(row["Final_Decision"]),
            competition=str(row["Competition"]),
            avg_spend=float(row["Avg_Spend"]),
            success_probability=float(row["Success_Probability"]),
            capacity=int(row["Capacity"]),
            footfall=int(row["Footfall"]),
        )
        row.update(
            {
                "Pricing_Strategy": strategy_result["pricing_strategy"],
                "Branding_Strategy": strategy_result["branding_strategy"],
                "Promotional_Strategy": strategy_result["promotional_strategy"],
                "Differentiation_Strategy": strategy_result["differentiation_strategy"],
                "Expansion_Strategy": strategy_result["expansion_strategy"],
                "Operational_Insight": strategy_result["operational_insight"],
                "Strategy_Confidence": strategy_result["strategy_confidence"],
                "Strategic_Summary": strategy_result["strategic_summary"],
                "Action_Priority": strategy_result["action_priority"],
            }
        )
        results.append(row)

    check_monotonic(
        results=results,
        group_fields=["Capacity", "Avg_Spend", "Competition", "Location", "Cuisine"],
        key_field="Footfall",
        value_field="Predicted_Revenue",
        reason_label="Revenue did not increase with footfall",
        failures=failures,
    )
    check_monotonic(
        results=results,
        group_fields=["Capacity", "Footfall", "Competition", "Location", "Cuisine"],
        key_field="Avg_Spend",
        value_field="Predicted_Revenue",
        reason_label="Revenue did not increase with spend",
        failures=failures,
    )
    check_monotonic(
        results=results,
        group_fields=["Avg_Spend", "Footfall", "Competition", "Location", "Cuisine"],
        key_field="Capacity",
        value_field="Predicted_Revenue",
        reason_label="Revenue did not increase with capacity",
        failures=failures,
    )

    check_monotonic(
        results=results,
        group_fields=["Capacity", "Avg_Spend", "Competition", "Location", "Cuisine"],
        key_field="Footfall",
        value_field="Expected_Profit",
        reason_label="Profit did not increase with footfall",
        failures=failures,
    )
    check_monotonic(
        results=results,
        group_fields=["Capacity", "Footfall", "Competition", "Location", "Cuisine"],
        key_field="Avg_Spend",
        value_field="Expected_Profit",
        reason_label="Profit did not increase with spend",
        failures=failures,
    )
    check_monotonic(
        results=results,
        group_fields=["Avg_Spend", "Footfall", "Competition", "Location", "Cuisine"],
        key_field="Capacity",
        value_field="Expected_Profit",
        reason_label="Profit did not increase with capacity",
        failures=failures,
    )

    profits = np.array([row["Expected_Profit"] for row in results], dtype=float)
    revenues = np.array([row["Predicted_Revenue"] for row in results], dtype=float)
    if profits.size > 1 and revenues.size > 1:
        correlation = np.corrcoef(revenues, profits)[0, 1]
        if np.isnan(correlation) or correlation < 0.7:
            for row in results:
                failures[int(row["Scenario_ID"])].append("Profit not aligned with revenue trend")

    profit_q1 = float(np.quantile(profits, 0.25)) if profits.size else 0.0
    profit_q3 = float(np.quantile(profits, 0.75)) if profits.size else 0.0

    for row in results:
        scenario_id = int(row["Scenario_ID"])
        expected_profit = float(row["Expected_Profit"])
        roi = float(row["ROI"])
        std_dev = float(row["Std_Dev"])
        risk_score = float(row["Risk_Score"])
        success_prob = float(row["Success_Probability"])
        market_risk = float(row["Market_Risk"])
        financial_risk = float(row["Financial_Risk"])
        ramda_score = float(row["RAMDA_Score"])

        if expected_profit > 0 and roi <= 0:
            failures[scenario_id].append("ROI not positive for positive profit")
        if expected_profit <= 0 and roi > 0:
            failures[scenario_id].append("ROI positive for non-positive profit")

        if expected_profit <= 0:
            expected_financial_risk = 1.0
        else:
            expected_financial_risk = min(std_dev / expected_profit, 1.0)
        if abs(financial_risk - expected_financial_risk) > 0.05:
            failures[scenario_id].append("Financial risk formula mismatch")

        competition = str(row["Competition"]).strip().lower()
        if "high" in competition:
            expected_market_risk = 1.0
        elif "medium" in competition:
            expected_market_risk = 0.6
        else:
            expected_market_risk = 0.3
        if abs(market_risk - expected_market_risk) > 0.05:
            failures[scenario_id].append("Market risk mapping mismatch")

        if expected_profit >= profit_q3 and success_prob >= 0.7 and risk_score <= 0.4:
            if ramda_score <= 0.25:
                failures[scenario_id].append("High potential scenario yields low RAMDA")
        if expected_profit <= profit_q1 or success_prob <= 0.4 or risk_score >= 0.75:
            if ramda_score >= 0.25:
                failures[scenario_id].append("Low potential scenario yields high RAMDA")

    rows: List[Dict[str, object]] = []
    for row in results:
        scenario_id = int(row["Scenario_ID"])
        reason_list = failures[scenario_id]
        status = "PASS" if not reason_list else "FAIL"
        reason_text = " | ".join(reason_list) if reason_list else "OK"

        rows.append(
            {
                "Scenario_ID": row["Scenario_ID"],
                "Capacity": row["Capacity"],
                "Avg_Spend": row["Avg_Spend"],
                "Footfall": row["Footfall"],
                "Competition": row["Competition"],
                "Location": row["Location"],
                "Cuisine": row["Cuisine"],
                "Predicted_Revenue": row["Predicted_Revenue"],
                "Success_Probability": row["Success_Probability"],
                "Expected_Profit": row["Expected_Profit"],
                "Variance": row["Variance"],
                "Std_Dev": row["Std_Dev"],
                "Profit_Probability": row["Profit_Probability"],
                "Total_Cost": row["Total_Cost"],
                "Fixed_Cost": row["Fixed_Cost"],
                "Variable_Cost": row["Variable_Cost"],
                "ROI": row["ROI"],
                "Payback_Period": row["Payback_Period"],
                "Financial_Risk": row["Financial_Risk"],
                "Market_Risk": row["Market_Risk"],
                "Operational_Risk": row["Operational_Risk"],
                "Risk_Score": row["Risk_Score"],
                "Risk_Level": row["Risk_Level"],
                "Decision_Score": row["Decision_Score"],
                "Decision_Label": row["Decision_Label"],
                "RAMDA_Score": row["RAMDA_Score"],
                "Final_Decision": row["Final_Decision"],
                "Pricing_Strategy": row["Pricing_Strategy"],
                "Branding_Strategy": row["Branding_Strategy"],
                "Promotional_Strategy": row["Promotional_Strategy"],
                "Differentiation_Strategy": row["Differentiation_Strategy"],
                "Expansion_Strategy": row["Expansion_Strategy"],
                "Operational_Insight": row["Operational_Insight"],
                "Strategy_Confidence": row["Strategy_Confidence"],
                "Strategic_Summary": row["Strategic_Summary"],
                "Action_Priority": row["Action_Priority"],
                "Pass/Fail": status,
                "Reason": reason_text,
            }
        )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(OUTPUT_PATH, index=False)

    total = len(results_df)
    failed = int((results_df["Pass/Fail"] == "FAIL").sum())
    passed = total - failed
    pass_pct = (passed / total * 100.0) if total else 0.0
    invest_count = int((results_df["Final_Decision"] == "INVEST").sum())
    no_invest_count = total - invest_count
    invest_pct = (invest_count / total * 100.0) if total else 0.0
    no_invest_pct = (no_invest_count / total * 100.0) if total else 0.0
    profit_probabilities = results_df["Profit_Probability"].astype(float)

    print("Full System Validation Summary")
    print(f"Total scenarios: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Pass %: {pass_pct:.2f}%")
    print(f"INVEST decisions: {invest_count} ({invest_pct:.2f}%)")
    print(f"DO NOT INVEST decisions: {no_invest_count} ({no_invest_pct:.2f}%)")
    if not profit_probabilities.empty:
        print(
            "Profit probability range: "
            f"{profit_probabilities.min():.3f} to {profit_probabilities.max():.3f}"
        )
    print(f"Results saved to: {OUTPUT_PATH}")

    if failed:
        reason_counts = results_df.loc[results_df["Pass/Fail"] == "FAIL", "Reason"].value_counts()
        print("\nFailure patterns:")
        for reason, count in reason_counts.items():
            print(f"- {reason} -> {count}")

    return results_df


if __name__ == "__main__":
    run_full_system_test()
