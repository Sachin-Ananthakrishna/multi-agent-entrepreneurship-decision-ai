from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder


ROOT_DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT_DIR / "dataset.csv"
RESULTS_PATH = ROOT_DIR / "results.csv"

SEED = 42

COMPETITION_MAP = {"Low": 0.3, "Medium": 0.6, "High": 1.0}
LOCATION_FACTOR = {"Tier2": 0.85, "Urban": 1.10, "Metro": 1.25}
BUSINESS_FACTOR = {"Cafe": 0.85, "Casual": 1.00, "Premium": 1.35}
COMPETITION_FACTOR = {"Low": 1.10, "Medium": 1.00, "High": 0.85}


INPUT_SCENARIO = {
    "Scenario_ID": "DEMO_INVEST",
    "Investment": 50.0,
    "Capacity": 130,
    "Avg_Spend": 340.0,
    "Footfall": 140,
    "Competition": "Low",
    "Location": "Metro",
    "Business_Type": "Premium",
}


def fmt(value: float, decimals: int = 4) -> str:
    return f"{value:.{decimals}f}"


def generate_dataset(rows: int = 50, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    capacity = rng.integers(60, 181, size=rows)
    avg_spend = rng.uniform(150, 450, size=rows)
    footfall = rng.integers(50, 201, size=rows)

    competition = rng.choice(["Low", "Medium", "High"], size=rows, p=[0.35, 0.45, 0.20])
    location = rng.choice(["Tier2", "Urban", "Metro"], size=rows, p=[0.30, 0.40, 0.30])
    business_type = rng.choice(["Cafe", "Casual", "Premium"], size=rows, p=[0.35, 0.40, 0.25])

    base_revenue = (avg_spend * footfall * 30.0) / 100000.0

    factors = (
        np.vectorize(LOCATION_FACTOR.get)(location)
        * np.vectorize(BUSINESS_FACTOR.get)(business_type)
        * np.vectorize(COMPETITION_FACTOR.get)(competition)
    )

    noise = rng.normal(0.0, base_revenue * 0.05)
    revenue = np.maximum(base_revenue * factors + noise, 1.0)

    df = pd.DataFrame(
        {
            "Capacity": capacity,
            "Avg_Spend": avg_spend.round(2),
            "Footfall": footfall,
            "Competition": competition,
            "Location": location,
            "Business_Type": business_type,
            "Revenue": revenue.round(4),
        }
    )
    median_revenue = float(df["Revenue"].median())
    df["Success"] = (df["Revenue"] >= median_revenue).astype(int)

    return df


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    encoded = df.copy()
    encoders: Dict[str, LabelEncoder] = {}

    for col in ["Competition", "Location", "Business_Type"]:
        encoder = LabelEncoder()
        encoded[col] = encoder.fit_transform(encoded[col])
        encoders[col] = encoder

    return encoded, encoders


def prepare_input(encoders: Dict[str, LabelEncoder]) -> pd.DataFrame:
    row = INPUT_SCENARIO.copy()
    encoded_row = {
        "Capacity": row["Capacity"],
        "Avg_Spend": row["Avg_Spend"],
        "Footfall": row["Footfall"],
        "Competition": encoders["Competition"].transform([row["Competition"]])[0],
        "Location": encoders["Location"].transform([row["Location"]])[0],
        "Business_Type": encoders["Business_Type"].transform([row["Business_Type"]])[0],
    }

    return pd.DataFrame([encoded_row])


def prediction_agent(
    reg_model: RandomForestRegressor,
    cls_model: RandomForestClassifier,
    input_row: pd.DataFrame,
) -> Dict[str, object]:
    input_values = input_row.to_numpy()
    tree_revenues = [
        float(tree.predict(input_values)[0]) for tree in reg_model.estimators_
    ]
    final_revenue = float(np.mean(tree_revenues))

    tree_classes = [int(tree.predict(input_values)[0]) for tree in cls_model.estimators_]
    success_probability = sum(tree_classes) / len(tree_classes)

    return {
        "tree_revenues": tree_revenues,
        "final_revenue": final_revenue,
        "tree_classes": tree_classes,
        "success_probability": success_probability,
    }


def simulation_agent(final_revenue: float, seed: int = 7) -> Dict[str, object]:
    rng = np.random.default_rng(seed)

    revenues = []
    costs = []
    profits = []

    for _ in range(5):
        revenue_i = float(rng.normal(final_revenue, 0.10 * final_revenue))
        cost_i = float(rng.normal(18.0, 1.8))
        profit_i = revenue_i - cost_i

        revenues.append(revenue_i)
        costs.append(cost_i)
        profits.append(profit_i)

    profits_arr = np.array(profits, dtype=float)
    expected_profit = float(profits_arr.mean())
    variance = float(((profits_arr - expected_profit) ** 2).mean())
    std_dev = float(math.sqrt(variance))

    return {
        "revenues": revenues,
        "costs": costs,
        "profits": profits,
        "expected_profit": expected_profit,
        "variance": variance,
        "std_dev": std_dev,
    }


def financial_agent(final_revenue: float, investment: float) -> Dict[str, float]:
    total_cost = 0.7 * final_revenue
    fixed_cost = 0.4 * total_cost
    variable_cost = 0.6 * total_cost
    profit = final_revenue - total_cost

    roi = (profit / investment) * 100.0 if investment > 0 else float("nan")
    payback = investment / profit if profit > 0 else float("inf")

    return {
        "total_cost": total_cost,
        "fixed_cost": fixed_cost,
        "variable_cost": variable_cost,
        "profit": profit,
        "roi": roi,
        "payback": payback,
    }


def risk_agent(
    variance: float,
    competition: str,
    capacity: int,
    footfall: int,
) -> Dict[str, object]:
    # Financial Risk = normalized(Variance)
    financial_risk = variance / (variance + 1.0)

    market_risk = COMPETITION_MAP[competition]

    utilization = footfall / max(capacity, 1)
    operational_risk = 0.3 if utilization > 1.0 else 0.5

    risk_score = (
        0.4 * financial_risk + 0.3 * market_risk + 0.3 * operational_risk
    )

    if risk_score <= 0.4:
        risk_level = "Low"
    elif risk_score <= 0.7:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return {
        "financial_risk": financial_risk,
        "market_risk": market_risk,
        "operational_risk": operational_risk,
        "risk_score": risk_score,
        "risk_level": risk_level,
    }


def decision_agent(
    profit: float,
    success_probability: float,
    competition: str,
    risk_score: float,
    max_profit: float,
) -> Dict[str, float]:
    profit_norm = profit / max_profit if max_profit > 0 else 0.0
    demand_norm = success_probability
    competition_norm = 1.0 - COMPETITION_MAP[competition]
    risk_norm = 1.0 - risk_score

    weights = [0.35, 0.25, 0.20, 0.20]
    vector = [profit_norm, demand_norm, competition_norm, risk_norm]

    d_plus = math.sqrt(sum(w * (v - 1.0) ** 2 for w, v in zip(weights, vector)))
    d_minus = math.sqrt(sum(w * (v - 0.0) ** 2 for w, v in zip(weights, vector)))

    decision_score = d_minus / (d_plus + d_minus) if (d_plus + d_minus) > 0 else 0.0

    return {
        "profit_norm": profit_norm,
        "demand_norm": demand_norm,
        "competition_norm": competition_norm,
        "risk_norm": risk_norm,
        "decision_score": decision_score,
        "d_plus": d_plus,
        "d_minus": d_minus,
    }


def ramda_score(
    expected_profit: float,
    success_probability: float,
    decision_score: float,
    variance: float,
) -> float:
    return (expected_profit * success_probability * decision_score) / (1.0 + 0.5 * variance)


def main() -> None:
    print("Generating dataset...")
    dataset = generate_dataset()
    dataset.to_csv(DATASET_PATH, index=False)
    print(f"Dataset saved to {DATASET_PATH}")

    encoded, encoders = encode_features(dataset)

    feature_cols = [
        "Capacity",
        "Avg_Spend",
        "Footfall",
        "Competition",
        "Location",
        "Business_Type",
    ]

    x = encoded[feature_cols]
    y_reg = encoded["Revenue"]
    y_cls = encoded["Success"]

    reg_model = RandomForestRegressor(n_estimators=3, random_state=SEED)
    cls_model = RandomForestClassifier(n_estimators=3, random_state=SEED)
    reg_model.fit(x, y_reg)
    cls_model.fit(x, y_cls)

    input_row = prepare_input(encoders)

    print("\nSTEP 4: Prediction Agent (Random Forest, 3 trees)")
    prediction = prediction_agent(reg_model, cls_model, input_row)
    for idx, value in enumerate(prediction["tree_revenues"], start=1):
        print(f"Tree{idx}_Revenue = {fmt(value)}")
    print(f"Final_Revenue = (T1 + T2 + T3) / 3 = {fmt(prediction['final_revenue'])}")

    print(
        "Tree Classes:",
        prediction["tree_classes"],
        "-> Success_Probability =",
        fmt(prediction["success_probability"]),
    )

    print("\nSTEP 5: Monte Carlo Simulation (5 sims)")
    print("Revenue_i ~ Normal(Final_Revenue, 10%)")
    print("Cost_i ~ Normal(mean=18, std=10%)")
    simulation = simulation_agent(prediction["final_revenue"], seed=SEED)
    for idx, (rev, cost, prof) in enumerate(
        zip(simulation["revenues"], simulation["costs"], simulation["profits"]), start=1
    ):
        print(
            f"Sim{idx}: Revenue={fmt(rev)}, Cost={fmt(cost)}, Profit={fmt(prof)}"
        )
    print(f"Expected_Profit = mean(P1..P5) = {fmt(simulation['expected_profit'])}")
    print(f"Variance = {fmt(simulation['variance'])}")
    print(f"Std_Dev = {fmt(simulation['std_dev'])}")

    print("\nSTEP 6: Financial Agent")
    print("Total_Cost = Fixed + Variable (70% of revenue)")
    financial = financial_agent(prediction["final_revenue"], INPUT_SCENARIO["Investment"])
    print(f"Total_Cost = {fmt(financial['total_cost'])}")
    print(f"Profit = Final_Revenue - Total_Cost = {fmt(financial['profit'])}")
    print(f"ROI = (Profit / Investment) * 100 = {fmt(financial['roi'])}%")
    print(f"Payback = Investment / Profit = {fmt(financial['payback'])}")

    print("\nSTEP 7: Risk Agent")
    print("Financial_Risk = Variance / (Variance + 1)")
    risk = risk_agent(
        simulation["variance"],
        INPUT_SCENARIO["Competition"],
        INPUT_SCENARIO["Capacity"],
        INPUT_SCENARIO["Footfall"],
    )
    print(f"Financial_Risk = {fmt(risk['financial_risk'])}")
    print(f"Market_Risk = {fmt(risk['market_risk'])}")
    print(f"Operational_Risk = {fmt(risk['operational_risk'])}")
    print(f"Risk_Score = {fmt(risk['risk_score'])}")
    print(f"Risk_Level = {risk['risk_level']}")

    print("\nSTEP 8: Decision Agent (TOPSIS)")
    max_profit = float((dataset["Revenue"] * 0.3).max())
    decision = decision_agent(
        financial["profit"],
        prediction["success_probability"],
        INPUT_SCENARIO["Competition"],
        risk["risk_score"],
        max_profit,
    )
    print(
        "Vector V = [profit_norm, demand_norm, competition_norm, risk_norm] =",
        [
            fmt(decision["profit_norm"]),
            fmt(decision["demand_norm"]),
            fmt(decision["competition_norm"]),
            fmt(decision["risk_norm"]),
        ],
    )
    print(f"D_plus = {fmt(decision['d_plus'])}")
    print(f"D_minus = {fmt(decision['d_minus'])}")
    print(f"Decision_Score = {fmt(decision['decision_score'])}")

    print("\nSTEP 9: RAMDA Final Model")
    ramda = ramda_score(
        simulation["expected_profit"],
        prediction["success_probability"],
        decision["decision_score"],
        simulation["variance"],
    )
    final_decision = "INVEST" if ramda > 1.0 else "DO NOT INVEST"
    print(f"RAMDA = {fmt(ramda)}")
    print(f"Final_Decision = {final_decision}")

    results = {
        "Scenario_ID": INPUT_SCENARIO["Scenario_ID"],
        "Investment": INPUT_SCENARIO["Investment"],
        "Capacity": INPUT_SCENARIO["Capacity"],
        "Avg_Spend": INPUT_SCENARIO["Avg_Spend"],
        "Footfall": INPUT_SCENARIO["Footfall"],
        "Competition": INPUT_SCENARIO["Competition"],
        "Location": INPUT_SCENARIO["Location"],
        "Business_Type": INPUT_SCENARIO["Business_Type"],
        "Tree1_Revenue": prediction["tree_revenues"][0],
        "Tree2_Revenue": prediction["tree_revenues"][1],
        "Tree3_Revenue": prediction["tree_revenues"][2],
        "Final_Revenue": prediction["final_revenue"],
        "Tree1_Class": prediction["tree_classes"][0],
        "Tree2_Class": prediction["tree_classes"][1],
        "Tree3_Class": prediction["tree_classes"][2],
        "Success_Probability": prediction["success_probability"],
        "Sim1_Profit": simulation["profits"][0],
        "Sim2_Profit": simulation["profits"][1],
        "Sim3_Profit": simulation["profits"][2],
        "Sim4_Profit": simulation["profits"][3],
        "Sim5_Profit": simulation["profits"][4],
        "Expected_Profit": simulation["expected_profit"],
        "Variance": simulation["variance"],
        "Std_Dev": simulation["std_dev"],
        "Total_Cost": financial["total_cost"],
        "Profit": financial["profit"],
        "ROI": financial["roi"],
        "Payback_Period": financial["payback"],
        "Financial_Risk": risk["financial_risk"],
        "Market_Risk": risk["market_risk"],
        "Operational_Risk": risk["operational_risk"],
        "Risk_Score": risk["risk_score"],
        "Risk_Level": risk["risk_level"],
        "Decision_Score": decision["decision_score"],
        "RAMDA_Score": ramda,
        "Final_Decision": final_decision,
    }

    results_df = pd.DataFrame([results]).round(4)
    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
