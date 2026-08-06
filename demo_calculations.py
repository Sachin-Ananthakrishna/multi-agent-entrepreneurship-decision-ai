from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd


SCENARIOS: List[Dict[str, object]] = [
    {
        "Scenario_ID": "S1_INVEST",
        "Investment": 45.0,
        "Capacity": 120,
        "Avg_Spend": 380.0,
        "Footfall": 160,
        "Competition": "Low",
        "Location": "Metro",
        "Business_Type": "Fine Dining",
        "tree_deltas": [0.05, -0.02, 0.01],
        "tree_classes": [1, 1, 1],
        "sim_seed": 11,
    },
    {
        "Scenario_ID": "S2_NO_INVEST",
        "Investment": 80.0,
        "Capacity": 100,
        "Avg_Spend": 180.0,
        "Footfall": 50,
        "Competition": "High",
        "Location": "Tier-2",
        "Business_Type": "Cafe",
        "tree_deltas": [-0.03, 0.01, -0.04],
        "tree_classes": [0, 0, 1],
        "sim_seed": 23,
    },
]

COMPETITION_MAP = {"Low": 0.3, "Medium": 0.6, "High": 1.0}
LOCATION_FACTOR = {"Metro": 1.10, "Tier-1": 1.00, "Tier-2": 0.90}
BUSINESS_FACTOR = {
    "Fine Dining": 1.15,
    "Casual Dining": 1.00,
    "Cafe": 0.90,
    "Quick Service": 0.95,
}


def fmt(value: float, decimals: int = 4) -> str:
    return f"{value:.{decimals}f}"


def expected_revenue_lakh(avg_spend: float, footfall: int) -> float:
    # Base monthly revenue (Rs lakh) = Avg_Spend * Footfall * 30 / 100000
    return (avg_spend * footfall * 30.0) / 100000.0


def prediction_agent(scenario: Dict[str, object]) -> Dict[str, object]:
    avg_spend = float(scenario["Avg_Spend"])
    footfall = int(scenario["Footfall"])
    competition = str(scenario["Competition"])
    location = str(scenario["Location"])
    business_type = str(scenario["Business_Type"])

    base = expected_revenue_lakh(avg_spend, footfall)
    base *= LOCATION_FACTOR.get(location, 1.0)
    base *= BUSINESS_FACTOR.get(business_type, 1.0)

    # Slight adjustment for competition in the demo baseline
    if competition == "Low":
        base *= 1.05
    elif competition == "High":
        base *= 0.95

    tree_deltas = list(scenario["tree_deltas"])
    tree_revenues = [base * (1 + delta) for delta in tree_deltas]
    final_revenue = sum(tree_revenues) / 3.0

    tree_classes = list(scenario["tree_classes"])
    success_probability = sum(tree_classes) / 3.0

    return {
        "base_revenue": base,
        "tree_revenues": tree_revenues,
        "final_revenue": final_revenue,
        "tree_classes": tree_classes,
        "success_probability": success_probability,
    }


def simulation_agent(final_revenue: float, seed: int) -> Dict[str, object]:
    rng = np.random.default_rng(seed)

    revenues = []
    costs = []
    profits = []

    for _ in range(5):
        # Revenue_i ~ Normal(mean=Final_Revenue, std=10%)
        revenue_i = float(rng.normal(final_revenue, 0.10 * final_revenue))
        revenue_i = max(revenue_i, 0.01)

        # Cost_i ~ Normal(mean=0.7 * Revenue_i, std=10%)
        cost_mean = 0.7 * revenue_i
        cost_i = float(rng.normal(cost_mean, 0.10 * cost_mean))
        cost_i = max(cost_i, 0.0)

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
    # Total Cost = 0.7 * Revenue
    total_cost = 0.7 * final_revenue
    # Profit = Revenue - Total Cost
    profit = final_revenue - total_cost

    roi = (profit / investment) * 100.0 if investment > 0 else float("nan")
    payback = investment / profit if profit > 0 else float("inf")

    return {
        "total_cost": total_cost,
        "profit": profit,
        "roi": roi,
        "payback": payback,
    }


def risk_agent(
    variance: float,
    competition: str,
    capacity: int,
    footfall: int,
    max_variance: float,
) -> Dict[str, float]:
    # Financial Risk = normalized(Variance)
    financial_risk = variance / max_variance if max_variance > 0 else 0.0

    # Competition mapping
    market_risk = COMPETITION_MAP[competition]

    # Operational Risk
    utilization = footfall / max(capacity, 1)
    operational_risk = 0.3 if utilization > 1.0 else 0.5

    # Risk Score
    risk_score = (
        0.4 * financial_risk + 0.3 * market_risk + 0.3 * operational_risk
    )

    return {
        "financial_risk": financial_risk,
        "market_risk": market_risk,
        "operational_risk": operational_risk,
        "risk_score": risk_score,
    }


def decision_agent(
    profit: float,
    success_probability: float,
    competition: str,
    risk_score: float,
    max_profit: float,
) -> Dict[str, float]:
    # Normalize inputs
    profit_norm = profit / max_profit if max_profit > 0 else 0.0
    demand_norm = success_probability
    competition_norm = COMPETITION_MAP[competition]
    risk_norm = 1.0 - risk_score

    weights = [0.35, 0.25, 0.20, 0.20]
    vector = [profit_norm, demand_norm, competition_norm, risk_norm]

    # TOPSIS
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


def ramda_score(expected_profit: float, success_probability: float, decision_score: float, variance: float) -> float:
    # RAMDA = (E_profit * P_success * C) / (1 + 0.5 * Var)
    return (expected_profit * success_probability * decision_score) / (1.0 + 0.5 * variance)


results: List[Dict[str, object]] = []

# First pass: prediction + simulation + financial
for scenario in SCENARIOS:
    prediction = prediction_agent(scenario)
    simulation = simulation_agent(prediction["final_revenue"], int(scenario["sim_seed"]))
    financial = financial_agent(prediction["final_revenue"], float(scenario["Investment"]))

    scenario.update({
        "prediction": prediction,
        "simulation": simulation,
        "financial": financial,
    })

max_variance = max(s["simulation"]["variance"] for s in SCENARIOS)
max_profit = max(s["financial"]["profit"] for s in SCENARIOS)

# Second pass: risk + decision + ramda
for scenario in SCENARIOS:
    prediction = scenario["prediction"]
    simulation = scenario["simulation"]
    financial = scenario["financial"]

    risk = risk_agent(
        simulation["variance"],
        str(scenario["Competition"]),
        int(scenario["Capacity"]),
        int(scenario["Footfall"]),
        max_variance,
    )

    decision = decision_agent(
        financial["profit"],
        prediction["success_probability"],
        str(scenario["Competition"]),
        risk["risk_score"],
        max_profit,
    )

    ramda = ramda_score(
        simulation["expected_profit"],
        prediction["success_probability"],
        decision["decision_score"],
        simulation["variance"],
    )

    final_decision = "INVEST" if ramda > 0.5 else "DO NOT INVEST"

    scenario.update({
        "risk": risk,
        "decision": decision,
        "ramda": ramda,
        "final_decision": final_decision,
    })

    # Presentation-ready printout
    print("=" * 72)
    print(f"Scenario: {scenario['Scenario_ID']}")
    print(
        f"Inputs: Investment={scenario['Investment']}, Capacity={scenario['Capacity']}, "
        f"Avg_Spend={scenario['Avg_Spend']}, Footfall={scenario['Footfall']}, "
        f"Competition={scenario['Competition']}"
    )

    print("\nSTEP 1: Prediction Agent (Simulated RF, 3 trees)")
    print("# Base Revenue = Avg_Spend * Footfall * 30 / 100000, adjusted by context")
    print(f"Base Revenue = {fmt(prediction['base_revenue'])} lakh")
    for idx, value in enumerate(prediction["tree_revenues"], start=1):
        delta = scenario["tree_deltas"][idx - 1]
        print(
            f"Tree{idx}_Revenue = Base * (1 { '+' if delta >= 0 else '-' } {abs(delta):.2f}) "
            f"= {fmt(value)}"
        )
    print(
        f"Final_Revenue = (T1 + T2 + T3) / 3 = {fmt(prediction['final_revenue'])}"
    )
    print(
        "Tree Classes:",
        prediction["tree_classes"],
        "-> P_success = (sum votes) / 3 =",
        fmt(prediction["success_probability"]),
    )

    print("\nSTEP 2: Simulation Agent (Monte Carlo, 5 sims)")
    print("# Revenue_i ~ N(Final_Revenue, 10%), Cost_i ~ N(0.7*Revenue_i, 10%)")
    for i, (rev, cost, prof) in enumerate(
        zip(simulation["revenues"], simulation["costs"], simulation["profits"]), start=1
    ):
        print(
            f"Sim{i}: Revenue={fmt(rev)}, Cost={fmt(cost)}, Profit={fmt(prof)}"
        )
    print(
        f"E_profit = (P1 + ... + P5) / 5 = {fmt(simulation['expected_profit'])}"
    )
    print(
        "Var = (1/5) * sum((Pi - E_profit)^2) =",
        fmt(simulation["variance"]),
    )
    print(f"Std Dev = sqrt(Var) = {fmt(simulation['std_dev'])}")

    print("\nSTEP 3: Financial Agent")
    print("# Total Cost = 0.7 * Revenue, Profit = Revenue - Total Cost")
    print(f"Total Cost = {fmt(financial['total_cost'])}")
    print(f"Profit = {fmt(financial['profit'])}")
    print(f"ROI = (Profit / Investment) * 100 = {fmt(financial['roi'])}%")
    print(f"Payback = Investment / Profit = {fmt(financial['payback'])}")

    print("\nSTEP 4: Risk Agent")
    print("# Financial Risk = Variance / max(Variance)")
    print(f"Financial Risk = {fmt(risk['financial_risk'])}")
    print(f"Market Risk (Competition) = {fmt(risk['market_risk'])}")
    print(f"Operational Risk = {fmt(risk['operational_risk'])}")
    print(
        "Risk Score = 0.4*Financial + 0.3*Market + 0.3*Operational =",
        fmt(risk["risk_score"]),
    )

    print("\nSTEP 5: Decision Agent (AHP + TOPSIS)")
    print("# Weights = [0.35, 0.25, 0.20, 0.20]")
    print(
        "Vector V = [profit_norm, demand_norm, competition_norm, risk_norm] =",
        [
            fmt(decision["profit_norm"]),
            fmt(decision["demand_norm"]),
            fmt(decision["competition_norm"]),
            fmt(decision["risk_norm"]),
        ],
    )
    print(
        "D+ =",
        fmt(decision["d_plus"]),
        "D- =",
        fmt(decision["d_minus"]),
    )
    print(
        "Decision Score C = D- / (D+ + D-) =",
        fmt(decision["decision_score"]),
    )

    print("\nSTEP 6: RAMDA Final")
    print("# RAMDA = (E_profit * P_success * C) / (1 + 0.5 * Var)")
    print(f"RAMDA = {fmt(ramda)}")
    print(f"FINAL DECISION: {final_decision}")

    results.append(
        {
            "Scenario_ID": scenario["Scenario_ID"],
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
            "ROI": financial["roi"],
            "Payback": financial["payback"],
            "Risk_Score": risk["risk_score"],
            "Decision_Score": decision["decision_score"],
            "RAMDA_Score": ramda,
            "Final_Decision": final_decision,
        }
    )


df = pd.DataFrame(results)

# Round for presentation (2-4 decimals)
df = df.round(4)

csv_path = "demo_ramda_results.csv"
df.to_csv(csv_path, index=False)

print("\nCSV saved to:", csv_path)
