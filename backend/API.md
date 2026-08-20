# RAMDA AI Decision Support — API Documentation

The FastAPI backend is a **thin, pure wrapper** around the existing Python
multi-agent system. It performs **no calculations** of its own — every number
is produced by the original agents (`PredictionAgent`, `SimulationAgent`,
`FinancialAgent`, `RiskAgent`, `DecisionAgent`, `RAMDAAgent`, `StrategyAgent`,
`ExplainabilityAgent`) exactly as the Streamlit dashboard does.

## Base URL

```
http://127.0.0.1:8000
```

## Endpoints

### `GET /`  — Health check

Returns a simple status object.

**Response `200 OK`**

```json
{
  "status": "ok",
  "message": "RAMDA API is running."
}
```

---

### `GET /api/health` — Health check (API namespace)

Same payload as `GET /`.

---

### `GET /api/options/cities` — City options

Returns the same city list the Streamlit dashboard uses (derived from the
datasets in `datasets/`).

**Response `200 OK`**

```json
["Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai", "Pune"]
```

---

### `GET /api/options/cuisines` — Cuisine options

Returns the cuisine list used by the Streamlit dashboard.

**Response `200 OK`**

```json
["Chinese", "Fast Food", "Indian", "Italian", "North Indian", "South Indian"]
```

---

### `POST /api/analyze` — Run the full multi-agent assessment

Runs the complete pipeline (Prediction → Simulation → Financial → Risk →
Decision → RAMDA → Strategy → Explainability) and returns the identical
outputs the Streamlit app produces.

#### Request body

| Field          | Type    | Description                          | Constraints        |
|----------------|---------|--------------------------------------|--------------------|
| `capacity`     | integer | Seating capacity (number of seats)   | `≥ 1`              |
| `avg_spend`    | number  | Average meal price in INR            | `> 0`              |
| `footfall`     | integer | Expected footfall per day            | `≥ 1`              |
| `competition`  | string  | Competition level                    | `Low \| Medium \| High` |
| `city`         | string  | City / location label                | non-empty          |
| `cuisine`      | string  | Cuisine type                         | non-empty          |
| `investment`   | number  | Total investment in INR              | `> 0`              |

**Example request**

```json
{
  "capacity": 50,
  "avg_spend": 250,
  "footfall": 100,
  "competition": "Medium",
  "city": "Bangalore",
  "cuisine": "Indian",
  "investment": 1000000
}
```

#### Response `200 OK`

Returns a `BusinessAssessmentResponse` object with the following top-level
keys:

| Key              | Description                                                                 |
|------------------|-----------------------------------------------------------------------------|
| `input`          | Echo of the request inputs.                                                 |
| `prediction`     | Revenue & success probability from the trained ML models.                   |
| `simulation`     | Monte Carlo profit distribution, variance, std-dev, profit probability.     |
| `financial`      | Total cost, fixed/variable cost, ROI, payback period, annual profit.        |
| `risk`           | Financial, market, operational risk scores + overall risk level.            |
| `decision`       | AHP weights, TOPSIS D⁺/D⁻, decision score, verdict.                         |
| `ramda`          | RAMDA score, decision, confidence, normalized components, λ.                  |
| `strategy`       | Pricing, branding, promotion, differentiation, expansion, operational insight.|
| `explainability` | SHAP top features for revenue & success + natural-language explanation.     |
| `executive`      | Convenience aggregate (decision, RAMDA score, KPIs) for the dashboard.      |

**Example response (abbreviated)**

```json
{
  "input": { "capacity": 50, "avg_spend": 250, "footfall": 100, "competition": "Medium", "city": "Bangalore", "cuisine": "Indian", "investment": 1000000 },
  "prediction": {
    "location_category": "Tier-1",
    "raw_predicted_revenue": 12.5,
    "model_success_probability": 0.82,
    "vote_summary": { "total_trees": 100, "success_votes": 82, "failure_votes": 18, "success_probability": 0.82 },
    "raw_success_vote_probability": 0.82,
    "sensitivity": [ /* ... */ ],
    "predicted_revenue": 125000.0,
    "success_probability": 0.82,
    "predicted_revenue_in_inr": 125000.0
  },
  "simulation": {
    "expected_profit": 45000.0,
    "variance": 9000000.0,
    "std_dev": 3000.0,
    "profit_probability": 0.91,
    "normalized_variance": 0.12,
    "normalized_std_dev": 0.08,
    "num_simulations": 1000,
    "histogram_bins": [ /* ... */ ],
    "histogram_counts": [ /* ... */ ]
  },
  "financial": {
    "total_cost": 80000.0,
    "fixed_cost": 32000.0,
    "variable_cost": 48000.0,
    "roi": 55.0,
    "payback_period": 2.2,
    "annual_profit": 540000.0
  },
  "risk": {
    "financial_risk": 0.31,
    "market_risk": 0.6,
    "operational_risk": 0.5,
    "risk_score": 0.45,
    "risk_level": "Medium"
  },
  "decision": {
    "profit_norm": 0.78,
    "demand_norm": 0.65,
    "competition_norm": 0.4,
    "risk_norm": 0.55,
    "weights": [0.35, 0.25, 0.25, 0.15],
    "D_plus": 0.22,
    "D_minus": 0.31,
    "decision_score": 0.58,
    "decision": "INVEST"
  },
  "ramda": {
    "expected_profit": 45000.0,
    "profit_norm": 0.78,
    "success_probability": 0.82,
    "decision_score": 0.58,
    "variance": 9000000.0,
    "normalized_variance": 0.12,
    "lambda_used": 0.5,
    "ramda_score": 0.612,
    "decision": "INVEST",
    "confidence": "High",
    "E_norm": 0.78,
    "Var_norm": 0.12
  },
  "strategy": {
    "pricing_strategy": "...",
    "pricing_reason": "...",
    "branding_strategy": "...",
    "branding_reason": "...",
    "promotional_strategy": "...",
    "promotional_reason": "...",
    "differentiation_strategy": "...",
    "differentiation_reason": "...",
    "expansion_strategy": "...",
    "expansion_reason": "...",
    "operational_insight": "...",
    "strategy_confidence": "High",
    "strategic_summary": "...",
    "action_priority": "High"
  },
  "explainability": {
    "revenue": {
      "prediction": 125000.0,
      "top_features": [ { "feature": "Footfall_per_Day", "shap_value": 0.12, "impact": "Positive" } ],
      "explainer_type": "TreeExplainer",
      "feature_count": 10
    },
    "success": {
      "prediction": 0.82,
      "top_features": [ { "feature": "Competition", "shap_value": -0.08, "impact": "Negative" } ],
      "explainer_type": "TreeExplainer",
      "feature_count": 10
    },
    "text_explanation": "..."
  },
  "executive": {
    "decision": "INVEST",
    "ramda_score": 0.612,
    "predicted_revenue": 125000.0,
    "expected_profit": 45000.0,
    "roi": 55.0,
    "success_probability": 0.82,
    "risk_score": 0.45,
    "risk_level": "Medium",
    "confidence": "High",
    "payback_period": 2.2,
    "decision_score": 0.58,
    "total_cost": 80000.0,
    "profit_probability": 0.91,
    "utilization": 2.0
  }
}
```

#### Error responses

| Status | Meaning                                                                 |
|--------|-------------------------------------------------------------------------|
| `422`  | Validation error — a required field is missing or out of range.         |
| `500`  | Internal error — the pipeline raised an exception (detail in `detail`). |

## Auto-generated docs

FastAPI serves interactive documentation automatically:

- **Swagger UI** → `http://127.0.0.1:8000/docs`
- **ReDoc** → `http://127.0.0.1:8000/redoc`
- **OpenAPI JSON** → `http://127.0.0.1:8000/openapi.json`

## CORS

The API is configured to accept requests from the Vite dev server
(`http://localhost:5173`) and the production preview server
(`http://localhost:4173`).
</arg_value>
</write_to_file></tool_call>