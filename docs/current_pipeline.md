# Current Pipeline Documentation (Baseline)

This document captures the state of the system **before** the Prediction Agent refactor.
It describes the architecture, execution flow, agent sequence, input/output pipelines,
model files, datasets, equations, and dependencies as they exist at the baseline commit.

---

## 1. Current Architecture

The system is a **multi-agent pipeline** of 7 agents orchestrated in `app.py`:

```
User Input (Capacity, Avg Spend, Footfall, Competition, City, Cuisine, Investment)
      ↓
Prediction Agent (embedded in app.py; RandomForestRegressor + HistGradientBoostingClassifier)
      ↓
Simulation Agent (MonteCarloSimulator)
      ↓
Financial Agent (FinancialAgent)
      ↓
Risk Agent (RiskAgent)
      ↓
Decision Agent (DecisionAgent - AHP + TOPSIS)
      ↓
RAMDA Agent (RAMDAAgent)
      ↓
Strategy Agent (StrategyAgent)
      ↓
Dashboard (Streamlit)
```

### Key Architectural Facts

- **Prediction logic is embedded in `app.py`** — there is no `src/prediction_agent.py`.
- All prediction, sensitivity, and feature-alignment functions live in the Streamlit application file.
- The trained models are loaded from joblib artifacts in `models/`.
- The dashboard renders both an executive view and an analytics workspace with per-agent tabs.

---

## 2. Execution Flow

1. `app.py` → `main()` → `st.set_page_config` → `apply_dashboard_styles()` → `render_top_navbar()`
2. Check model files exist (`models/revenue_model.pkl`, `models/success_model.pkl`).
3. Load reference data (`datasets/final_business_dataset.csv`), city options, cuisine options.
4. Initialize scenario state from session defaults (medians from reference dataset).
5. `build_input_row()` → `add_engineered_features()` → `reindex(columns=FEATURE_COLUMNS)`.
6. `load_model_artifacts()` → `align_input_to_artifact_feature_order()` for both models.
7. Transform inputs via preprocessors → `validate_transformed_feature_count()`.
8. Predict raw revenue + success probability.
9. `generate_footfall_sensitivity_df()` → footfall grid 20–200.
10. `monotonic_footfall_adjustment()` → isotonic + elasticity blending (revenue: elasticity=0.9, trend_weight=0.75; success: elasticity=1.0, trend_weight=0.05).
11. `interpolate_curve_value()` → smoothed revenue & probability at selected footfall.
12. Convert revenue lakh → INR (`× 100000`).
13. `MonteCarloSimulator.simulate()` → expected profit, variance, std dev, profit probability.
14. `FinancialAgent.evaluate()` → total cost, fixed cost, variable cost, ROI, payback.
15. `RiskAgent.assess()` → financial/market/operational risk, risk score, risk level.
16. `DecisionAgent.evaluate()` → normalized criteria, TOPSIS D+/D−, decision score.
17. `RAMDAAgent.evaluate()` → RAMDA score, INVEST/DO NOT INVEST, confidence.
18. `StrategyAgent.generate_strategy()` → 5 strategies + operational insight + action priority.
19. Render executive dashboard or analytics page.

---

## 3. Agent Sequence

| Order | Agent | Class / Module | Inputs | Outputs |
|-------|-------|----------------|--------|---------|
| 1 | Prediction | Embedded in `app.py` | Capacity, Avg_Spend, Footfall_per_Day, Competition, Location, Cuisine | Raw revenue (Rs lakh), success probability, vote summary, sensitivity curve |
| 2 | Simulation | `MonteCarloSimulator` (`src/simulation_agent.py`) | Predicted revenue (INR), competition | Expected profit, variance, std dev, profit probability |
| 3 | Financial | `FinancialAgent` (`src/financial_agent.py`) | Revenue, expected profit, investment | Total cost, fixed/variable cost, ROI, payback |
| 4 | Risk | `RiskAgent` (`src/risk_agent.py`) | std_dev, expected profit, roi, competition, capacity, footfall | Financial/market/operational risk, risk score, level |
| 5 | Decision | `DecisionAgent` (`src/decision_agent.py`) | Expected profit, success probability, competition, risk score | Profit/demand/competition/risk norms, D+ D−, decision score |
| 6 | RAMDA | `RAMDAAgent` (`src/ramda_agent.py`) | Expected profit, success probability, decision score, variance, risk score, roi | RAMDA score, decision, confidence |
| 7 | Strategy | `StrategyAgent` (`src/strategy_agent.py`) | All upstream outputs | Pricing/branding/promotional/differentiation/expansion strategies, action priority |

---

## 4. Input Pipeline

### User Inputs (from `app.py` `render_scenario_form`)

| Input | Widget | Range (dataset bounds) |
|-------|--------|------------------------|
| Capacity | `st.number_input` | dataset min–max (20–199) |
| Average Spend | `st.number_input` | dataset min–max (10–1011.72) |
| Footfall | `st.number_input` | dataset min–max (10–300) |
| Competition | `st.selectbox` | Low / Medium / High |
| Location (City) | `st.selectbox` | city options loaded from datasets |
| Cuisine | `st.selectbox` | cuisine options loaded from dataset + common set |
| Investment (₹) | `st.number_input` | ≥ 100,000 |

### Input Transformation

1. `map_location_to_category(city)` — normalizes city text (title case).
2. `add_engineered_features(df)` — coerces numerics, strips strings, fills blanks.
3. `reindex(columns=FEATURE_COLUMNS)` — `["Capacity", "Avg_Spend", "Footfall_per_Day", "Competition", "Location", "Cuisine"]`.
4. `align_input_to_artifact_feature_order()` — reorders to each artifact's trained `feature_columns`.
5. Preprocessor transform (ColumnTransformer: SimpleImputer median → numeric; SimpleImputer most_frequent → OneHotEncoder → categorical).

---

## 5. Output Pipeline

### Model-Level Outputs

| Output | Production location |
|--------|---------------------|
| Raw predicted revenue (Rs lakh/month) | `app.py:main()` — `revenue_artifact["model"].predict(...)` |
| Model success probability | `app.py:get_success_probability()` |
| Forest vote summary | `app.py:get_vote_summary()` |
| Raw success vote probability | `vote_summary["success_probability"]` |
| Sensitivity DataFrame | `app.py:generate_footfall_sensitivity_df()` |
| Smoothed revenue | `interpolate_curve_value(revenue smoothed)` |
| Smoothed success probability | `interpolate_curve_value(success smoothed)` |
| Revenue in INR | `predicted_revenue × 100000` |

### Agent-Level Outputs

| Output | Agent |
|--------|-------|
| Expected profit, variance, std dev, profit probability | Simulation |
| Total cost, fixed/variable cost, ROI, payback | Financial |
| Financial/market/operational risk, risk score, risk level | Risk |
| Profit/demand/competition/risk norms, D+ D−, decision score | Decision |
| RAMDA score, decision, confidence | RAMDA |
| Strategies, operational insight, action priority | Strategy |

---

## 6. Model Files Used

| Model | Path | Type | Key Parameters |
|-------|------|------|----------------|
| Revenue model | `models/revenue_model.pkl` | RandomForestRegressor | 300 trees, max_depth=30, min_samples_split=4, min_samples_leaf=2, max_features=0.75, n_features_in=212 |
| Success model | `models/success_model.pkl` | HistGradientBoostingClassifier | learning_rate=0.05, max_iter=500, max_depth=10, min_samples_leaf=12, l2_regularization=0.1, class_weight=balanced, n_features_in=214 |

### Metrics (from `outputs/metrics.txt`)

- **Regression (RandomForestRegressor)**: MAE=0.0271, RMSE=0.1461, R²=0.9970
- **Classification (HistGradientBoostingClassifier)**: Accuracy=0.9345, Precision=0.9248, Recall=0.9459, F1=0.9352

---

## 7. Dataset Used

| Dataset | Path | Role |
|---------|------|------|
| Master dataset | `datasets/final_business_dataset.csv` | Training/reference dataset (36,936 rows × 8 columns) |
| Zomato source | `datasets/enhanced_zomato_dataset_clean.csv` | Source for city options |
| Indian restaurants source | `datasets/indian_restaurants.csv` | Source for city options |
| Restaurant data source | `datasets/restaurant_data.csv` | Original dataset (legacy feature engineering) |

### Master Dataset Columns

```
Capacity, Avg_Spend, Footfall_per_Day, Competition, Monthly_Revenue_L, Success, Location, Cuisine
```

---

## 8. Current Equations

### Simulation Agent
- `Revenue_i ~ N(μ_R, σ_R)` with `σ_R = max(rev_unc × μ_R, 0.05 × μ_R)`
- `Cost_i ~ N(μ_C, σ_C)` with `μ_C = cost_ratio × μ_R`, `σ_C = cost_unc × μ_C`
- `Profit_i = Revenue_i - Cost_i`
- `E(Profit) = (1/N) Σ Profit_i`
- `Var(Profit) = (1/N) Σ (Profit_i - E)²`
- `Profit_Probability = count(Profit_i > 0) / N`
- `Normalized_Variance = log1p(Variance)`
- `Normalized_StdDev = StdDev / max(|E(Profit)|, 1e-6)`

### Financial Agent
- `TotalCost = Revenue - Profit`
- `FixedCost = 0.4 × TotalCost`
- `VariableCost = 0.6 × TotalCost`
- `ROI = (Profit/Investment) × 100`
- `Payback = Investment/(Profit × 12)`

### Risk Agent
- `FinancialRisk = min(σ/Profit, 1)` (or 1.0 if profit ≤ 0)
- `MarketRisk`: High→1.0, Medium→0.6, Low→0.3
- `OperationalRisk`: util < 0.5→0.8; 0.5–0.8→0.5; > 0.8→0.3
- `RiskScore = 0.4×Financial + 0.35×Market + 0.25×Operational`

### Decision Agent (AHP + TOPSIS)
- `Profit_norm = min(Profit/MaxProfit, 1)`
- `Demand_norm = P_success`
- `Competition_norm`: Low→1.0, Medium→0.6, High→0.3
- `Risk_norm = 1 - RiskScore`
- Weights: `[0.35, 0.25, 0.20, 0.20]`
- `D⁺ = √(Σ wᵢ(Vᵢ - 1)²)`
- `D⁻ = √(Σ wᵢ(Vᵢ - 0)²)`
- `C = D⁻/(D⁺ + D⁻)`

### RAMDA Agent
- `E_norm = log1p(Profit)/log1p(1,000,000)`
- `Var_norm = log1p(Variance)/log1p(1e9)` clipped [0,1]
- `RAMDA = (E_norm × P_success × C)/(1 + λ × Var_norm)` with `λ = 0.08`
- Quality-fail thresholds: profit < 150,000 OR roi < 15 OR success < 0.6 OR decision < 0.55 OR risk > 0.75 → score 0, DO NOT INVEST
- Multiplier 0.8 applied when `decision < 0.5`
- Override: profit > 300,000 AND decision < 0.4 AND ramda < 0.1 → ramda = 0.1, INVEST

### Dashboard Sensitivity Adjustment
- `Trend = anchor_value × (footfall/anchor_footfall)^elasticity`
  - Revenue: anchor_footfall=100.0, elasticity=0.9, trend_weight=0.75
  - Success: anchor_footfall=100.0, elasticity=1.0, trend_weight=0.05
- `Blended = (1 - weight) × raw + weight × trend`
- `Smoothed = IsotonicRegression(increasing=True, out_of_bounds="clip").fit_transform(blended)`
- Success smoothed clipped to [0, 1]

---

## 9. Dependencies

### Runtime Dependencies (`requirements.txt`)

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
joblib>=1.3
matplotlib>=3.7
jupyter>=1.0
streamlit>=1.30
```

### Module Dependency Graph

```
app.py
 ├── src.dashboard_utils
 ├── src.data_preprocessing
 ├── src.decision_agent
 ├── src.evaluate
 ├── src.financial_agent
 ├── src.ramda_agent
 ├── src.risk_agent
 ├── src.simulation_agent
 ├── src.strategy_agent
 └── src.utils

src/train_regression.py
 ├── src.data_preprocessing
 ├── src.evaluate
 └── src.utils

src/train_classification.py
 ├── src.data_preprocessing
 ├── src.evaluate
 └── src.utils

src/sanity_test.py
 ├── src.dashboard_utils
 ├── src.data_preprocessing
 └── src.utils

full_system_test.py
 ├── src.data_preprocessing
 ├── src.decision_agent
 ├── src.financial_agent
 ├── src.ramda_agent
 ├── src.risk_agent
 ├── src.simulation_agent
 ├── src.strategy_agent
 └── src.utils

sanity_test_simulation.py
 ├── src.data_preprocessing
 ├── src.simulation_agent
 └── src.utils
```

---

## 10. Notes

- `src/feature_engineering.py` is unused legacy code (not imported by any current module).
- `app.py:render_dashboard_section` is defined but never called from `main()`.
- `src/risk_agent.py:assess()` accepts a `roi` parameter but does not use it (`_ = roi`).
- No TODOs/FIXMEs/stubs/placeholders found in any Python file (searched `TODO|FIXME|XXX|HACK|placeholder|stub|NotImplemented|pass`).