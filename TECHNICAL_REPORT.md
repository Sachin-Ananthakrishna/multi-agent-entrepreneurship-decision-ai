# COMPLETE TECHNICAL REPORT: Multi-Agent AI Framework for Entrepreneurial Decision Support

**Project**: Engineering Major Project  
**Repository**: `multi-agent-entrepreneurship-decision-ai`  
**Date of Analysis**: 8/6/2026  
**Scope**: Full recursive analysis of every source file, configuration file, dataset, documentation file, and module in the project.

---

## PART 1: PROJECT OVERVIEW

### What the Project Does

This is a **multi-agent AI framework** that predicts restaurant business feasibility, simulates financial uncertainty, assesses risk, computes an investment decision score, and generates strategic recommendations. It is exposed through a **Streamlit web dashboard** (`app.py`) and validated through multiple automated test suites.

### Overall Objective

To support entrepreneurial decision-making for restaurant ventures by combining:

1. **Machine learning prediction** (revenue regression + success classification)
2. **Monte Carlo simulation** (profit uncertainty)
3. **Financial analysis** (ROI, payback, cost structure)
4. **Risk assessment** (financial, market, operational)
5. **Multi-criteria decision making** (AHP weights + TOPSIS)
6. **RAMDA scoring** (proprietary final investment score)
7. **Rule-based strategy generation**

### Problem It Solves

Entrepreneurs lack a data-driven, transparent, and probabilistic framework to evaluate restaurant business viability. This system replaces gut-feel decisions with a reproducible pipeline that quantifies revenue, profit, risk, and investment attractiveness.

### Architecture

The system is a **pipeline of 7 agents** orchestrated in `app.py`:

```
User Input (Capacity, Avg Spend, Footfall, Competition, City, Cuisine, Investment)
      ↓
Prediction Agent (RandomForestRegressor + HistGradientBoostingClassifier)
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

### Data Flow Through the System

1. User inputs a restaurant scenario via the Streamlit form.
2. Inputs are normalized (`map_location_to_category`), engineered (`add_engineered_features`), and aligned to model feature order.
3. The **revenue model** (RandomForestRegressor, 300 trees, 212 features) predicts monthly revenue in Rs lakh.
4. The **success model** (HistGradientBoostingClassifier, 214 features) predicts success probability.
5. A **footfall sensitivity curve** is generated (footfall 20–200) and smoothed with isotonic regression + elasticity blending.
6. The smoothed revenue is converted to INR and fed to the **Monte Carlo simulator** (1000 iterations, normal distributions).
7. The simulator produces expected profit, variance, std dev, and profit probability.
8. The **FinancialAgent** computes total cost, fixed/variable cost split, ROI, and payback period.
9. The **RiskAgent** computes financial, market, and operational risk components and a weighted risk score.
10. The **DecisionAgent** normalizes criteria, applies AHP weights [0.35, 0.25, 0.20, 0.20], and computes TOPSIS decision score.
11. The **RAMDAAgent** computes the final RAMDA score and INVEST/DO NOT INVEST decision.
12. The **StrategyAgent** generates 5 strategy recommendations + operational insight + action priority.
13. Results are rendered in the Streamlit dashboard (executive view or analytics workspace).

### Execution Pipeline (Start to Finish)

1. `app.py` → `main()` → `st.set_page_config` → `apply_dashboard_styles()` → `render_top_navbar()`
2. Check model files exist → load reference data → load city/cuisine options → init scenario state
3. `build_input_row()` → `add_engineered_features()` → `reindex(columns=FEATURE_COLUMNS)`
4. `load_model_artifacts()` → `align_input_to_artifact_feature_order()` for both models
5. Transform inputs via preprocessors → `validate_transformed_feature_count()`
6. Predict raw revenue + success probability → `generate_footfall_sensitivity_df()` → `save_sensitivity_plot()`
7. `interpolate_curve_value()` for smoothed revenue/probability → convert to INR
8. `MonteCarloSimulator.simulate()` → `FinancialAgent.evaluate()` → `RiskAgent.assess()`
9. `DecisionAgent.evaluate()` → `RAMDAAgent.evaluate()` → `StrategyAgent.generate_strategy()`
10. Render dashboard or analytics page

---

## PART 2: FOLDER STRUCTURE

```
Engineering Major Project
│
├── .gitattributes                          # Git LFS config for model files
├── app.py                                  # Main Streamlit application (3003 lines)
├── AUDIT_FIXES_SUMMARY.md                  # Dataset engineering audit documentation
├── README.md                               # Project documentation
├── requirements.txt                        # Python dependencies
├── demo_calculations.py                    # Standalone RAMDA demo (2 scenarios)
├── demo_ramda_results.csv                  # Output of demo_calculations.py
├── full_system_test.py                     # End-to-end system validation (30 scenarios)
├── full_system_test_results.csv            # Output of full_system_test.py
├── sanity_test_simulation.py               # Simulation-specific sanity test
├── simulation_sanity_test.csv              # Output of sanity_test_simulation.py
├── ramda_demo_scenarios.csv                # RAMDA demo scenario results
│
├── datasets/
│   ├── enhanced_zomato_dataset_clean.csv   # Source dataset 1 (Zomato, 26 cols)
│   ├── final_business_dataset.csv          # Master dataset (36,936 rows × 8 cols)
│   ├── indian_restaurants.csv              # Source dataset 2 (11 cols)
│   └── restaurant_data.csv                 # Source dataset 3 (17 cols)
│
├── models/
│   ├── revenue_model.pkl                   # Trained RandomForestRegressor artifact
│   └── success_model.pkl                   # Trained HistGradientBoostingClassifier artifact
│
├── notebooks/
│   └── exploration.ipynb                   # Initial data exploration (3 cells)
│
├── outputs/
│   ├── classification_split_audit.txt      # Footfall split audit
│   ├── feature_importance.png              # Combined importance plot
│   ├── feature_order_classification.txt    # Classification feature order audit
│   ├── feature_order_regression.txt        # Regression feature order audit
│   ├── final_dataset_summary.txt           # Dataset statistics
│   ├── footfall_importance.txt             # Footfall importance values
│   ├── metrics.txt                         # Model performance metrics
│   ├── model_comparison.txt                # RF vs HGB comparison
│   ├── processed_classification.npz        # Classification train/test arrays
│   ├── processed_regression.npz            # Regression train/test arrays
│   ├── sanity_test_chart.png               # Failed scenarios chart
│   ├── sanity_test_results.csv             # Sanity test results
│   ├── sensitivity_analysis.csv            # Footfall sensitivity data
│   └── sensitivity_analysis.png            # Footfall sensitivity plot
│
├── ramda_demonstration/
│   ├── dataset.csv                         # Generated demo dataset (50 rows)
│   ├── ramda_demo.py                       # Standalone RAMDA demo script
│   └── results.csv                         # Demo results
│
└── src/
    ├── build_master_dataset.py             # Dataset fusion & engineering
    ├── dashboard_utils.py                  # Dashboard helper functions
    ├── data_preprocessing.py               # Preprocessing, feature pipeline
    ├── decision_agent.py                   # AHP + TOPSIS decision agent
    ├── evaluate.py                         # Model evaluation metrics
    ├── feature_engineering.py              # Legacy feature engineering
    ├── financial_agent.py                  # Cost/ROI/payback agent
    ├── ramda_agent.py                      # RAMDA scoring agent
    ├── risk_agent.py                       # Risk assessment agent
    ├── sanity_test.py                      # Automated sanity testing
    ├── simulation_agent.py                 # Monte Carlo simulator
    ├── strategy_agent.py                   # Rule-based strategy generator
    ├── train_classification.py             # Classification model training
    ├── train_regression.py                 # Regression model training
    └── utils.py                            # Model artifact I/O helpers
```

### Folder Purposes

- **`datasets/`**: Raw and processed data sources. `final_business_dataset.csv` is the master training dataset.
- **`models/`**: Serialized trained model artifacts (joblib).
- **`notebooks/`**: Jupyter exploration notebook (initial data checks only).
- **`outputs/`**: All generated artifacts: metrics, plots, processed arrays, audit logs.
- **`ramda_demonstration/`**: Standalone demo of the RAMDA pipeline with a synthetic dataset.
- **`src/`**: All source code modules (agents, training, preprocessing, utilities).

---

## PART 3: FILE-BY-FILE ANALYSIS

### `app.py` (3003 lines) — Main Streamlit Application

- **Purpose**: Web dashboard orchestrating the full multi-agent pipeline.
- **Classes**: None (all functions).
- **Functions**: `load_reference_data`, `_normalize_city_label`, `load_city_options`, `load_cuisine_options`, `load_model_artifacts`, `load_processed_arrays`, `validate_transformed_feature_count`, `get_success_probability`, `get_success_probability_vector`, `get_vote_summary`, `build_input_row`, `align_input_to_artifact_feature_order`, `build_encoded_input_debug_df`, `generate_footfall_sensitivity_df`, `save_sensitivity_plot`, `apply_dashboard_styles`, `render_metric_card`, `format_revenue_lakh`, `format_revenue_rupees_monthly`, `format_inr`, `assess_risk_level`, `render_top_navbar`, `init_scenario_state`, `build_scenario_from_state`, `render_scenario_form`, `render_kpi_grid`, `render_strategy_cards`, `render_executive_dashboard`, `render_analytics_page`, `compute_model_metrics`, `render_prediction_section`, `render_simulation_detail_section`, `render_financial_analysis_section`, `render_risk_analysis_section`, `render_decision_analysis_section`, `render_ramda_analysis_section`, `render_strategy_section`, `render_model_summary`, `render_dashboard_section`, `main`.
- **Inputs**: User scenario (capacity, avg spend, footfall, competition, city, cuisine, investment).
- **Outputs**: Streamlit dashboard with KPIs, charts, strategy cards, analytics tabs.
- **Dependencies**: `src.dashboard_utils`, `src.data_preprocessing`, `src.decision_agent`, `src.evaluate`, `src.financial_agent`, `src.ramda_agent`, `src.risk_agent`, `src.simulation_agent`, `src.strategy_agent`, `src.utils`, `altair`, `matplotlib`, `numpy`, `pandas`, `streamlit`, `sklearn.tree`.
- **Called by**: None (entry point).
- **Calls**: All agent modules, dashboard_utils, data_preprocessing, evaluate, utils.
- **Status**: **Complete**.

### `src/data_preprocessing.py` (296 lines)

- **Purpose**: Data loading, validation, feature engineering, preprocessing pipeline, train/test splitting.
- **Classes**: `PreprocessedData` (dataclass).
- **Functions**: `load_dataset`, `validate_required_columns`, `map_location_to_category`, `add_engineered_features`, `build_modeling_dataframe`, `add_success_column`, `build_preprocessor`, `_to_dense_array`, `extract_feature_names`, `save_processed_features`, `_prepare_train_test_data`, `prepare_regression_data`, `prepare_classification_data`.
- **Constants**: `FEATURE_COLUMNS`, `NUMERIC_COLUMNS`, `CATEGORICAL_COLUMNS`, `TARGET_COLUMN`, `SUCCESS_COLUMN`, `RANDOM_STATE`, `DEFAULT_TEST_SIZE`.
- **Inputs**: Dataset CSV path.
- **Outputs**: `PreprocessedData` with train/test arrays, preprocessor, feature names.
- **Dependencies**: `numpy`, `pandas`, `sklearn.compose`, `sklearn.impute`, `sklearn.model_selection`, `sklearn.pipeline`, `sklearn.preprocessing`.
- **Called by**: `train_regression.py`, `train_classification.py`, `app.py`, `sanity_test.py`, `full_system_test.py`, `sanity_test_simulation.py`.
- **Calls**: None (self-contained).
- **Status**: **Complete**.

### `src/feature_engineering.py` (30 lines)

- **Purpose**: Legacy feature engineering for the original `restaurant_data.csv` schema.
- **Classes**: None.
- **Functions**: `add_engineered_features`.
- **Inputs**: DataFrame with `Weekend Reservations`, `Weekday Reservations`, `Seating Capacity`, `Social Media Followers`, `Marketing Budget`.
- **Outputs**: DataFrame with `Total Reservations`, `Reservations per Seat`, `Digital Reach Score`.
- **Dependencies**: `numpy`, `pandas`.
- **Called by**: **Not called by any current module** (legacy/unused).
- **Calls**: None.
- **Status**: **Complete but unused** (legacy).

### `src/utils.py` (48 lines)

- **Purpose**: Model artifact I/O and metrics writing.
- **Classes**: None.
- **Functions**: `ensure_directory`, `save_model_artifact`, `load_model_artifact`, `write_metrics_section`.
- **Inputs**: Paths, artifact dicts, metrics dicts.
- **Outputs**: Files on disk.
- **Dependencies**: `joblib`, `pathlib`.
- **Called by**: `train_regression.py`, `train_classification.py`, `app.py`, `sanity_test.py`, `full_system_test.py`, `sanity_test_simulation.py`.
- **Calls**: None.
- **Status**: **Complete**.

### `src/dashboard_utils.py` (324 lines)

- **Purpose**: Dashboard helper functions for tree insights, monotonic smoothing, feature importance, and interpolation.
- **Classes**: None.
- **Functions**: `to_dense_array`, `format_inr_lakh`, `get_sample_tree_indices`, `build_input_summary`, `regression_tree_insights`, `classification_tree_insights`, `classification_forest_vote_summary`, `classification_forest_vote_probability_vector`, `enforce_monotonic_increasing`, `monotonic_footfall_adjustment`, `interpolate_curve_value`, `feature_contribution_proxy`, `feature_importance_dataframe`, `get_split_info`, `get_forest_max_depth`.
- **Inputs**: Models, transformed arrays, feature names, importances.
- **Outputs**: DataFrames, arrays, formatted strings.
- **Dependencies**: `numpy`, `pandas`, `sklearn.isotonic.IsotonicRegression`.
- **Called by**: `app.py`, `sanity_test.py`.
- **Calls**: None.
- **Status**: **Complete**.

### `src/evaluate.py` (33 lines)

- **Purpose**: Model evaluation metrics.
- **Classes**: None.
- **Functions**: `evaluate_regression`, `evaluate_classification`.
- **Inputs**: y_true, y_pred.
- **Outputs**: Dict of metrics (MAE/RMSE/R2 or Accuracy/Precision/Recall/F1).
- **Dependencies**: `sklearn.metrics`.
- **Called by**: `train_regression.py`, `train_classification.py`, `app.py`.
- **Calls**: None.
- **Status**: **Complete**.

### `src/train_regression.py` (265 lines)

- **Purpose**: Train and select the best revenue regression model.
- **Classes**: None.
- **Functions**: `log_feature_order`, `tune_random_forest_regressor`, `train_hgb_regressor`, `_model_importances`, `save_feature_importance_plot`, `write_regression_comparison`, `log_footfall_importance`, `train_revenue_model`.
- **Inputs**: `datasets/final_business_dataset.csv`.
- **Outputs**: `models/revenue_model.pkl`, `outputs/processed_regression.npz`, `outputs/metrics.txt`, `outputs/feature_importance.png`, `outputs/feature_order_regression.txt`, `outputs/footfall_importance.txt`, `outputs/model_comparison.txt`.
- **Dependencies**: `matplotlib`, `numpy`, `sklearn.ensemble`, `sklearn.inspection`, `sklearn.model_selection`, `data_preprocessing`, `evaluate`, `utils`.
- **Called by**: None (standalone script).
- **Calls**: `prepare_regression_data`, `evaluate_regression`, `save_model_artifact`, `write_metrics_section`.
- **Status**: **Complete**. Selected model: **RandomForestRegressor** (300 trees, RMSE 0.1461, R² 0.9970).

### `src/train_classification.py` (323 lines)

- **Purpose**: Train and select the best success classification model.
- **Classes**: None.
- **Functions**: `tune_random_forest_classifier`, `train_hgb_classifier`, `_model_importances`, `_plot_importance_on_axis`, `save_combined_feature_importance_plot`, `log_feature_order`, `append_footfall_importance`, `append_classification_comparison`, `train_success_model`.
- **Inputs**: `datasets/final_business_dataset.csv`.
- **Outputs**: `models/success_model.pkl`, `outputs/processed_classification.npz`, `outputs/metrics.txt`, `outputs/feature_importance.png`, `outputs/feature_order_classification.txt`, `outputs/footfall_importance.txt`, `outputs/model_comparison.txt`.
- **Dependencies**: `matplotlib`, `numpy`, `sklearn.ensemble`, `sklearn.inspection`, `sklearn.model_selection`, `data_preprocessing`, `evaluate`, `utils`.
- **Called by**: None (standalone script).
- **Calls**: `prepare_classification_data`, `evaluate_classification`, `save_model_artifact`, `write_metrics_section`, `load_model_artifact`.
- **Status**: **Complete**. Selected model: **HistGradientBoostingClassifier** (F1 0.9352, Accuracy 0.9345).

### `src/build_master_dataset.py` (446 lines)

- **Purpose**: Fuse 3 source datasets into a single master dataset.
- **Classes**: None.
- **Functions**: `normalize_text`, `normalize_location`, `normalize_cuisine`, `minmax_scale`, `scale_to_range`, `infer_cuisine_from_flags`, `load_dataset_1`, `load_dataset_2`, `load_dataset_3`, `build_master_dataframe`, `write_summary`, `main`.
- **Inputs**: `datasets/enhanced_zomato_dataset_clean.csv`, `datasets/indian_restaurants.csv`, `datasets/restaurant_data.csv`.
- **Outputs**: `datasets/final_business_dataset.csv`, `outputs/final_dataset_summary.txt`.
- **Dependencies**: `numpy`, `pandas`.
- **Called by**: None (standalone script).
- **Calls**: None.
- **Status**: **Complete**. Produces 36,936 rows × 8 columns with balanced Success classes.

### `src/simulation_agent.py` (187 lines)

- **Purpose**: Monte Carlo simulation of revenue, cost, and profit uncertainty.
- **Classes**: `MonteCarloSimulator`.
- **Functions**: `__init__`, `simulate`, `plot_profit_distribution`, `_validate_ratio`, `_validate_positive`, `_resolve_uncertainty`.
- **Inputs**: `predicted_revenue` (INR), optional overrides for cost_ratio, num_simulations, uncertainties, competition.
- **Outputs**: Dict with `expected_profit`, `variance`, `std_dev`, `profit_probability`, `normalized_variance`, `normalized_std_dev`, optional distributions.
- **Dependencies**: `numpy`, `logging`, `matplotlib` (lazy import).
- **Called by**: `app.py`, `full_system_test.py`, `sanity_test_simulation.py`.
- **Calls**: None.
- **Status**: **Complete**.

### `src/financial_agent.py` (45 lines)

- **Purpose**: Compute cost structure, ROI, and payback.
- **Classes**: `FinancialAgent`.
- **Functions**: `__init__`, `evaluate`.
- **Inputs**: `predicted_revenue`, `expected_profit`, `investment`.
- **Outputs**: Dict with `total_cost`, `fixed_cost`, `variable_cost`, `roi`, `payback_period`.
- **Dependencies**: None (pure Python).
- **Called by**: `app.py`, `full_system_test.py`.
- **Calls**: None.
- **Status**: **Complete**.

### `src/risk_agent.py` (79 lines)

- **Purpose**: Compute financial, market, and operational risk.
- **Classes**: `RiskAgent`.
- **Functions**: `__init__`, `assess`.
- **Inputs**: `std_dev`, `expected_profit`, `roi`, `competition`, `capacity`, `footfall`.
- **Outputs**: Dict with `financial_risk`, `market_risk`, `operational_risk`, `risk_score`, `risk_level`.
- **Dependencies**: None (pure Python).
- **Called by**: `app.py`, `full_system_test.py`.
- **Calls**: None.
- **Status**: **Complete**. Note: the `roi` parameter is accepted but discarded (`_ = roi`).

### `src/decision_agent.py` (89 lines)

- **Purpose**: Compute decision score using AHP weights and TOPSIS.
- **Classes**: `DecisionAgent`.
- **Functions**: `__init__`, `evaluate`.
- **Inputs**: `expected_profit`, `success_probability`, `competition`, `risk_score`, `max_profit`.
- **Outputs**: Dict with `profit_norm`, `demand_norm`, `competition_norm`, `risk_norm`, `weights`, `D_plus`, `D_minus`, `decision_score`, `decision`.
- **Dependencies**: None (pure Python).
- **Called by**: `app.py`, `full_system_test.py`.
- **Calls**: None.
- **Status**: **Complete**.

### `src/ramda_agent.py` (98 lines)

- **Purpose**: Compute the final RAMDA investment score.
- **Classes**: `RAMDAAgent`.
- **Functions**: `__init__`, `evaluate`.
- **Inputs**: `expected_profit`, `success_probability`, `decision_score`, `variance`, optional `risk_score`, `roi`.
- **Outputs**: Dict with `expected_profit`, `profit_norm`, `success_probability`, `decision_score`, `variance`, `normalized_variance`, `lambda_used`, `ramda_score`, `decision`, `confidence`, `E_norm`, `Var_norm`.
- **Dependencies**: `math`.
- **Called by**: `app.py`, `full_system_test.py`.
- **Calls**: None.
- **Status**: **Complete**.

### `src/strategy_agent.py` (253 lines)

- **Purpose**: Generate deterministic business strategies from agent outputs.
- **Classes**: `StrategyAgent`.
- **Functions**: `generate_strategy`.
- **Inputs**: `expected_profit`, `roi`, `risk_level`, `risk_score`, `final_decision`, `competition`, `avg_spend`, `success_probability`, `capacity`, `footfall`.
- **Outputs**: Dict with `pricing_strategy`, `pricing_reason`, `branding_strategy`, `branding_reason`, `promotional_strategy`, `promotional_reason`, `differentiation_strategy`, `differentiation_reason`, `expansion_strategy`, `expansion_reason`, `operational_insight`, `strategy_confidence`, `strategic_summary`, `action_priority`.
- **Dependencies**: None (pure Python).
- **Called by**: `app.py`, `full_system_test.py`.
- **Calls**: None.
- **Status**: **Complete**.

### `src/sanity_test.py` (539 lines)

- **Purpose**: Automated sanity testing for monotonicity of model outputs.
- **Classes**: `Scenario`, `ScenarioResult` (dataclasses).
- **Functions**: `load_reference_values`, `create_footfall_triplet`, `generate_random_scenarios`, `build_model_input`, `_predict_success_probability`, `predict_for_footfall`, `check_monotonic_status`, `apply_system_adjustments`, `evaluate_scenario`, `save_results`, `save_failed_scenarios_chart`, `print_summary`, `run_sanity_tests`, `parse_args`, `main`.
- **Inputs**: CLI args (`--num-scenarios`, `--seed`, `--probability-tolerance`, `--revenue-tolerance`, `--no-chart`).
- **Outputs**: `outputs/sanity_test_results.csv`, `outputs/sanity_test_chart.png`.
- **Dependencies**: `argparse`, `matplotlib`, `numpy`, `pandas`, `dashboard_utils`, `data_preprocessing`, `utils`.
- **Called by**: None (standalone script).
- **Calls**: `load_model_artifact`, `enforce_monotonic_increasing`, `monotonic_footfall_adjustment`, `map_location_to_category`.
- **Status**: **Complete**.

### `full_system_test.py` (468 lines)

- **Purpose**: End-to-end system validation across 30 scenarios.
- **Classes**: `Scenario` (frozen dataclass).
- **Functions**: `build_input_row`, `predict_scenario`, `generate_scenarios`, `check_monotonic`, `run_full_system_test`.
- **Inputs**: None (uses hardcoded scenario grid).
- **Outputs**: `full_system_test_results.csv`.
- **Dependencies**: `numpy`, `pandas`, `src.data_preprocessing`, `src.decision_agent`, `src.financial_agent`, `src.ramda_agent`, `src.risk_agent`, `src.simulation_agent`, `src.strategy_agent`, `src.utils`.
- **Called by**: None (standalone script).
- **Calls**: All agents.
- **Status**: **Complete**.

### `sanity_test_simulation.py` (349 lines)

- **Purpose**: Simulation-specific sanity test.
- **Classes**: `Scenario`, `ScenarioResult` (dataclasses).
- **Functions**: `build_input_row`, `predict_scenario`, `build_scenarios`, `check_monotonic`, `run_sanity_test`.
- **Inputs**: None (uses hardcoded scenario grid).
- **Outputs**: `simulation_sanity_test.csv`.
- **Dependencies**: `numpy`, `pandas`, `src.data_preprocessing`, `src.simulation_agent`, `src.utils`.
- **Called by**: None (standalone script).
- **Calls**: `load_model_artifact`, `MonteCarloSimulator`.
- **Status**: **Complete**.

### `demo_calculations.py` (394 lines)

- **Purpose**: Standalone RAMDA demo with 2 hand-crafted scenarios.
- **Classes**: None.
- **Functions**: `fmt`, `expected_revenue_lakh`, `prediction_agent`, `simulation_agent`, `financial_agent`, `risk_agent`, `decision_agent`, `ramda_score`.
- **Inputs**: Hardcoded `SCENARIOS` list.
- **Outputs**: `demo_ramda_results.csv` + console printout.
- **Dependencies**: `math`, `numpy`, `pandas`.
- **Called by**: None (standalone script).
- **Calls**: None.
- **Status**: **Complete** (demonstration only).

### `ramda_demonstration/ramda_demo.py` (407 lines)

- **Purpose**: Standalone RAMDA demo with synthetic dataset and real RandomForest models.
- **Classes**: None.
- **Functions**: `fmt`, `generate_dataset`, `encode_features`, `prepare_input`, `prediction_agent`, `simulation_agent`, `financial_agent`, `risk_agent`, `decision_agent`, `ramda_score`, `main`.
- **Inputs**: Hardcoded `INPUT_SCENARIO`.
- **Outputs**: `ramda_demonstration/dataset.csv`, `ramda_demonstration/results.csv`.
- **Dependencies**: `math`, `numpy`, `pandas`, `sklearn.ensemble`, `sklearn.preprocessing`.
- **Called by**: None (standalone script).
- **Calls**: None.
- **Status**: **Complete** (demonstration only).

### `notebooks/exploration.ipynb` (3 cells)

- **Purpose**: Initial data exploration.
- **Status**: **Partially complete** — only 3 cells, initial schema checks only.

---

## PART 4: MODULE RELATIONSHIPS

```
User Input (Streamlit form)
      ↓
app.py: build_input_row()
      ↓
app.py: add_engineered_features() [data_preprocessing.py]
      ↓
app.py: align_input_to_artifact_feature_order()
      ↓
app.py: revenue_artifact["preprocessor"].transform()  [from train_regression.py]
app.py: success_artifact["preprocessor"].transform()  [from train_classification.py]
      ↓
app.py: revenue_artifact["model"].predict()  → Raw Revenue (Rs Lakh)
app.py: get_success_probability()            → Success Probability
      ↓
app.py: generate_footfall_sensitivity_df()   [uses dashboard_utils functions]
      ↓
app.py: interpolate_curve_value()            → Smoothed Revenue & Probability
      ↓
app.py: MonteCarloSimulator.simulate()       [simulation_agent.py]
      ↓
app.py: FinancialAgent.evaluate()            [financial_agent.py]
      ↓
app.py: RiskAgent.assess()                   [risk_agent.py]
      ↓
app.py: DecisionAgent.evaluate()             [decision_agent.py]
      ↓
app.py: RAMDAAgent.evaluate()                [ramda_agent.py]
      ↓
app.py: StrategyAgent.generate_strategy()    [strategy_agent.py]
      ↓
app.py: render_executive_dashboard() / render_analytics_page()
```

**Training pipeline:**

```
datasets/final_business_dataset.csv
      ↓
src/train_regression.py → prepare_regression_data() [data_preprocessing.py]
      ↓
RandomForestRegressor vs HistGradientBoostingRegressor → best by RMSE
      ↓
models/revenue_model.pkl + outputs/processed_regression.npz
      ↓
src/train_classification.py → prepare_classification_data() [data_preprocessing.py]
      ↓
RandomForestClassifier vs HistGradientBoostingClassifier → best by F1
      ↓
models/success_model.pkl + outputs/processed_classification.npz
```

**Dataset building:**

```
datasets/enhanced_zomato_dataset_clean.csv ─┐
datasets/indian_restaurants.csv ────────────┼→ src/build_master_dataset.py → datasets/final_business_dataset.csv
datasets/restaurant_data.csv ───────────────┘
```

**Testing:**

```
models/*.pkl → src/sanity_test.py → outputs/sanity_test_results.csv
models/*.pkl → sanity_test_simulation.py → simulation_sanity_test.csv
models/*.pkl → full_system_test.py → full_system_test_results.csv
```

---

## PART 5: DETAILED AGENT ANALYSIS

### 1. Prediction Agent (in `app.py` + `src/train_regression.py` + `src/train_classification.py`)

- **Purpose**: Predict monthly revenue (Rs lakh) and success probability for a restaurant scenario.
- **Inputs**: Capacity, Avg_Spend, Footfall_per_Day, Competition, Location, Cuisine.
- **Outputs**: `raw_predicted_revenue` (Rs lakh/month), `model_success_probability` (0–1), `vote_summary` (tree vote counts).
- **Internal algorithm**:
  - **Regression**: `RandomForestRegressor` (300 trees, max_depth=30, min_samples_split=4, min_samples_leaf=2, max_features=0.75). Selected over HistGradientBoostingRegressor by lower RMSE (0.1461 vs 0.2215).
  - **Classification**: `HistGradientBoostingClassifier` (learning_rate=0.05, max_iter=500, max_depth=10, min_samples_leaf=12, l2_regularization=0.1, class_weight=balanced). Selected over RandomForestClassifier by higher F1 (0.9352 vs 0.9320).
  - Inputs are one-hot encoded via `ColumnTransformer` → 212 regression features, 214 classification features.
- **Mathematical formulas**: `Revenue_pred = f_regression(X)`, `P_success = f_classification(X)`.
- **Libraries**: `sklearn.ensemble`, `sklearn.model_selection.RandomizedSearchCV`, `sklearn.inspection.permutation_importance`.
- **Important variables**: `revenue_features`, `success_features`, `raw_predicted_revenue`, `model_success_probability`, `vote_summary`.
- **Return values**: Revenue in Rs lakh, success probability in [0,1].
- **Connections**: Feeds Simulation Agent (revenue in INR) and RAMDA Agent (success probability).

### 2. Simulation Agent (`src/simulation_agent.py` — class `MonteCarloSimulator`)

- **Purpose**: Monte Carlo simulation of profit uncertainty.
- **Inputs**: `predicted_revenue` (INR), optional `competition`, `cost_ratio`, `num_simulations`, `revenue_uncertainty`, `cost_uncertainty`, `random_state`, `return_distribution`.
- **Outputs**: Dict with `expected_profit`, `variance`, `std_dev`, `profit_probability`, `normalized_variance`, `normalized_std_dev`, and optionally `profit_distribution`, `revenue_distribution`, `cost_distribution`.
- **Internal algorithm**:
  1. Resolve uncertainty parameters from competition: High → (rev_unc=0.20, cost_unc=0.25, cost_ratio=0.80); Medium → (0.12, 0.17, 0.70); Low → (0.08, 0.13, 0.65).
  2. `μ_R = predicted_revenue`, `σ_R = max(rev_unc × μ_R, 0.05 × μ_R)`.
  3. `μ_C = cost_ratio × μ_R`, `σ_C = cost_unc × μ_C`.
  4. Draw `N` samples: `Revenue_i ~ N(μ_R, σ_R)`, `Cost_i ~ N(μ_C, σ_C)`.
  5. Clip negatives to 0 (if `clip_negative=True`).
  6. `Profit_i = Revenue_i - Cost_i`.
- **Mathematical formulas**:
  - `E(Profit) = (1/N) Σ Profit_i`
  - `Var(Profit) = (1/N) Σ (Profit_i - E(Profit))²`
  - `Profit_Probability = count(Profit_i > 0) / N`
  - `Normalized_Variance = log1p(Variance)`
  - `Normalized_StdDev = StdDev / max(|E(Profit)|, 1e-6)`
- **Libraries**: `numpy`, `logging`, `matplotlib` (lazy import for plotting).
- **Important variables**: `cost_ratio`, `num_simulations`, `revenue_uncertainty`, `cost_uncertainty`, `random_state`, `clip_negative`.
- **Return values**: Dict of simulation statistics.
- **Connections**: Receives revenue from Prediction Agent; feeds Financial Agent (expected_profit) and Risk Agent (std_dev, expected_profit).

### 3. Financial Agent (`src/financial_agent.py` — class `FinancialAgent`)

- **Purpose**: Compute cost structure, ROI, and payback period.
- **Inputs**: `predicted_revenue`, `expected_profit`, `investment`.
- **Outputs**: Dict with `total_cost`, `fixed_cost`, `variable_cost`, `roi`, `payback_period`.
- **Internal algorithm**:
  - `total_cost = revenue - profit`
  - `fixed_cost = 0.4 × total_cost`
  - `variable_cost = 0.6 × total_cost`
  - `roi = (profit / investment) × 100` (if investment > 0)
  - `annual_profit = profit × 12`
  - `payback_period = investment / annual_profit` (if annual_profit > 0, else `inf`)
- **Mathematical formulas**: `Profit = Revenue - TotalCost`, `TotalCost = FixedCost + VariableCost`, `ROI = (Profit/Investment) × 100`, `Payback = Investment / AnnualProfit`.
- **Libraries**: None (pure Python).
- **Important variables**: `fixed_cost_ratio=0.4`, `variable_cost_ratio=0.6`.
- **Return values**: Dict of financial metrics.
- **Connections**: Receives from Simulation Agent; feeds Risk Agent (roi) and RAMDA Agent (roi).

### 4. Risk Agent (`src/risk_agent.py` — class `RiskAgent`)

- **Purpose**: Compute financial, market, and operational risk components.
- **Inputs**: `std_dev`, `expected_profit`, `roi`, `competition`, `capacity`, `footfall`.
- **Outputs**: Dict with `financial_risk`, `market_risk`, `operational_risk`, `risk_score`, `risk_level`.
- **Internal algorithm**:
  - `financial_risk = min(std_dev / profit, 1.0)` if profit > 0, else `1.0`.
  - `market_risk`: High → 1.0, Medium → 0.6, Low → 0.3.
  - `operational_risk`: utilization < 0.5 → 0.8; 0.5–0.8 → 0.5; > 0.8 → 0.3.
  - `risk_score = 0.4×financial + 0.35×market + 0.25×operational`.
  - `risk_level`: < 0.4 → "Low Risk"; < 0.7 → "Medium Risk"; else "High Risk".
- **Mathematical formulas**: `Financial Risk = σ/Profit`, `Market Risk = f(Competition)`, `Operational Risk = f(Footfall/Capacity)`, `Risk = w₁F + w₂M + w₃O` with `w = [0.4, 0.35, 0.25]`.
- **Libraries**: None (pure Python).
- **Important variables**: `financial_weight=0.4`, `market_weight=0.35`, `operational_weight=0.25`.
- **Return values**: Dict of risk metrics.
- **Connections**: Receives from Simulation Agent and Financial Agent; feeds Decision Agent (risk_score) and RAMDA Agent (risk_score).

### 5. Decision Agent (`src/decision_agent.py` — class `DecisionAgent`)

- **Purpose**: Compute decision score using AHP weights and TOPSIS distance.
- **Inputs**: `expected_profit`, `success_probability`, `competition`, `risk_score`, `max_profit`.
- **Outputs**: Dict with `profit_norm`, `demand_norm`, `competition_norm`, `risk_norm`, `weights`, `D_plus`, `D_minus`, `decision_score`, `decision`.
- **Internal algorithm**:
  1. Normalize: `profit_norm = min(profit/max_profit, 1.0)`, `demand_norm = success_probability`, `competition_norm` (High→0.3, Medium→0.6, Low→1.0), `risk_norm = 1 - risk_score`.
  2. AHP weights: `[0.35, 0.25, 0.20, 0.20]`.
  3. TOPSIS: `D⁺ = √(Σ wᵢ(Vᵢ - 1)²)`, `D⁻ = √(Σ wᵢ(Vᵢ - 0)²)`.
  4. `decision_score = D⁻ / (D⁺ + D⁻)`.
  5. Decision label: > 0.7 → "Strongly Recommended"; > 0.5 → "Moderately Recommended"; else "Not Recommended".
- **Mathematical formulas**: `Profit_norm = Profit/MaxProfit`, `Demand_norm = P_success`, `Competition_norm = Mapping(Low=1, Medium=0.6, High=0.3)`, `Risk_norm = 1 - RiskScore`, `D⁺ = √(Σ wᵢ(Vᵢ - A⁺ᵢ)²)`, `D⁻ = √(Σ wᵢ(Vᵢ - A⁻ᵢ)²)`, `C = D⁻/(D⁺ + D⁻)`.
- **Libraries**: None (pure Python).
- **Important variables**: `weights`, `default_max_profit`.
- **Return values**: Dict of decision metrics.
- **Connections**: Receives from Simulation, Risk, and Prediction Agents; feeds RAMDA Agent (decision_score).

### 6. RAMDA Agent (`src/ramda_agent.py` — class `RAMDAAgent`)

- **Purpose**: Compute the final RAMDA investment score and decision.
- **Inputs**: `expected_profit`, `success_probability`, `decision_score`, `variance`, optional `risk_score`, `roi`.
- **Outputs**: Dict with `expected_profit`, `profit_norm`, `success_probability`, `decision_score`, `variance`, `normalized_variance`, `lambda_used`, `ramda_score`, `decision`, `confidence`, `E_norm`, `Var_norm`.
- **Internal algorithm**:
  1. `profit_norm = log1p(profit) / log1p(max_profit)` where `max_profit = 1,000,000`.
  2. `var_norm = log1p(variance) / log1p(max_variance)` where `max_variance = 1,000,000,000`, clipped to [0,1].
  3. `numerator = profit_norm × success_probability × decision_score`.
  4. `denominator = 1 + λ × var_norm` where `λ = 0.08`.
  5. `ramda_score = numerator / denominator`, clipped to [0,1].
  6. Quality fail check: if profit < 150,000 OR roi < 15 OR success < 0.6 OR decision < 0.55 OR risk > 0.75 → `ramda_score = 0`, decision = "DO NOT INVEST".
  7. If decision_score < 0.5 → `ramda_score ×= 0.8`.
  8. Decision: `INVEST` if ramda_score > 0.25, else "DO NOT INVEST".
  9. Confidence: > 0.5 → "High"; ≥ 0.25 → "Medium"; else "Low".
  10. Special override: if profit > 300,000 and decision < 0.4 and ramda < 0.1 → set ramda = 0.1, decision = "INVEST".
- **Mathematical formulas**: `RAMDA = (E_norm × P_success × C) / (1 + λ × Var_norm)`.
- **Libraries**: `math`.
- **Important variables**: `risk_lambda=0.08`, `max_profit=1,000,000`, `max_variance=1,000,000,000`.
- **Return values**: Dict of RAMDA metrics.
- **Connections**: Receives from Simulation, Prediction, Decision, Risk, and Financial Agents; feeds Strategy Agent (final_decision).

### 7. Strategy Agent (`src/strategy_agent.py` — class `StrategyAgent`)

- **Purpose**: Generate deterministic business strategies from agent outputs.
- **Inputs**: `expected_profit`, `roi`, `risk_level`, `risk_score`, `final_decision`, `competition`, `avg_spend`, `success_probability`, `capacity`, `footfall`.
- **Outputs**: Dict with `pricing_strategy`, `pricing_reason`, `branding_strategy`, `branding_reason`, `promotional_strategy`, `promotional_reason`, `differentiation_strategy`, `differentiation_reason`, `expansion_strategy`, `expansion_reason`, `operational_insight`, `strategy_confidence`, `strategic_summary`, `action_priority`.
- **Internal algorithm**: Rule-based decision tree with variant selection via `_variant_index` (hash of values mod option count). Branches on:
  - **Pricing**: avg_spend < 150 (value-led), > 400 (premium), else (balanced).
  - **Branding**: competition high/medium/low.
  - **Promotional**: success < 0.6 or roi < 15 (demand creation), success > 0.9 and roi > 20 (retention), else (balanced).
  - **Differentiation**: competition high or risk > 0.6 (strong differentiation), low risk + roi > 25 (premium experience), else (incremental).
  - **Expansion**: DO NOT INVEST (halt), high risk (pause), high ROI + low risk + success > 0.8 (scale), roi > 15 (moderate), else (stabilize).
  - **Operational**: utilization > 0.9 (increase capacity), < 0.5 (improve demand), else (balanced).
  - **Confidence**: success > 0.9 and risk < 0.4 → High; success > 0.7 → Medium; else Low.
  - **Action priority**: INVEST + high ROI + low risk → "Scale Immediately"; INVEST → "Controlled Expansion"; high risk or success < 0.6 → "Re-evaluate"; else "Optimize".
- **Mathematical formulas**: `Strategy = g(ROI, Risk, Success, Competition, Decision)` (rule-based, no explicit math).
- **Libraries**: None (pure Python).
- **Important variables**: `_variant_index` helper, `metric_suffix` string.
- **Return values**: Dict of strategy strings.
- **Connections**: Receives from all upstream agents; feeds Dashboard.

---

## PART 6: ALGORITHMS USED

| # | Algorithm | Why Used | Where Used | File | Input | Output |
|---|-----------|----------|------------|------|-------|--------|
| 1 | **Random Forest Regressor** | Revenue prediction with high accuracy (R²=0.997) | Revenue model | `src/train_regression.py` | 212 encoded features | Monthly revenue (Rs lakh) |
| 2 | **HistGradientBoosting Classifier** | Success classification with best F1 (0.9352) | Success model | `src/train_classification.py` | 214 encoded features | Success probability (0–1) |
| 3 | **RandomizedSearchCV** | Hyperparameter tuning for RF models | Model training | `src/train_regression.py`, `src/train_classification.py` | Param distributions | Best hyperparameters |
| 4 | **Monte Carlo Simulation** | Profit uncertainty quantification | Simulation Agent | `src/simulation_agent.py` | Predicted revenue (INR) | Expected profit, variance, std dev, profit probability |
| 5 | **TOPSIS** (Technique for Order Preference by Similarity to Ideal Solution) | Multi-criteria decision making | Decision Agent | `src/decision_agent.py` | Normalized criteria vector | Decision score (0–1) |
| 6 | **AHP** (Analytic Hierarchy Process) weights | Criteria weighting | Decision Agent | `src/decision_agent.py` | 4 criteria | Weight vector [0.35, 0.25, 0.20, 0.20] |
| 7 | **Rule Engine** | Strategy generation | Strategy Agent | `src/strategy_agent.py` | Agent outputs | Strategy recommendations |
| 8 | **Isotonic Regression** | Monotonic smoothing of footfall sensitivity | Dashboard/Sanity | `src/dashboard_utils.py` | Raw model outputs | Monotonic increasing curve |
| 9 | **Elasticity Trend Blending** | Revenue/probability adjustment with footfall | Dashboard/Sanity | `src/dashboard_utils.py` | Raw values + footfall | Blended monotonic values |
| 10 | **Log-Normalization** | RAMDA score normalization | RAMDA Agent | `src/ramda_agent.py` | Profit, variance | Normalized [0,1] values |
| 11 | **Permutation Importance** | Feature importance for non-tree models | Model training | `src/train_regression.py`, `src/train_classification.py` | Model + test data | Importance scores |
| 12 | **One-Hot Encoding** | Categorical feature encoding | Preprocessing | `src/data_preprocessing.py` | Categorical columns | Sparse/dense binary features |
| 13 | **Min-Max Scaling** | Dataset feature normalization | Dataset building | `src/build_master_dataset.py` | Numeric series | Scaled [0,1] values |
| 14 | **Median Threshold Classification** | Success label generation | Dataset building | `src/build_master_dataset.py` | Success score | Binary Success labels |

---

## PART 7: DATA FLOW (Step-by-Step)

```
Step 1: INPUT
  User provides: Capacity, Avg_Spend, Footfall_per_Day, Competition, City, Cuisine, Investment
  ↓
Step 2: PREPROCESSING
  map_location_to_category(city) → Location category
  add_engineered_features() → clean/normalize fields
  reindex(columns=FEATURE_COLUMNS) → align to model schema
  ↓
Step 3: PREDICTION
  Revenue model (RandomForestRegressor) → raw_predicted_revenue (Rs lakh)
  Success model (HistGradientBoostingClassifier) → success_probability
  ↓
Step 4: SENSITIVITY SMOOTHING
  generate_footfall_sensitivity_df() → footfall 20–200 grid
  monotonic_footfall_adjustment() → isotonic + elasticity blending
  interpolate_curve_value() → smoothed revenue & probability at selected footfall
  ↓
Step 5: SIMULATION
  MonteCarloSimulator.simulate(revenue_inr, competition) → expected_profit, variance, std_dev, profit_probability
  ↓
Step 6: FINANCIAL ANALYSIS
  FinancialAgent.evaluate() → total_cost, fixed_cost, variable_cost, roi, payback_period
  ↓
Step 7: RISK ASSESSMENT
  RiskAgent.assess() → financial_risk, market_risk, operational_risk, risk_score, risk_level
  ↓
Step 8: DECISION MAKING
  DecisionAgent.evaluate() → profit_norm, demand_norm, competition_norm, risk_norm, D⁺, D⁻, decision_score
  ↓
Step 9: RAMDA SCORING
  RAMDAAgent.evaluate() → profit_norm, normalized_variance, ramda_score, decision (INVEST/DO NOT INVEST), confidence
  ↓
Step 10: STRATEGY GENERATION
  StrategyAgent.generate_strategy() → pricing, branding, promotional, differentiation, expansion strategies + action_priority
  ↓
Step 11: FINAL OUTPUT
  Streamlit dashboard renders KPIs, charts, strategy cards, analytics tabs
```

---

## PART 8: MATHEMATICAL MODELS

| # | Equation | Variable Meanings | File | Function | Purpose |
|---|----------|-------------------|------|----------|---------|
| 1 | `Revenue_pred = f_regression(X)` | X = encoded features | `app.py` | `main()` | Predict monthly revenue |
| 2 | `P_success = f_classification(X)` | X = encoded features | `app.py` | `get_success_probability()` | Predict success probability |
| 3 | `Revenue_i ~ N(μ_R, σ_R)` | μ_R = predicted revenue, σ_R = rev_unc × μ_R | `src/simulation_agent.py` | `simulate()` | Sample revenue |
| 4 | `Cost_i ~ N(μ_C, σ_C)` | μ_C = cost_ratio × μ_R, σ_C = cost_unc × μ_C | `src/simulation_agent.py` | `simulate()` | Sample cost |
| 5 | `Profit_i = Revenue_i - Cost_i` | Per-iteration profit | `src/simulation_agent.py` | `simulate()` | Compute profit |
| 6 | `E(Profit) = (1/N) Σ Profit_i` | N = simulations | `src/simulation_agent.py` | `simulate()` | Expected profit |
| 7 | `Var(Profit) = (1/N) Σ (Profit_i - E)²` | E = expected profit | `src/simulation_agent.py` | `simulate()` | Profit variance |
| 8 | `Profit_Prob = count(Profit_i > 0)/N` | N = simulations | `src/simulation_agent.py` | `simulate()` | Profit probability |
| 9 | `Normalized_Variance = log1p(Var)` | Var = variance | `src/simulation_agent.py` | `simulate()` | Variance normalization |
| 10 | `TotalCost = Revenue - Profit` | Revenue, profit | `src/financial_agent.py` | `evaluate()` | Cost computation |
| 11 | `FixedCost = 0.4 × TotalCost` | Fixed cost ratio | `src/financial_agent.py` | `evaluate()` | Fixed cost split |
| 12 | `VariableCost = 0.6 × TotalCost` | Variable cost ratio | `src/financial_agent.py` | `evaluate()` | Variable cost split |
| 13 | `ROI = (Profit/Investment) × 100` | Profit, investment | `src/financial_agent.py` | `evaluate()` | Return on investment |
| 14 | `Payback = Investment/(Profit × 12)` | Annual profit | `src/financial_agent.py` | `evaluate()` | Payback period |
| 15 | `FinancialRisk = min(σ/Profit, 1)` | σ = std dev | `src/risk_agent.py` | `assess()` | Financial risk |
| 16 | `MarketRisk = f(Competition)` | High→1.0, Med→0.6, Low→0.3 | `src/risk_agent.py` | `assess()` | Market risk |
| 17 | `OperationalRisk = f(Footfall/Capacity)` | Utilization bands | `src/risk_agent.py` | `assess()` | Operational risk |
| 18 | `RiskScore = 0.4F + 0.35M + 0.25O` | F, M, O = risk components | `src/risk_agent.py` | `assess()` | Weighted risk score |
| 19 | `Profit_norm = min(Profit/MaxProfit, 1)` | MaxProfit = reference | `src/decision_agent.py` | `evaluate()` | Profit normalization |
| 20 | `Demand_norm = P_success` | Success probability | `src/decision_agent.py` | `evaluate()` | Demand normalization |
| 21 | `Competition_norm = Mapping(Low=1, Med=0.6, High=0.3)` | Competition level | `src/decision_agent.py` | `evaluate()` | Competition normalization |
| 22 | `Risk_norm = 1 - RiskScore` | Risk score | `src/decision_agent.py` | `evaluate()` | Risk normalization |
| 23 | `D⁺ = √(Σ wᵢ(Vᵢ - 1)²)` | w = AHP weights, V = vector | `src/decision_agent.py` | `evaluate()` | TOPSIS positive distance |
| 24 | `D⁻ = √(Σ wᵢ(Vᵢ - 0)²)` | w = AHP weights, V = vector | `src/decision_agent.py` | `evaluate()` | TOPSIS negative distance |
| 25 | `C = D⁻/(D⁺ + D⁻)` | D⁺, D⁻ = TOPSIS distances | `src/decision_agent.py` | `evaluate()` | Decision score |
| 26 | `E_norm = log1p(Profit)/log1p(MaxProfit)` | MaxProfit = 1,000,000 | `src/ramda_agent.py` | `evaluate()` | RAMDA profit normalization |
| 27 | `Var_norm = log1p(Var)/log1p(MaxVar)` | MaxVar = 1e9 | `src/ramda_agent.py` | `evaluate()` | RAMDA variance normalization |
| 28 | `RAMDA = (E_norm × P_success × C)/(1 + λ × Var_norm)` | λ = 0.08 | `src/ramda_agent.py` | `evaluate()` | Final RAMDA score |
| 29 | `Trend = anchor × (footfall/anchor)^elasticity` | elasticity = 0.9 | `src/dashboard_utils.py` | `monotonic_footfall_adjustment()` | Elasticity trend curve |
| 30 | `Blended = (1-w)×raw + w×trend` | w = trend_weight | `src/dashboard_utils.py` | `monotonic_footfall_adjustment()` | Blend raw + trend |
| 31 | `Footfall = (0.6×reservation + 0.4×popularity) × rating_multiplier` | Dataset engineering | `src/build_master_dataset.py` | `build_master_dataframe()` | Footfall estimation |
| 32 | `Success_Score = 0.5×rev_norm + 0.3×footfall_norm + 0.2×rating_norm` | Normalized features | `src/build_master_dataset.py` | `build_master_dataframe()` | Success score |
| 33 | `Success = (Success_Score > median)` | Median threshold | `src/build_master_dataset.py` | `build_master_dataframe()` | Balanced labels |

---

## PART 9: CLASSES AND FUNCTIONS TABLE

| File | Class | Function | Purpose |
|------|-------|----------|---------|
| `app.py` | — | `load_reference_data` | Load reference dataset |
| `app.py` | — | `_normalize_city_label` | Normalize city text |
| `app.py` | — | `load_city_options` | Load city dropdown options |
| `app.py` | — | `load_cuisine_options` | Load cuisine dropdown options |
| `app.py` | — | `load_model_artifacts` | Load trained model artifacts |
| `app.py` | — | `load_processed_arrays` | Load processed npz arrays |
| `app.py` | — | `validate_transformed_feature_count` | Validate feature dimensionality |
| `app.py` | — | `get_success_probability` | Get success probability from model |
| `app.py` | — | `get_success_probability_vector` | Get probability vector from forest |
| `app.py` | — | `get_vote_summary` | Get forest vote summary |
| `app.py` | — | `build_input_row` | Build model input DataFrame |
| `app.py` | — | `align_input_to_artifact_feature_order` | Align input to training feature order |
| `app.py` | — | `build_encoded_input_debug_df` | Build encoded input debug view |
| `app.py` | — | `generate_footfall_sensitivity_df` | Generate footfall sensitivity data |
| `app.py` | — | `save_sensitivity_plot` | Save sensitivity plot to PNG |
| `app.py` | — | `apply_dashboard_styles` | Apply CSS styles |
| `app.py` | — | `render_metric_card` | Render KPI metric card |
| `app.py` | — | `format_revenue_lakh` | Format revenue in lakh |
| `app.py` | — | `format_revenue_rupees_monthly` | Format monthly revenue in rupees |
| `app.py` | — | `format_inr` | Format INR values |
| `app.py` | — | `assess_risk_level` | Classify risk level |
| `app.py` | — | `render_top_navbar` | Render navigation bar |
| `app.py` | — | `init_scenario_state` | Initialize session state |
| `app.py` | — | `build_scenario_from_state` | Build scenario from session state |
| `app.py` | — | `render_scenario_form` | Render input form |
| `app.py` | — | `render_kpi_grid` | Render KPI grid |
| `app.py` | — | `render_strategy_cards` | Render strategy cards |
| `app.py` | — | `render_executive_dashboard` | Render executive dashboard |
| `app.py` | — | `render_analytics_page` | Render analytics workspace |
| `app.py` | — | `compute_model_metrics` | Compute model metrics |
| `app.py` | — | `render_prediction_section` | Render prediction agent tab |
| `app.py` | — | `render_simulation_detail_section` | Render simulation agent tab |
| `app.py` | — | `render_financial_analysis_section` | Render financial agent tab |
| `app.py` | — | `render_risk_analysis_section` | Render risk agent tab |
| `app.py` | — | `render_decision_analysis_section` | Render decision agent tab |
| `app.py` | — | `render_ramda_analysis_section` | Render RAMDA agent tab |
| `app.py` | — | `render_strategy_section` | Render strategy agent tab |
| `app.py` | — | `render_model_summary` | Render model summary |
| `app.py` | — | `render_dashboard_section` | Render prediction dashboard (defined but NOT called from `main()`) |
| `app.py` | — | `main` | Main entry point |
| `src/data_preprocessing.py` | `PreprocessedData` | — | Dataclass for preprocessed data |
| `src/data_preprocessing.py` | — | `load_dataset` | Load dataset CSV |
| `src/data_preprocessing.py` | — | `validate_required_columns` | Validate required columns |
| `src/data_preprocessing.py` | — | `map_location_to_category` | Map city to location category |
| `src/data_preprocessing.py` | — | `add_engineered_features` | Clean/normalize fields |
| `src/data_preprocessing.py` | — | `build_modeling_dataframe` | Build modeling DataFrame |
| `src/data_preprocessing.py` | — | `add_success_column` | Add success target column |
| `src/data_preprocessing.py` | — | `build_preprocessor` | Build ColumnTransformer |
| `src/data_preprocessing.py` | — | `_to_dense_array` | Convert sparse to dense |
| `src/data_preprocessing.py` | — | `extract_feature_names` | Extract feature names |
| `src/data_preprocessing.py` | — | `save_processed_features` | Save processed npz |
| `src/data_preprocessing.py` | — | `_prepare_train_test_data` | Internal train/test split |
| `src/data_preprocessing.py` | — | `prepare_regression_data` | Prepare regression data |
| `src/data_preprocessing.py` | — | `prepare_classification_data` | Prepare classification data |
| `src/feature_engineering.py` | — | `add_engineered_features` | Legacy feature engineering (unused) |
| `src/utils.py` | — | `ensure_directory` | Create directory |
| `src/utils.py` | — | `save_model_artifact` | Save model artifact |
| `src/utils.py` | — | `load_model_artifact` | Load model artifact |
| `src/utils.py` | — | `write_metrics_section` | Write metrics to file |
| `src/dashboard_utils.py` | — | `to_dense_array` | Convert to dense array |
| `src/dashboard_utils.py` | — | `format_inr_lakh` | Format lakh value |
| `src/dashboard_utils.py` | — | `get_sample_tree_indices` | Get sample tree indices |
| `src/dashboard_utils.py` | — | `build_input_summary` | Build input summary string |
| `src/dashboard_utils.py` | — | `regression_tree_insights` | Get regression tree insights |
| `src/dashboard_utils.py` | — | `classification_tree_insights` | Get classification tree insights |
| `src/dashboard_utils.py` | — | `classification_forest_vote_summary` | Get forest vote summary |
| `src/dashboard_utils.py` | — | `classification_forest_vote_probability_vector` | Get vote probability vector |
| `src/dashboard_utils.py` | — | `enforce_monotonic_increasing` | Isotonic monotonic smoothing |
| `src/dashboard_utils.py` | — | `monotonic_footfall_adjustment` | Blend + monotonic adjustment |
| `src/dashboard_utils.py` | — | `interpolate_curve_value` | Interpolate curve value |
| `src/dashboard_utils.py` | — | `feature_contribution_proxy` | Feature contribution proxy |
| `src/dashboard_utils.py` | — | `feature_importance_dataframe` | Feature importance DataFrame |
| `src/dashboard_utils.py` | — | `get_split_info` | Get train/test split info |
| `src/dashboard_utils.py` | — | `get_forest_max_depth` | Get forest max depth |
| `src/evaluate.py` | — | `evaluate_regression` | Regression metrics |
| `src/evaluate.py` | — | `evaluate_classification` | Classification metrics |
| `src/train_regression.py` | — | `log_feature_order` | Log feature order |
| `src/train_regression.py` | — | `tune_random_forest_regressor` | Tune RF regressor |
| `src/train_regression.py` | — | `train_hgb_regressor` | Train HGB regressor |
| `src/train_regression.py` | — | `_model_importances` | Get model importances |
| `src/train_regression.py` | — | `save_feature_importance_plot` | Save importance plot |
| `src/train_regression.py` | — | `write_regression_comparison` | Write model comparison |
| `src/train_regression.py` | — | `log_footfall_importance` | Log footfall importance |
| `src/train_regression.py` | — | `train_revenue_model` | Train revenue model |
| `src/train_classification.py` | — | `tune_random_forest_classifier` | Tune RF classifier |
| `src/train_classification.py` | — | `train_hgb_classifier` | Train HGB classifier |
| `src/train_classification.py` | — | `_model_importances` | Get model importances |
| `src/train_classification.py` | — | `_plot_importance_on_axis` | Plot importance on axis |
| `src/train_classification.py` | — | `save_combined_feature_importance_plot` | Save combined plot |
| `src/train_classification.py` | — | `log_feature_order` | Log feature order |
| `src/train_classification.py` | — | `append_footfall_importance` | Append footfall importance |
| `src/train_classification.py` | — | `append_classification_comparison` | Append model comparison |
| `src/train_classification.py` | — | `train_success_model` | Train success model |
| `src/build_master_dataset.py` | — | `normalize_text` | Normalize text |
| `src/build_master_dataset.py` | — | `normalize_location` | Normalize location |
| `src/build_master_dataset.py` | — | `normalize_cuisine` | Normalize cuisine |
| `src/build_master_dataset.py` | — | `minmax_scale` | Min-max scale series |
| `src/build_master_dataset.py` | — | `scale_to_range` | Scale to range |
| `src/build_master_dataset.py` | — | `infer_cuisine_from_flags` | Infer cuisine from flags |
| `src/build_master_dataset.py` | — | `load_dataset_1` | Load Zomato dataset |
| `src/build_master_dataset.py` | — | `load_dataset_2` | Load Indian restaurants |
| `src/build_master_dataset.py` | — | `load_dataset_3` | Load restaurant data |
| `src/build_master_dataset.py` | — | `build_master_dataframe` | Build master dataset |
| `src/build_master_dataset.py` | — | `write_summary` | Write dataset summary |
| `src/build_master_dataset.py` | — | `main` | Main entry point |
| `src/simulation_agent.py` | `MonteCarloSimulator` | `__init__` | Initialize simulator |
| `src/simulation_agent.py` | `MonteCarloSimulator` | `simulate` | Run Monte Carlo simulation |
| `src/simulation_agent.py` | `MonteCarloSimulator` | `plot_profit_distribution` | Plot profit histogram |
| `src/simulation_agent.py` | `MonteCarloSimulator` | `_validate_ratio` | Validate ratio |
| `src/simulation_agent.py` | `MonteCarloSimulator` | `_validate_positive` | Validate positive |
| `src/simulation_agent.py` | `MonteCarloSimulator` | `_resolve_uncertainty` | Resolve competition uncertainty |
| `src/financial_agent.py` | `FinancialAgent` | `__init__` | Initialize agent |
| `src/financial_agent.py` | `FinancialAgent` | `evaluate` | Compute financial metrics |
| `src/risk_agent.py` | `RiskAgent` | `__init__` | Initialize agent |
| `src/risk_agent.py` | `RiskAgent` | `assess` | Assess risk |
| `src/decision_agent.py` | `DecisionAgent` | `__init__` | Initialize agent |
| `src/decision_agent.py` | `DecisionAgent` | `evaluate` | Compute decision score |
| `src/ramda_agent.py` | `RAMDAAgent` | `__init__` | Initialize agent |
| `src/ramda_agent.py` | `RAMDAAgent` | `evaluate` | Compute RAMDA score |
| `src/strategy_agent.py` | `StrategyAgent` | `generate_strategy` | Generate strategies |
| `src/sanity_test.py` | `Scenario` | — | Dataclass for scenario |
| `src/sanity_test.py` | `ScenarioResult` | — | Dataclass for result |
| `src/sanity_test.py` | — | `load_reference_values` | Load reference values |
| `src/sanity_test.py` | — | `create_footfall_triplet` | Create footfall triplet |
| `src/sanity_test.py` | — | `generate_random_scenarios` | Generate random scenarios |
| `src/sanity_test.py` | — | `build_model_input` | Build model input |
| `src/sanity_test.py` | — | `_predict_success_probability` | Predict success probability |
| `src/sanity_test.py` | — | `predict_for_footfall` | Predict for footfall |
| `src/sanity_test.py` | — | `check_monotonic_status` | Check monotonic status |
| `src/sanity_test.py` | — | `apply_system_adjustments` | Apply system adjustments |
| `src/sanity_test.py` | — | `evaluate_scenario` | Evaluate scenario |
| `src/sanity_test.py` | — | `save_results` | Save results CSV |
| `src/sanity_test.py` | — | `save_failed_scenarios_chart` | Save failed chart |
| `src/sanity_test.py` | — | `print_summary` | Print summary |
| `src/sanity_test.py` | — | `run_sanity_tests` | Run sanity tests |
| `src/sanity_test.py` | — | `parse_args` | Parse CLI args |
| `src/sanity_test.py` | — | `main` | Main entry point |
| `full_system_test.py` | `Scenario` | — | Frozen dataclass |
| `full_system_test.py` | — | `build_input_row` | Build input row |
| `full_system_test.py` | — | `predict_scenario` | Predict scenario |
| `full_system_test.py` | — | `generate_scenarios` | Generate scenarios |
| `full_system_test.py` | — | `check_monotonic` | Check monotonicity |
| `full_system_test.py` | — | `run_full_system_test` | Run full system test |
| `sanity_test_simulation.py` | `Scenario` | — | Dataclass |
| `sanity_test_simulation.py` | `ScenarioResult` | — | Dataclass |
| `sanity_test_simulation.py` | — | `build_input_row` | Build input row |
| `sanity_test_simulation.py` | — | `predict_scenario` | Predict scenario |
| `sanity_test_simulation.py` | — | `build_scenarios` | Build scenarios |
| `sanity_test_simulation.py` | — | `check_monotonic` | Check monotonicity |
| `sanity_test_simulation.py` | — | `run_sanity_test` | Run sanity test |
| `demo_calculations.py` | — | `fmt` | Format value |
| `demo_calculations.py` | — | `expected_revenue_lakh` | Compute expected revenue |
| `demo_calculations.py` | — | `prediction_agent` | Demo prediction agent |
| `demo_calculations.py` | — | `simulation_agent` | Demo simulation agent |
| `demo_calculations.py` | — | `financial_agent` | Demo financial agent |
| `demo_calculations.py` | — | `risk_agent` | Demo risk agent |
| `demo_calculations.py` | — | `decision_agent` | Demo decision agent |
| `demo_calculations.py` | — | `ramda_score` | Demo RAMDA score |
| `ramda_demonstration/ramda_demo.py` | — | `fmt` | Format value |
| `ramda_demonstration/ramda_demo.py` | — | `generate_dataset` | Generate synthetic dataset |
| `ramda_demonstration/ramda_demo.py` | — | `encode_features` | Encode features |
| `ramda_demonstration/ramda_demo.py` | — | `prepare_input` | Prepare input |
| `ramda_demonstration/ramda_demo.py` | — | `prediction_agent` | Demo prediction agent |
| `ramda_demonstration/ramda_demo.py` | — | `simulation_agent` | Demo simulation agent |
| `ramda_demonstration/ramda_demo.py` | — | `financial_agent` | Demo financial agent |
| `ramda_demonstration/ramda_demo.py` | — | `risk_agent` | Demo risk agent |
| `ramda_demonstration/ramda_demo.py` | — | `decision_agent` | Demo decision agent |
| `ramda_demonstration/ramda_demo.py` | — | `ramda_score` | Demo RAMDA score |
| `ramda_demonstration/ramda_demo.py` | — | `main` | Main entry point |

---

## PART 10: LIBRARIES USED

| Library | Why Used | Where Used | Purpose |
|---------|----------|------------|---------|
| `pandas` | Data manipulation | All modules | DataFrame operations, CSV I/O |
| `numpy` | Numerical computation | All modules | Arrays, random sampling, math |
| `scikit-learn` | ML models & preprocessing | `train_*.py`, `data_preprocessing.py`, `dashboard_utils.py`, `evaluate.py` | RandomForest, HGB, ColumnTransformer, OneHotEncoder, IsotonicRegression, metrics |
| `joblib` | Model serialization | `utils.py` | Save/load model artifacts |
| `matplotlib` | Plotting | `app.py`, `train_*.py`, `sanity_test.py`, `simulation_agent.py` | Charts, feature importance, tree plots |
| `streamlit` | Web dashboard | `app.py` | Interactive UI |
| `altair` | Interactive charts | `app.py` | Revenue/risk charts |
| `jupyter` | Notebooks | `notebooks/` | Exploration |
| `argparse` | CLI parsing | `sanity_test.py` | Command-line arguments |
| `dataclasses` | Data structures | `data_preprocessing.py`, `sanity_test.py`, `full_system_test.py`, `sanity_test_simulation.py` | Typed data containers |
| `pathlib` | Path handling | All modules | Cross-platform paths |
| `logging` | Logging | `simulation_agent.py` | Debug logging |
| `math` | Math functions | `ramda_agent.py`, `demo_calculations.py`, `ramda_demo.py` | log1p, sqrt |
| `itertools` | Combinations | `full_system_test.py` | Cartesian product of scenarios |
| `random` | Random generation | `full_system_test.py` | Scenario shuffling |

---

## PART 11: INPUTS AND OUTPUTS

### Project Inputs (from `app.py` `render_scenario_form`)

| Input | Type | Range (from dataset) | Used By |
|-------|------|----------------------|---------|
| Capacity | int | 20–199 | Prediction, Risk, Strategy |
| Average Spend | float | 10–1011.72 | Prediction, Strategy |
| Footfall | int | 10–300 | Prediction, Risk, Strategy |
| Competition | str | Low/Medium/High | Prediction, Simulation, Risk, Decision, Strategy |
| Location (City) | str | Multiple cities | Prediction |
| Cuisine | str | Multiple cuisines | Prediction |
| Investment (₹) | float | ≥ 100,000 | Financial, RAMDA |

### Project Outputs

| Output | Produced By | Where |
|--------|-------------|-------|
| Predicted Revenue (Rs lakh/month) | Prediction Agent | `app.py` `main()` |
| Success Probability | Prediction Agent | `app.py` `get_success_probability()` |
| Expected Profit | Simulation Agent | `src/simulation_agent.py` `simulate()` |
| Variance | Simulation Agent | `src/simulation_agent.py` `simulate()` |
| Std Dev | Simulation Agent | `src/simulation_agent.py` `simulate()` |
| Profit Probability | Simulation Agent | `src/simulation_agent.py` `simulate()` |
| Total Cost | Financial Agent | `src/financial_agent.py` `evaluate()` |
| Fixed Cost | Financial Agent | `src/financial_agent.py` `evaluate()` |
| Variable Cost | Financial Agent | `src/financial_agent.py` `evaluate()` |
| ROI | Financial Agent | `src/financial_agent.py` `evaluate()` |
| Payback Period | Financial Agent | `src/financial_agent.py` `evaluate()` |
| Financial Risk | Risk Agent | `src/risk_agent.py` `assess()` |
| Market Risk | Risk Agent | `src/risk_agent.py` `assess()` |
| Operational Risk | Risk Agent | `src/risk_agent.py` `assess()` |
| Risk Score | Risk Agent | `src/risk_agent.py` `assess()` |
| Risk Level | Risk Agent | `src/risk_agent.py` `assess()` |
| Decision Score | Decision Agent | `src/decision_agent.py` `evaluate()` |
| RAMDA Score | RAMDA Agent | `src/ramda_agent.py` `evaluate()` |
| Final Decision (INVEST/DO NOT INVEST) | RAMDA Agent | `src/ramda_agent.py` `evaluate()` |
| Confidence | RAMDA Agent | `src/ramda_agent.py` `evaluate()` |
| Pricing Strategy | Strategy Agent | `src/strategy_agent.py` `generate_strategy()` |
| Branding Strategy | Strategy Agent | `src/strategy_agent.py` `generate_strategy()` |
| Promotional Strategy | Strategy Agent | `src/strategy_agent.py` `generate_strategy()` |
| Differentiation Strategy | Strategy Agent | `src/strategy_agent.py` `generate_strategy()` |
| Expansion Strategy | Strategy Agent | `src/strategy_agent.py` `generate_strategy()` |
| Action Priority | Strategy Agent | `src/strategy_agent.py` `generate_strategy()` |
| Strategic Summary | Strategy Agent | `src/strategy_agent.py` `generate_strategy()` |

---

## PART 12: CURRENT PROGRESS

| Module | Status | Complete % | Notes |
|--------|--------|-----------|-------|
| `src/build_master_dataset.py` | Completed | 100% | Fuses 3 datasets, balanced Success, realistic distributions |
| `src/data_preprocessing.py` | Completed | 100% | Full preprocessing pipeline |
| `src/feature_engineering.py` | Completed (unused) | 100% | Legacy, not called by any current module |
| `src/train_regression.py` | Completed | 100% | RF selected (R²=0.997) |
| `src/train_classification.py` | Completed | 100% | HGB selected (F1=0.935) |
| `src/evaluate.py` | Completed | 100% | Metrics functions |
| `src/utils.py` | Completed | 100% | Artifact I/O |
| `src/dashboard_utils.py` | Completed | 100% | Dashboard helpers |
| `src/simulation_agent.py` | Completed | 100% | Monte Carlo simulator |
| `src/financial_agent.py` | Completed | 100% | Financial metrics |
| `src/risk_agent.py` | Completed | 100% | Risk assessment |
| `src/decision_agent.py` | Completed | 100% | AHP + TOPSIS |
| `src/ramda_agent.py` | Completed | 100% | RAMDA scoring |
| `src/strategy_agent.py` | Completed | 100% | Rule-based strategies |
| `src/sanity_test.py` | Completed | 100% | Automated sanity testing |
| `app.py` | Completed | 100% | Full Streamlit dashboard |
| `full_system_test.py` | Completed | 100% | End-to-end validation |
| `sanity_test_simulation.py` | Completed | 100% | Simulation sanity test |
| `demo_calculations.py` | Completed | 100% | Standalone demo |
| `ramda_demonstration/ramda_demo.py` | Completed | 100% | Standalone demo |
| `notebooks/exploration.ipynb` | Partially Completed | 30% | Only 3 cells, initial exploration |
| `README.md` | Partially Completed | 70% | Covers setup but not all agents |
| `AUDIT_FIXES_SUMMARY.md` | Completed | 100% | Dataset engineering audit |

---

## PART 13: MISSING COMPONENTS

### Missing Files

- **Not found in the current codebase**: No dedicated `prediction_agent.py` file. The Prediction Agent logic is embedded in `app.py` rather than a standalone module.
- **Not found in the current codebase**: No `config.py` or centralized configuration file.
- **Not found in the current codebase**: No unit test files (pytest/unittest). Only integration/sanity test scripts exist.
- **Not found in the current codebase**: No `Dockerfile` or deployment configuration.
- **Not found in the current codebase**: No CI/CD pipeline configuration.
- **Not found in the current codebase**: No API layer (REST/GraphQL) — Streamlit only.

### Missing Algorithms

- **Not found in the current codebase**: No deep learning models (LSTM, transformers).
- **Not found in the current codebase**: No time-series forecasting.
- **Not found in the current codebase**: No clustering or segmentation algorithms.
- **Not found in the current codebase**: No explainability (SHAP/LIME) — only tree-based insights.

### TODOs / Stubs / Placeholders

- **Search result: 0 matches** for `TODO|FIXME|XXX|HACK|placeholder|stub|NotImplemented|pass` across all `.py` files.

### Incomplete Implementations

- `notebooks/exploration.ipynb` — only 3 cells, exploration incomplete.
- `src/feature_engineering.py` — complete but **unused** (legacy code for old schema; not called by any current module).

### Unused Code

- `src/feature_engineering.py` — `add_engineered_features` is not imported or called by any module.
- `src/risk_agent.py` — `roi` parameter is accepted but discarded (`_ = roi`).
- `app.py` — `render_dashboard_section` is defined but **not called** from `main()` (the executive dashboard is used instead).

---

## PART 14: EXECUTION FLOW (Line-by-Line Trace of `app.py`)

1. **Line 3002–3003**: `if __name__ == "__main__": main()` — entry point.
2. **Line 2818–2822**: `st.set_page_config(...)` — page title, icon, layout.
3. **Line 2823**: `apply_dashboard_styles()` — injects CSS.
4. **Line 2824**: `render_top_navbar()` — renders nav, returns active page.
5. **Line 2826–2830**: Checks `REVENUE_MODEL_PATH` and `SUCCESS_MODEL_PATH` exist; errors if missing.
6. **Line 2832**: `load_reference_data()` — loads `final_business_dataset.csv`.
7. **Line 2833**: `load_city_options()` — loads city dropdown.
8. **Line 2834**: `load_cuisine_options()` — loads cuisine dropdown.
9. **Line 2835**: `init_scenario_state()` — initializes session state with defaults.
10. **Line 2836**: `build_scenario_from_state()` — reads session state into dict.
11. **Line 2838–2845**: `build_input_row()` — builds model input + display DataFrames.
12. **Line 2847**: Sets `Mapped Location` in display df.
13. **Line 2849**: `load_model_artifacts()` — loads both model artifacts.
14. **Line 2851–2864**: `align_input_to_artifact_feature_order()` for both models.
15. **Line 2866–2869**: Prints feature order debug info.
16. **Line 2871–2874**: Transforms inputs via preprocessors.
17. **Line 2876–2877**: `validate_transformed_feature_count()` for both models.
18. **Line 2879**: `raw_predicted_revenue = model.predict(revenue_features)[0]`.
19. **Line 2880**: `model_success_probability = get_success_probability(...)`.
20. **Line 2881**: `vote_summary = get_vote_summary(...)`.
21. **Line 2882**: `raw_success_vote_probability = vote_summary["success_probability"]`.
22. **Line 2884–2893**: `generate_footfall_sensitivity_df()` — builds sensitivity grid.
23. **Line 2894**: `save_sensitivity_plot()` — saves PNG.
24. **Line 2896–2905**: `interpolate_curve_value()` for smoothed revenue & probability.
25. **Line 2906**: `predicted_revenue_in_inr = predicted_revenue × 100000`.
26. **Line 2908–2912**: `MonteCarloSimulator.simulate()` — simulation.
27. **Line 2913–2916**: Extracts `expected_profit`, `variance`, `std_dev`, `profit_probability`.
28. **Line 2918–2923**: `FinancialAgent.evaluate()` — financial metrics.
29. **Line 2925–2933**: `RiskAgent.assess()` — risk metrics.
30. **Line 2935–2942**: `DecisionAgent.evaluate()` — decision score.
31. **Line 2944–2952**: `RAMDAAgent.evaluate()` — RAMDA score + decision.
32. **Line 2954–2966**: `StrategyAgent.generate_strategy()` — strategies.
33. **Line 2968–2982**: If `active_page == "Analytics"` → `render_analytics_page()` and return.
34. **Line 2984–2999**: Else → `render_executive_dashboard()` with all results.

---

## PART 15: IMPROVEMENT SUGGESTIONS

### Code Improvements

1. **Extract Prediction Agent into a standalone module** (`src/prediction_agent.py`) — currently embedded in `app.py`, making it hard to test/reuse.
2. **Remove unused code**: `src/feature_engineering.py` and `app.py:render_dashboard_section` are dead code.
3. **Use the `roi` parameter in `RiskAgent.assess()`** — currently discarded (`_ = roi`).
4. **Add type hints consistently** — some functions use `Dict[str, object]` where specific types would be clearer.
5. **Centralize constants** — model paths, weights, thresholds are scattered across files; create `src/config.py`.

### Refactoring Opportunities

1. **Create a `Pipeline` orchestrator class** to encapsulate the agent chain (Prediction → Simulation → Financial → Risk → Decision → RAMDA → Strategy) instead of repeating the chain in `app.py`, `full_system_test.py`, and `render_*_section` functions.
2. **DRY the prediction logic** — `predict_scenario` is duplicated in `full_system_test.py` and `sanity_test_simulation.py`.
3. **DRY the success probability extraction** — `_predict_success_probability` in `sanity_test.py` duplicates `get_success_probability` in `app.py`.

### Better Architecture

1. **Add a proper `PredictionAgent` class** with `predict()` method.
2. **Add a `PipelineResult` dataclass** to hold all agent outputs.
3. **Separate UI rendering from business logic** — move computation out of `render_*` functions.
4. **Add configuration via environment variables or YAML** for model paths, weights, thresholds.

### Performance Improvements

1. **Cache sensitivity analysis** — `generate_footfall_sensitivity_df` runs on every interaction; cache by input signature.
2. **Precompute feature importance** — already stored in artifacts; avoid recomputation.
3. **Use `n_jobs=-1` consistently** — some training uses `n_jobs=1`.

### Documentation Improvements

1. **Update README.md** to document all 7 agents, not just the Prediction Agent.
2. **Add docstrings to all public functions** — many lack them.
3. **Add a `docs/` folder** with architecture diagrams and API reference.
4. **Document the RAMDA formula** and its parameters (λ, thresholds) explicitly.

---

## PART 16: FINAL SUMMARY

### What Has Been Completed

- ✅ **Dataset engineering**: 3 source datasets fused into `final_business_dataset.csv` (36,936 rows, 8 columns, balanced Success).
- ✅ **Model training**: Revenue model (RandomForestRegressor, R²=0.997) and Success model (HistGradientBoostingClassifier, F1=0.935).
- ✅ **All 7 agents implemented**: Prediction, Simulation, Financial, Risk, Decision (AHP+TOPSIS), RAMDA, Strategy.
- ✅ **Streamlit dashboard**: Executive dashboard + Analytics workspace with 7 agent tabs.
- ✅ **Testing**: `src/sanity_test.py`, `full_system_test.py`, `sanity_test_simulation.py` all implemented and producing results.
- ✅ **Demonstrations**: `demo_calculations.py` and `ramda_demonstration/ramda_demo.py`.
- ✅ **Outputs**: All metrics, plots, feature order audits, and processed arrays generated.

### What Still Remains

- ⬜ **Notebook exploration** is incomplete (only 3 cells).
- ⬜ **README** needs updating to cover all agents.
- ⬜ **No unit tests** (only integration/sanity tests).
- ⬜ **No deployment configuration** (Docker, CI/CD).
- ⬜ **No API layer** (Streamlit only).

### Files Requiring Further Work

| File | Issue |
|------|-------|
| `notebooks/exploration.ipynb` | Incomplete exploration |
| `README.md` | Outdated — only covers Prediction Agent |
| `src/feature_engineering.py` | Unused legacy code |
| `app.py` | `render_dashboard_section` unused; Prediction Agent logic embedded |

### Production-Ready Modules

- ✅ `src/data_preprocessing.py`
- ✅ `src/train_regression.py`
- ✅ `src/train_classification.py`
- ✅ `src/simulation_agent.py`
- ✅ `src/financial_agent.py`
- ✅ `src/risk_agent.py`
- ✅ `src/decision_agent.py`
- ✅ `src/ramda_agent.py`
- ✅ `src/strategy_agent.py`
- ✅ `src/dashboard_utils.py`
- ✅ `src/utils.py`
- ✅ `src/evaluate.py`
- ✅ `src/build_master_dataset.py`
- ✅ `src/sanity_test.py`
- ✅ `app.py`

### Overall Project Completion Percentage

**~92%**

The core system is fully functional and production-ready. The remaining 8% consists of documentation updates, notebook completion, unit tests, and deployment configuration.