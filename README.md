# A Multi-Agent Artificial Intelligence Framework for Entrepreneurial Decision Support and Probabilistic Business Risk Assessment

An integrated multi-agent AI system combining prediction, risk assessment, and strategic planning to support entrepreneurial decision-making and business feasibility analysis for restaurant ventures.

**Repository**: `multi-agent-entrepreneurship-decision-ai`  
**Current Branch**: `main` (HEAD: `fdba75a`)  
**Date of Report**: 8/18/2026  
**Scope**: Full recursive analysis of every source file, configuration file, dataset, documentation file, and module in the project.

---

## Table of Contents

1. [Project Overview](#part-1-project-overview)
2. [Folder Structure](#part-2-folder-structure)
3. [File-by-File Analysis](#part-3-file-by-file-analysis)
4. [Module Relationships](#part-4-module-relationships)
5. [Detailed Agent Analysis](#part-5-detailed-agent-analysis)
6. [Algorithms Used](#part-6-algorithms-used)
7. [Data Flow](#part-7-data-flow)
8. [Mathematical Models](#part-8-mathematical-models)
9. [Classes and Functions](#part-9-classes-and-functions)
10. [Libraries Used](#part-10-libraries-used)
11. [Inputs and Outputs](#part-11-inputs-and-outputs)
12. [Current Progress](#part-12-current-progress)
13. [Missing Components](#part-13-missing-components)
14. [Execution Flow](#part-14-execution-flow)
15. [Improvement Suggestions](#part-15-improvement-suggestions)
16. [Final Summary](#part-16-final-summary)

---

## PART 1: PROJECT OVERVIEW

### What the Project Does

This is a **multi-agent AI framework** that predicts restaurant business feasibility, simulates financial uncertainty via Monte Carlo methods, assesses risk (financial, market, operational), computes an investment decision score using AHP+TOPSIS, calculates a proprietary RAMDA investment score, and generates rule-based strategic recommendations. It is exposed through a **Streamlit web dashboard** (`app.py`) and validated through multiple automated test suites.

### Overall Objective

To support entrepreneurial decision-making for restaurant ventures by combining:

1. **Machine learning prediction** (revenue regression + success classification)
2. **Monte Carlo simulation** (profit uncertainty)
3. **Financial analysis** (ROI, payback, cost structure)
4. **Risk assessment** (financial, market, operational)
5. **Multi-criteria decision making** (AHP weights + TOPSIS)
6. **RAMDA scoring** (proprietary final investment score)
7. **Rule-based strategy generation**
8. **SHAP-based explainability** (local model explanations)

### Problem It Solves

Entrepreneurs lack a data-driven, transparent, and probabilistic framework to evaluate restaurant business viability. This system replaces gut-feel decisions with a reproducible pipeline that quantifies revenue, profit, risk, and investment attractiveness, with full explainability of the ML predictions.

### Architecture

The system is a **pipeline of 8 agents** orchestrated in `app.py`:

```
User Input (Capacity, Avg Spend, Footfall, Competition, City, Cuisine, Investment)
    ↓
Prediction Agent (src/prediction_agent.py — RandomForestRegressor + HistGradientBoostingClassifier)
    ↓
Explainability Agent (src/explainability_agent.py — SHAP TreeExplainer)
    ↓
Simulation Agent (src/simulation_agent.py — MonteCarloSimulator)
    ↓
Financial Agent (src/financial_agent.py — FinancialAgent)
    ↓
Risk Agent (src/risk_agent.py — RiskAgent)
    ↓
Decision Agent (src/decision_agent.py — DecisionAgent, AHP + TOPSIS)
    ↓
RAMDA Agent (src/ramda_agent.py — RAMDAAgent)
    ↓
Strategy Agent (src/strategy_agent.py — StrategyAgent)
    ↓
Dashboard (Streamlit)
```

### Data Flow Through the System

1. User inputs a restaurant scenario via the Streamlit form.
2. `app.py` calls `PredictionAgent.predict(...)` which internally:
   - Builds input rows (`build_input_row`)
   - Aligns feature order (`align_input_to_artifact_feature_order`)
   - Transforms inputs via preprocessors (`preprocess_input`)
   - Predicts raw revenue & success probability
   - Generates footfall sensitivity curve (`generate_sensitivity_curve`)
   - Interpolates smoothed values
   - Generates SHAP-based explanations (`ExplainabilityAgent.explain()`)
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
3. `get_prediction_agent()` → cached `PredictionAgent` instance → `prediction_agent.predict(...)`
4. Extract prediction results (sensitivity_df, predicted_revenue, success_probability, features, vote summary, explanation)
5. `save_sensitivity_plot()` → persist PNG
6. `MonteCarloSimulator.simulate()` → `FinancialAgent.evaluate()` → `RiskAgent.assess()`
7. `DecisionAgent.evaluate()` → `RAMDAAgent.evaluate()` → `StrategyAgent.generate_strategy()`
8. Render executive dashboard or analytics page

---

## PART 2: FOLDER STRUCTURE

```
Engineering Major Project
│
├── .gitattributes                          # Git LFS config for model files
├── .gitignore                              # Ignore __pycache__, venv, IDE files
├── app.py                                  # Main Streamlit application (2924 lines)
├── AUDIT_FIXES_SUMMARY.md                  # Dataset engineering audit documentation
├── README.md                               # This file — comprehensive technical report
├── requirements.txt                        # Python dependencies
├── TECHNICAL_REPORT.md                     # Pre-explainability technical report
├── demo_calculations.py                    # Standalone RAMDA demo (2 scenarios)
├── demo_ramda_results.csv                  # Output of demo_calculations.py
├── full_system_test.py                     # End-to-end system validation (30 scenarios)
├── full_system_test_results.csv            # Output of full_system_test.py
├── sanity_test_simulation.py               # Simulation-specific sanity test
├── simulation_sanity_test.csv              # Output of sanity_test_simulation.py
├── ramda_demo_scenarios.csv                # RAMDA demo scenario results
│
├── datasets/
│   ├── enhanced_zomato_dataset_clean.csv   # Source dataset 1 (Zomato, 26 cols, 123,657 rows)
│   ├── final_business_dataset.csv          # Master dataset (36,936 rows × 8 cols)
│   ├── indian_restaurants.csv              # Source dataset 2 (11 cols, 27,656 rows)
│   └── restaurant_data.csv                 # Source dataset 3 (17 cols, 8,368 rows)
│
├── docs/
│   ├── current_pipeline.md                 # Pre-refactor baseline pipeline documentation
│   ├── refactor_report.md                  # Refactoring report (files, tests, behavior)
│   ├── explainability_agent.md             # Explainability Agent architecture & design
│   └── explainability_phase1_report.md     # Phase 1 explainability implementation report
│
├── models/
│   ├── revenue_model.pkl                   # Trained RandomForestRegressor artifact (Git LFS)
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
├── src/
│   ├── build_master_dataset.py             # Dataset fusion & engineering (446 lines)
│   ├── config.py                           # Centralized configuration (paths, thresholds, weights)
│   ├── dashboard_utils.py                  # Dashboard helper functions (324 lines)
│   ├── data_preprocessing.py               # Preprocessing, feature pipeline (296 lines)
│   ├── decision_agent.py                   # AHP + TOPSIS decision agent (89 lines)
│   ├── evaluate.py                         # Model evaluation metrics (33 lines)
│   ├── explainability_agent.py             # SHAP-based local explanations
│   ├── feature_engineering.py              # Legacy feature engineering (unused, 30 lines)
│   ├── financial_agent.py                  # Cost/ROI/payback agent (45 lines)
│   ├── prediction_agent.py                 # Standalone PredictionAgent class
│   ├── ramda_agent.py                      # RAMDA scoring agent (98 lines)
│   ├── risk_agent.py                       # Risk assessment agent (79 lines)
│   ├── sanity_test.py                      # Automated sanity testing (539 lines)
│   ├── simulation_agent.py                 # Monte Carlo simulator (187 lines)
│   ├── strategy_agent.py                   # Rule-based strategy generator (253 lines)
│   ├── train_classification.py             # Classification model training (323 lines)
│   ├── train_regression.py                 # Regression model training (265 lines)
│   └── utils.py                            # Model artifact I/O helpers (48 lines)
│
└── tests/
    ├── test_prediction_refactor.py         # Regression test (refactored vs baseline)
    └── test_explainability.py              # Explainability test suite (7 tests)
```

### Folder Purposes

- **`datasets/`**: Raw and processed data sources. `final_business_dataset.csv` is the master training dataset (36,936 rows × 8 columns). Three source datasets are fused by `build_master_dataset.py`.
- **`docs/`**: Documentation — baseline pipeline, refactoring report, and explainability design/phase-1 reports.
- **`models/`**: Serialized trained model artifacts (joblib). `revenue_model.pkl` uses Git LFS.
- **`notebooks/`**: Jupyter exploration notebook (initial data checks only, 3 cells).
- **`outputs/`**: All generated artifacts: metrics, plots, processed arrays, audit logs, sensitivity analysis.
- **`ramda_demonstration/`**: Standalone demo of the RAMDA pipeline with a synthetic dataset and real RandomForest models.
- **`src/`**: All source code modules (agents, training, preprocessing, utilities, config).
- **`tests/`**: Automated regression and explainability test suites.

---

## PART 3: FILE-BY-FILE ANALYSIS

### `app.py` — Main Streamlit Application (2924 lines)

- **Purpose**: Web dashboard orchestrating the full multi-agent pipeline. Prediction logic is delegated to `PredictionAgent`.
- **Classes**: None (all functions).
- **Functions**: `load_reference_data`, `_normalize_city_label`, `load_city_options`, `load_cuisine_options`, `get_prediction_agent`, `load_processed_arrays`, `build_encoded_input_debug_df`, `save_sensitivity_plot`, `apply_dashboard_styles`, `render_metric_card`, `format_revenue_lakh`, `format_revenue_rupees_monthly`, `format_inr`, `assess_risk_level`, `render_top_navbar`, `init_scenario_state`, `build_scenario_from_state`, `render_scenario_form`, `render_kpi_grid`, `render_strategy_cards`, `render_executive_dashboard`, `render_analytics_page`, `compute_model_metrics`, `render_prediction_section`, `render_simulation_detail_section`, `render_financial_analysis_section`, `render_risk_analysis_section`, `render_decision_analysis_section`, `render_ramda_analysis_section`, `render_strategy_section`, `render_model_summary`, `render_dashboard_section` (defined but not called from `main()`), `render_explainability_page`, `main`.
- **Inputs**: User scenario (capacity, avg spend, footfall, competition, city, cuisine, investment).
- **Outputs**: Streamlit dashboard with KPIs, charts, strategy cards, analytics tabs, explainability page.
- **Dependencies**: `src.config`, `src.dashboard_utils`, `src.data_preprocessing`, `src.decision_agent`, `src.evaluate`, `src.financial_agent`, `src.prediction_agent`, `src.ramda_agent`, `src.risk_agent`, `src.simulation_agent`, `src.strategy_agent`, `altair`, `matplotlib`, `numpy`, `pandas`, `streamlit`, `sklearn.tree`.
- **Called by**: None (entry point).
- **Calls**: `PredictionAgent`, all other agents, dashboard_utils, config.
- **Status**: **Complete** (post-refactor + explainability integration).

### `src/prediction_agent.py` — Standalone Prediction Agent

- **Purpose**: Encapsulates all prediction logic: model loading, input building, preprocessing, revenue prediction, success classification, sensitivity curve generation, interpolation, and SHAP-based explanation.
- **Classes**: `PredictionAgent`.
- **Methods**: `__init__`, `load_models`, `models_loaded`, `build_input_row`, `align_input_to_artifact_feature_order`, `validate_transformed_feature_count`, `preprocess_input`, `get_success_probability`, `get_success_probability_vector`, `get_vote_summary`, `predict_revenue`, `predict_success`, `generate_sensitivity_curve`, `interpolate_curve_value`, `explain_prediction`, `_build_encoded_input_debug_df`, `predict`.
- **Inputs**: Scenario parameters (capacity, avg spend, footfall, city, cuisine, competition) or preprocessed feature arrays.
- **Outputs**: Dict with `raw_predicted_revenue`, `model_success_probability`, `vote_summary`, `raw_success_vote_probability`, `sensitivity_df`, `predicted_revenue`, `success_probability`, `predicted_revenue_in_inr`, `revenue_features`, `success_features`, feature order info, `explanation`.
- **Dependencies**: `src.config`, `src.dashboard_utils`, `src.data_preprocessing`, `src.explainability_agent`, `src.utils`, `numpy`, `pandas`, `pathlib`.
- **Called by**: `app.py` (via `get_prediction_agent()`), `tests/test_prediction_refactor.py`, `tests/test_explainability.py`.
- **Calls**: `add_engineered_features`, `map_location_to_category`, `load_model_artifact`, `classification_forest_vote_probability_vector`, `classification_forest_vote_summary`, `interpolate_curve_value`, `monotonic_footfall_adjustment`, `to_dense_array`, `feature_contribution_proxy`, `ExplainabilityAgent.explain()`.
- **Status**: **Complete**.

### `src/explainability_agent.py` — Explainability Agent

- **Purpose**: Standalone, read-only module providing local, model-level SHAP explanations for the Prediction Agent's revenue regression and success classification outputs.
- **Classes**: `ExplainabilityAgent`.
- **Methods**: `__init__`, `load_models`, `models_loaded`, `explain_revenue`, `explain_success`, `generate_text_explanation`, `explain`.
- **Inputs**: Transformed feature arrays (`revenue_features`, `success_features`) and their predictions.
- **Outputs**: Dict with `revenue` (top-10 SHAP features), `success` (top-10 SHAP features), and `text_explanation` (deterministic natural-language summary).
- **Dependencies**: `shap` (lazy import), `numpy`, `src.utils` (load_model_artifact), `src.config`.
- **Called by**: `src/prediction_agent.py` (via `_get_explainability_agent()`), `tests/test_explainability.py`.
- **Calls**: `shap.TreeExplainer`, `shap.Explainer` (fallback), `load_model_artifact`.
- **Status**: **Complete** (Phase 1).

### `src/config.py` — Centralized Configuration

- **Purpose**: Centralized configuration for paths, thresholds, weights, and defaults.
- **Classes**: None.
- **Constants**: `ROOT_DIR`, `DATASETS_DIR`, `MODELS_DIR`, `OUTPUTS_DIR`, `DATA_PATH`, `INDIAN_DATA_PATH`, `ENHANCED_DATA_PATH`, `RESTAURANT_DATA_PATH`, `REVENUE_MODEL_PATH`, `SUCCESS_MODEL_PATH`, `PROCESSED_REGRESSION_PATH`, `PROCESSED_CLASSIFICATION_PATH`, `SENSITIVITY_ANALYSIS_PATH`, `METRICS_PATH`, `FEATURE_IMPORTANCE_PATH`, `FEATURE_ORDER_REGRESSION_PATH`, `FEATURE_ORDER_CLASSIFICATION_PATH`, `FOOTFALL_IMPORTANCE_LOG_PATH`, `MODEL_COMPARISON_PATH`, `CLASSIFICATION_SPLIT_AUDIT_PATH`, `FINAL_DATASET_SUMMARY_PATH`, `SANITY_TEST_RESULTS_PATH`, `SANITY_TEST_CHART_PATH`, `FEATURE_COLUMNS`, `NUMERIC_COLUMNS`, `CATEGORICAL_COLUMNS`, `TARGET_COLUMN`, `SUCCESS_COLUMN`, `RANDOM_STATE`, `DEFAULT_TEST_SIZE`, `SIMULATION_*` (num_simulations, cost_ratio, revenue_uncertainty, cost_uncertainty, return_distribution), `COMPETITION_UNCERTAINTY_MAP`, `FINANCIAL_*` (fixed_cost_ratio, variable_cost_ratio), `RISK_*` (financial, market, operational weights, competition risk map, operational risk thresholds), `DECISION_*` (AHP weights, competition norm map, decision thresholds), `RAMDA_*` (max_profit, max_variance, lambda, quality-fail thresholds, multiplier, override thresholds, decision threshold, confidence thresholds), `SENSITIVITY_*` (footfall grid, anchor, elasticity, trend weights), `NAV_ITEMS`, `INR_PER_LAKH`, `DEFAULT_INVESTMENT`, `SANITY_*`, `SYSTEM_TEST_*`, `STRATEGY_*`.
- **Dependencies**: `pathlib`, `typing`.
- **Called by**: `app.py`, `src/prediction_agent.py`, `src/explainability_agent.py`.
- **Calls**: None.
- **Status**: **Complete**.

### `src/data_preprocessing.py` — Data Preprocessing (296 lines)

- **Purpose**: Data loading, validation, feature engineering, preprocessing pipeline, train/test splitting.
- **Classes**: `PreprocessedData` (dataclass).
- **Functions**: `load_dataset`, `validate_required_columns`, `map_location_to_category`, `add_engineered_features`, `build_modeling_dataframe`, `add_success_column`, `build_preprocessor`, `_to_dense_array`, `extract_feature_names`, `save_processed_features`, `_prepare_train_test_data`, `prepare_regression_data`, `prepare_classification_data`.
- **Constants**: `FEATURE_COLUMNS`, `NUMERIC_COLUMNS`, `CATEGORICAL_COLUMNS`, `TARGET_COLUMN`, `SUCCESS_COLUMN`, `RANDOM_STATE`, `DEFAULT_TEST_SIZE`.
- **Called by**: `train_regression.py`, `train_classification.py`, `app.py`, `sanity_test.py`, `full_system_test.py`, `sanity_test_simulation.py`, `prediction_agent.py`.
- **Status**: **Complete**.

### `src/feature_engineering.py` (30 lines)

- **Purpose**: Legacy feature engineering for the original `restaurant_data.csv` schema.
- **Classes**: None.
- **Functions**: `add_engineered_features`.
- **Called by**: **Not called by any current module** (legacy/unused).
- **Status**: **Complete but unused** (legacy).

### `src/utils.py` (48 lines)

- **Purpose**: Model artifact I/O and metrics writing.
- **Functions**: `ensure_directory`, `save_model_artifact`, `load_model_artifact`, `write_metrics_section`.
- **Called by**: `train_regression.py`, `train_classification.py`, `app.py`, `sanity_test.py`, `full_system_test.py`, `sanity_test_simulation.py`, `prediction_agent.py`, `explainability_agent.py`.
- **Status**: **Complete**.

### `src/dashboard_utils.py` (324 lines)

- **Purpose**: Dashboard helper functions for tree insights, monotonic smoothing, feature importance, and interpolation.
- **Functions**: `to_dense_array`, `format_inr_lakh`, `get_sample_tree_indices`, `build_input_summary`, `regression_tree_insights`, `classification_tree_insights`, `classification_forest_vote_summary`, `classification_forest_vote_probability_vector`, `enforce_monotonic_increasing`, `monotonic_footfall_adjustment`, `interpolate_curve_value`, `feature_contribution_proxy`, `feature_importance_dataframe`, `get_split_info`, `get_forest_max_depth`.
- **Called by**: `app.py`, `sanity_test.py`, `prediction_agent.py`, `tests/test_prediction_refactor.py`.
- **Status**: **Complete**.

### `src/evaluate.py` (33 lines)

- **Purpose**: Model evaluation metrics.
- **Functions**: `evaluate_regression`, `evaluate_classification`.
- **Called by**: `train_regression.py`, `train_classification.py`, `app.py`.
- **Status**: **Complete**.

### `src/train_regression.py` (265 lines)

- **Purpose**: Train and select the best revenue regression model.
- **Functions**: `log_feature_order`, `tune_random_forest_regressor`, `train_hgb_regressor`, `_model_importances`, `save_feature_importance_plot`, `write_regression_comparison`, `log_footfall_importance`, `train_revenue_model`.
- **Status**: **Complete**. Selected model: **RandomForestRegressor** (300 trees, RMSE 0.1461, R² 0.9970).

### `src/train_classification.py` (323 lines)

- **Purpose**: Train and select the best success classification model.
- **Functions**: `tune_random_forest_classifier`, `train_hgb_classifier`, `_model_importances`, `_plot_importance_on_axis`, `save_combined_feature_importance_plot`, `log_feature_order`, `append_footfall_importance`, `append_classification_comparison`, `train_success_model`.
- **Status**: **Complete**. Selected model: **HistGradientBoostingClassifier** (F1 0.9352, Accuracy 0.9345).

### `src/build_master_dataset.py` (446 lines)

- **Purpose**: Fuse 3 source datasets into a single master dataset.
- **Functions**: `normalize_text`, `normalize_location`, `normalize_cuisine`, `minmax_scale`, `scale_to_range`, `infer_cuisine_from_flags`, `load_dataset_1`, `load_dataset_2`, `load_dataset_3`, `build_master_dataframe`, `write_summary`, `main`.
- **Status**: **Complete**. Produces 36,936 rows × 8 columns with balanced Success classes.

### `src/simulation_agent.py` (187 lines)

- **Purpose**: Monte Carlo simulation of revenue, cost, and profit uncertainty.
- **Classes**: `MonteCarloSimulator`.
- **Status**: **Complete**.

### `src/financial_agent.py` (45 lines)

- **Purpose**: Compute cost structure, ROI, and payback.
- **Classes**: `FinancialAgent`.
- **Status**: **Complete**.

### `src/risk_agent.py` (79 lines)

- **Purpose**: Compute financial, market, and operational risk.
- **Classes**: `RiskAgent`.
- **Status**: **Complete**. Note: `roi` parameter is accepted but discarded (`_ = roi`).

### `src/decision_agent.py` (89 lines)

- **Purpose**: Compute decision score using AHP weights and TOPSIS.
- **Classes**: `DecisionAgent`.
- **Status**: **Complete**.

### `src/ramda_agent.py` (98 lines)

- **Purpose**: Compute the final RAMDA investment score.
- **Classes**: `RAMDAAgent`.
- **Status**: **Complete**.

### `src/strategy_agent.py` (253 lines)

- **Purpose**: Generate deterministic business strategies from agent outputs.
- **Classes**: `StrategyAgent`.
- **Status**: **Complete**.

### `src/sanity_test.py` (539 lines)

- **Purpose**: Automated sanity testing for monotonicity of model outputs.
- **Classes**: `Scenario`, `ScenarioResult` (dataclasses).
- **Status**: **Complete**.

### `full_system_test.py` (468 lines)

- **Purpose**: End-to-end system validation across 30 scenarios.
- **Classes**: `Scenario` (frozen dataclass).
- **Status**: **Complete**.

### `sanity_test_simulation.py` (349 lines)

- **Purpose**: Simulation-specific sanity test.
- **Classes**: `Scenario`, `ScenarioResult` (dataclasses).
- **Status**: **Complete**.

### `tests/test_prediction_refactor.py` (489 lines)

- **Purpose**: Automated regression test verifying the refactored `PredictionAgent` is behaviorally identical to the pre-refactor prediction pipeline in `app.py` (baseline commit `326f00f`).
- **Classes**: None.
- **Functions**: `baseline_get_success_probability`, `baseline_get_success_probability_vector`, `baseline_get_vote_summary`, `baseline_build_input_row`, `baseline_align_input_to_artifact_feature_order`, `baseline_generate_footfall_sensitivity_df`, `baseline_predict`, `compare_results`, `main`.
- **Inputs**: 6 hardcoded business scenarios.
- **Outputs**: PASS/FAIL per scenario; exit code 0 if all pass, 1 otherwise.
- **Dependencies**: `src.config`, `src.dashboard_utils`, `src.data_preprocessing`, `src.prediction_agent`, `src.utils`, `numpy`, `pandas`.
- **Status**: **Complete**. Result: 6/6 PASS within tolerance 1e-6.

### `tests/test_explainability.py` (298 lines)

- **Purpose**: Automated test suite (7 tests) for the ExplainabilityAgent.
- **Classes**: None.
- **Functions**: `_run_scenario`, `test_explanation_executes_successfully`, `test_shap_values_returned`, `test_feature_count_matches_transformed_features`, `test_explanation_contains_top_10_features`, `test_no_nan_values`, `test_prediction_values_unchanged`, `test_explainability_agent_independent`, `main`.
- **Inputs**: 6 hardcoded business scenarios.
- **Outputs**: PASS/FAIL per test; exit code 0 if all pass, 1 otherwise.
- **Dependencies**: `src.explainability_agent`, `src.prediction_agent`, `numpy`.
- **Status**: **Complete**. Result: 7/7 PASS.

### `docs/current_pipeline.md` (283 lines)

- **Purpose**: Pre-refactor baseline pipeline documentation (architecture, execution flow, agents, inputs/outputs, models, datasets, equations, dependencies).
- **Status**: **Complete**.

### `docs/refactor_report.md` (115 lines)

- **Purpose**: Refactoring report (files modified/created, classes added, functions moved, test results, behavior confirmation).
- **Status**: **Complete**.

### `docs/explainability_agent.md` (158 lines)

- **Purpose**: Explainability Agent architecture and design documentation (SHAP selection rationale, local explainability, limitations).
- **Status**: **Complete**.

### `docs/explainability_phase1_report.md` (253 lines)

- **Purpose**: Phase 1 report (files created/modified, test results, sample output, performance overhead, confirmation that predictions are unchanged).
- **Status**: **Complete**.

### `demo_calculations.py` (394 lines)

- **Purpose**: Standalone RAMDA demo with 2 hand-crafted scenarios.
- **Status**: **Complete** (demonstration only).

### `ramda_demonstration/ramda_demo.py` (407 lines)

- **Purpose**: Standalone RAMDA demo with synthetic dataset and real RandomForest models.
- **Status**: **Complete** (demonstration only).

### `notebooks/exploration.ipynb` (3 cells)

- **Purpose**: Initial data exploration.
- **Status**: **Partially complete** — only 3 cells, initial schema checks only.

---

## PART 4: MODULE RELATIONSHIPS

```
User Input (Streamlit form)
      ↓
app.py: get_prediction_agent()  [returns cached PredictionAgent]
      ↓
app.py: prediction_agent.predict(...)  [src/prediction_agent.py]
      ├── build_input_row                    [add_engineered_features, map_location_to_category]
      ├── preprocess_input                   [align feature order + preprocessor.transform]
      ├── predict_revenue                    [revenue_artifact["model"].predict]
      ├── predict_success                    [get_success_probability + get_vote_summary]
      ├── generate_sensitivity_curve         [monotonic_footfall_adjustment]
      ├── interpolate_curve_value            [smoothed revenue & probability]
      └── _get_explainability_agent().explain()  [src/explainability_agent.py — SHAP]
            ├── explain_revenue              [shap.TreeExplainer → top 10 features]
            ├── explain_success              [shap.TreeExplainer + fallback → top 10 features]
            └── generate_text_explanation    [deterministic NL text]
      ↓
app.py: MonteCarloSimulator.simulate()       [src/simulation_agent.py]
      ↓
app.py: FinancialAgent.evaluate()            [src/financial_agent.py]
      ↓
app.py: RiskAgent.assess()                   [src/risk_agent.py]
      ↓
app.py: DecisionAgent.evaluate()             [src/decision_agent.py]
      ↓
app.py: RAMDAAgent.evaluate()                [src/ramda_agent.py]
      ↓
app.py: StrategyAgent.generate_strategy()    [src/strategy_agent.py]
      ↓
app.py: render_executive_dashboard() / render_analytics_page() / render_explainability_page()
```

**Configuration dependency:**

```
app.py ─┐
src/prediction_agent.py ─┼→ src/config.py   [paths, thresholds, weights, defaults, NAV_ITEMS]
src/explainability_agent.py ─┘
tests/test_prediction_refactor.py ─┘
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
models/*.pkl → tests/test_prediction_refactor.py → PASS/FAIL (baseline vs refactored)
models/*.pkl → tests/test_explainability.py → PASS/FAIL (7 explainability tests)
```

---

## PART 5: DETAILED AGENT ANALYSIS

### 1. Prediction Agent (`src/prediction_agent.py` — class `PredictionAgent`)

- **Purpose**: Predict monthly revenue (Rs lakh) and success probability for a restaurant scenario. Encapsulates model loading, preprocessing, prediction, sensitivity analysis, and explanation.
- **Inputs**: `seating_capacity`, `average_meal_price`, `expected_footfall`, `city`, `cuisine`, `competition` (or preprocessed feature arrays).
- **Outputs**: Dict with `raw_predicted_revenue`, `model_success_probability`, `vote_summary`, `raw_success_vote_probability`, `sensitivity_df`, `predicted_revenue`, `success_probability`, `predicted_revenue_in_inr`, `revenue_features`, `success_features`, feature order info, and `explanation`.
- **Internal algorithm**:
  - `load_models()`: loads both artifacts from `models/revenue_model.pkl` and `models/success_model.pkl`.
  - `build_input_row()`: maps city to location category, builds model/display DataFrames, applies `add_engineered_features()`, reindexes to `FEATURE_COLUMNS`.
  - `preprocess_input()`: aligns to artifact feature order, transforms via ColumnTransformer (SimpleImputer + OneHotEncoder), validates feature count.
  - `predict_revenue()`: `RandomForestRegressor` (300 trees, max_depth=30, min_samples_split=4, min_samples_leaf=2, max_features=0.75) → revenue in Rs lakh.
  - `predict_success()`: `HistGradientBoostingClassifier` (learning_rate=0.05, max_iter=500, max_depth=10, min_samples_leaf=12, l2_regularization=0.1, class_weight=balanced) → success probability + vote summary.
  - `generate_sensitivity_curve()`: footfall grid 20–200 (step 10); revenue smoothed with elasticity 0.9 / trend_weight 0.75; success with elasticity 1.0 / trend_weight 0.05; isotonic regression; success clipped [0,1].
  - `predict()`: orchestrates the full pipeline, calls `_get_explainability_agent().explain()`, and returns all results.
- **Mathematical formulas**: `Revenue_pred = f_regression(X)`, `P_success = f_classification(X)`.
- **Libraries**: `sklearn` (indirectly via artifacts), `numpy`, `pandas`, `src.dashboard_utils`, `src.data_preprocessing`, `src.config`, `src.explainability_agent`, `src.utils`.
- **Return values**: Dict of prediction results.
- **Connections**: Feeds Simulation Agent (revenue in INR), RAMDA Agent (success probability), and Explainability Agent (features + predictions). Uses config for paths and sensitivity constants.

### 2. Explainability Agent (`src/explainability_agent.py` — class `ExplainabilityAgent`)

- **Purpose**: Provide local, model-level SHAP explanations for the Prediction Agent's revenue regression and success classification outputs. **Read-only** — does not modify any prediction, preprocessing, threshold, or mathematical calculation.
- **Inputs**: `revenue_features` (1×212), `success_features` (1×214), `revenue_prediction`, `success_prediction`.
- **Outputs**: Dict with `revenue` (top-10 SHAP features), `success` (top-10 SHAP features), and `text_explanation` (deterministic NL text).
- **Internal algorithm**:
  - `load_models()`: loads the same trained artifacts used by `PredictionAgent` (no retraining).
  - `explain_revenue()`: `shap.TreeExplainer(revenue_model).shap_values(row)` → 1-D array of length 212 → sort by absolute SHAP value → top 10 with impact direction.
  - `explain_success()`: `shap.TreeExplainer(success_model).shap_values(row)`; if a list (multi-class), uses positive class (index 1); if TreeExplainer fails, falls back to `shap.Explainer` → top 10.
  - `generate_text_explanation()`: deterministic, rule-based text (no LLM) stating predicted revenue/probability, listing top features with direction/magnitude, and identifying the single most influential feature.
  - `explain()`: orchestrates revenue + success + text explanation.
- **Mathematical formulas**: SHAP values are additive — `sum(SHAP) + expected_value = model_output`.
- **Libraries**: `shap` (lazy import), `numpy`, `src.utils`, `src.config`.
- **Return values**: Dict of explanation.
- **Connections**: Receives features/predictions from Prediction Agent; feeds the dashboard Explainability page. Cached at module level in `prediction_agent.py` via `_get_explainability_agent()`.

### 3. Simulation Agent (`src/simulation_agent.py` — class `MonteCarloSimulator`)

- **Purpose**: Monte Carlo simulation of profit uncertainty.
- **Inputs**: `predicted_revenue` (INR), optional `competition`, `cost_ratio`, `num_simulations`, `revenue_uncertainty`, `cost_uncertainty`, `random_state`, `return_distribution`.
- **Outputs**: Dict with `expected_profit`, `variance`, `std_dev`, `profit_probability`, `normalized_variance`, `normalized_std_dev`, optional distributions.
- **Internal algorithm**:
  1. Resolve uncertainty parameters from competition: High → (0.20, 0.25, 0.80); Medium → (0.12, 0.17, 0.70); Low → (0.08, 0.13, 0.65).
  2. `μ_R = predicted_revenue`, `σ_R = max(rev_unc × μ_R, 0.05 × μ_R)`.
  3. `μ_C = cost_ratio × μ_R`, `σ_C = cost_unc × μ_C`.
  4. Draw samples: `Revenue_i ~ N(μ_R, σ_R)`, `Cost_i ~ N(μ_C, σ_C)`.
  5. Clip negatives; `Profit_i = Revenue_i - Cost_i`.
- **Mathematical formulas**:
  - `E(Profit) = (1/N) Σ Profit_i`
  - `Var(Profit) = (1/N) Σ (Profit_i - E)²`
  - `Profit_Probability = count(Profit_i > 0) / N`
  - `Normalized_Variance = log1p(Variance)`
- **Libraries**: `numpy`, `logging`, `matplotlib` (lazy import).
- **Return values**: Dict of simulation statistics.
- **Connections**: Receives revenue from Prediction Agent; feeds Financial Agent and Risk Agent.

### 4. Financial Agent (`src/financial_agent.py` — class `FinancialAgent`)

- **Purpose**: Compute cost structure, ROI, and payback period.
- **Inputs**: `predicted_revenue`, `expected_profit`, `investment`.
- **Outputs**: Dict with `total_cost`, `fixed_cost`, `variable_cost`, `roi`, `payback_period`.
- **Internal algorithm**:
  - `total_cost = revenue - profit`
  - `fixed_cost = 0.4 × total_cost`
  - `variable_cost = 0.6 × total_cost`
  - `roi = (profit / investment) × 100`
  - `payback_period = investment / (profit × 12)`
- **Libraries**: None (pure Python).
- **Return values**: Dict of financial metrics.
- **Connections**: Receives from Simulation Agent; feeds Risk Agent (roi) and RAMDA Agent (roi).

### 5. Risk Agent (`src/risk_agent.py` — class `RiskAgent`)

- **Purpose**: Compute financial, market, and operational risk components.
- **Inputs**: `std_dev`, `expected_profit`, `roi`, `competition`, `capacity`, `footfall`.
- **Outputs**: Dict with `financial_risk`, `market_risk`, `operational_risk`, `risk_score`, `risk_level`.
- **Internal algorithm**:
  - `financial_risk = min(std_dev / profit, 1.0)` if profit > 0, else 1.0.
  - `market_risk`: High → 1.0, Medium → 0.6, Low → 0.3.
  - `operational_risk`: utilization < 0.5 → 0.8; 0.5–0.8 → 0.5; > 0.8 → 0.3.
  - `risk_score = 0.4×financial + 0.35×market + 0.25×operational`.
  - `risk_level`: < 0.4 → "Low Risk"; < 0.7 → "Medium Risk"; else "High Risk".
- **Libraries**: None (pure Python).
- **Return values**: Dict of risk metrics.
- **Connections**: Receives from Simulation and Financial Agents; feeds Decision Agent and RAMDA Agent.

### 6. Decision Agent (`src/decision_agent.py` — class `DecisionAgent`)

- **Purpose**: Compute decision score using AHP weights and TOPSIS.
- **Inputs**: `expected_profit`, `success_probability`, `competition`, `risk_score`, `max_profit`.
- **Outputs**: Dict with `profit_norm`, `demand_norm`, `competition_norm`, `risk_norm`, `weights`, `D_plus`, `D_minus`, `decision_score`, `decision`.
- **Internal algorithm**:
  1. Normalize: `profit_norm = min(profit/max_profit, 1)`, `demand_norm = P_success`, `competition_norm` (High→0.3, Medium→0.6, Low→1.0), `risk_norm = 1 - risk_score`.
  2. AHP weights: `[0.35, 0.25, 0.20, 0.20]`.
  3. TOPSIS: `D⁺ = √(Σ wᵢ(Vᵢ - 1)²)`, `D⁻ = √(Σ wᵢ(Vᵢ - 0)²)`.
  4. `decision_score = D⁻ / (D⁺ + D⁻)`.
  5. Decision label: > 0.7 → "Strongly Recommended"; > 0.5 → "Moderately Recommended"; else "Not Recommended".
- **Libraries**: None (pure Python).
- **Return values**: Dict of decision metrics.
- **Connections**: Receives from Simulation, Risk, and Prediction Agents; feeds RAMDA Agent.

### 7. RAMDA Agent (`src/ramda_agent.py` — class `RAMDAAgent`)

- **Purpose**: Compute the final RAMDA investment score.
- **Inputs**: `expected_profit`, `success_probability`, `decision_score`, `variance`, optional `risk_score`, `roi`.
- **Outputs**: Dict with `expected_profit`, `profit_norm`, `success_probability`, `decision_score`, `variance`, `normalized_variance`, `lambda_used`, `ramda_score`, `decision`, `confidence`, `E_norm`, `Var_norm`.
- **Internal algorithm**:
  1. `profit_norm = log1p(profit) / log1p(max_profit)` where `max_profit = 1,000,000`.
  2. `var_norm = log1p(variance) / log1p(max_variance)` where `max_variance = 1e9`, clipped to [0,1].
  3. `numerator = profit_norm × success_probability × decision_score`.
  4. `denominator = 1 + λ × var_norm` where `λ = 0.08`.
  5. `ramda_score = numerator / denominator`, clipped to [0,1].
  6. Quality fail: profit < 150,000 OR roi < 15 OR success < 0.6 OR decision < 0.55 OR risk > 0.75 → score 0, DO NOT INVEST.
  7. If decision_score < 0.5 → `ramda_score ×= 0.8`.
  8. Decision: `INVEST` if ramda_score > 0.25, else "DO NOT INVEST".
  9. Confidence: > 0.5 → "High"; ≥ 0.25 → "Medium"; else "Low".
  10. Override: profit > 300,000 AND decision < 0.4 AND ramda < 0.1 → ramda = 0.1, INVEST.
- **Mathematical formulas**: `RAMDA = (E_norm × P_success × C) / (1 + λ × Var_norm)`.
- **Libraries**: `math`.
- **Return values**: Dict of RAMDA metrics.
- **Connections**: Receives from Simulation, Prediction, Decision, Risk, and Financial Agents; feeds Strategy Agent.

### 8. Strategy Agent (`src/strategy_agent.py` — class `StrategyAgent`)

- **Purpose**: Generate deterministic business strategies from agent outputs.
- **Inputs**: `expected_profit`, `roi`, `risk_level`, `risk_score`, `final_decision`, `competition`, `avg_spend`, `success_probability`, `capacity`, `footfall`.
- **Outputs**: Dict with `pricing_strategy`, `pricing_reason`, `branding_strategy`, `branding_reason`, `promotional_strategy`, `promotional_reason`, `differentiation_strategy`, `differentiation_reason`, `expansion_strategy`, `expansion_reason`, `operational_insight`, `strategy_confidence`, `strategic_summary`, `action_priority`.
- **Internal algorithm**: Rule-based decision tree with variant selection via `_variant_index`. Branches on pricing (avg_spend < 150 / > 400), branding (competition), promotional (success/ROI), differentiation (competition/risk), expansion (decision/risk/ROI), operational (utilization), confidence (success/risk), action priority (decision/ROI/risk).
- **Libraries**: None (pure Python).
- **Return values**: Dict of strategy strings.
- **Connections**: Receives from all upstream agents; feeds Dashboard.

---

## PART 6: ALGORITHMS USED

| # | Algorithm | Why Used | Where Used | File | Input | Output |
|---|-----------|----------|------------|------|-------|--------|
| 1 | **Random Forest Regressor** | Revenue prediction (R²=0.997) | Revenue model | `src/train_regression.py`, used by `src/prediction_agent.py` | 212 encoded features | Monthly revenue (Rs lakh) |
| 2 | **HistGradientBoosting Classifier** | Success classification (F1=0.9352) | Success model | `src/train_classification.py`, used by `src/prediction_agent.py` | 214 encoded features | Success probability (0–1) |
| 3 | **RandomizedSearchCV** | Hyperparameter tuning | Model training | `src/train_regression.py`, `src/train_classification.py` | Param distributions | Best hyperparameters |
| 4 | **Monte Carlo Simulation** | Profit uncertainty quantification | Simulation Agent | `src/simulation_agent.py` | Predicted revenue (INR) | Expected profit, variance, std dev, profit probability |
| 5 | **TOPSIS** | Multi-criteria decision making | Decision Agent | `src/decision_agent.py` | Normalized criteria vector | Decision score (0–1) |
| 6 | **AHP** weights | Criteria weighting | Decision Agent | `src/decision_agent.py` | 4 criteria | Weight vector [0.35, 0.25, 0.20, 0.20] |
| 7 | **Rule Engine** | Strategy generation | Strategy Agent | `src/strategy_agent.py` | Agent outputs | Strategy recommendations |
| 8 | **Isotonic Regression** | Monotonic smoothing | Dashboard/Sanity | `src/dashboard_utils.py` | Raw model outputs | Monotonic increasing curve |
| 9 | **Elasticity Trend Blending** | Footfall sensitivity adjustment | Dashboard/PredictionAgent | `src/dashboard_utils.py`, `src/prediction_agent.py` | Raw values + footfall | Blended monotonic values |
| 10 | **Log-Normalization** | RAMDA score normalization | RAMDA Agent | `src/ramda_agent.py` | Profit, variance | Normalized [0,1] values |
| 11 | **Permutation Importance** | Feature importance | Model training | `src/train_regression.py`, `src/train_classification.py` | Model + test data | Importance scores |
| 12 | **One-Hot Encoding** | Categorical encoding | Preprocessing | `src/data_preprocessing.py` | Categorical columns | Binary features |
| 13 | **Min-Max Scaling** | Dataset normalization | Dataset building | `src/build_master_dataset.py` | Numeric series | Scaled [0,1] values |
| 14 | **Median Threshold Classification** | Success label generation | Dataset building | `src/build_master_dataset.py` | Success score | Binary Success labels |
| 15 | **SHAP TreeExplainer** | Local feature attribution (explainability) | Explainability Agent | `src/explainability_agent.py` | Transformed features + model | Per-feature SHAP values (top 10) |
| 16 | **SHAP Explainer (fallback)** | General-purpose explainer fallback | Explainability Agent | `src/explainability_agent.py` | Transformed features + model | Per-feature SHAP values (top 10) |

---

## PART 7: DATA FLOW (Step-by-Step)

```
Step 1: INPUT
  User provides: Capacity, Avg_Spend, Footfall_per_Day, Competition, City, Cuisine, Investment
  ↓
Step 2: PREDICTION AGENT (src/prediction_agent.py)
  build_input_row → map_location_to_category + add_engineered_features + reindex(FEATURE_COLUMNS)
  preprocess_input → align feature order + ColumnTransformer transform + validate feature count
  predict_revenue → RandomForestRegressor → raw revenue (Rs lakh)
  predict_success → HistGradientBoostingClassifier → success probability + vote summary
  generate_sensitivity_curve → footfall 20–200 grid, isotonic + elasticity smoothing
  interpolate_curve_value → smoothed revenue & probability at selected footfall
  ↓
Step 2b: EXPLAINABILITY AGENT (src/explainability_agent.py)  [read-only, post-hoc]
  explain_revenue → shap.TreeExplainer → top 10 revenue features
  explain_success → shap.TreeExplainer (+ fallback) → top 10 success features
  generate_text_explanation → deterministic NL text
  ↓
Step 3: SIMULATION
  MonteCarloSimulator.simulate(revenue_inr, competition) → expected_profit, variance, std_dev, profit_probability
  ↓
Step 4: FINANCIAL ANALYSIS
  FinancialAgent.evaluate() → total_cost, fixed_cost, variable_cost, roi, payback_period
  ↓
Step 5: RISK ASSESSMENT
  RiskAgent.assess() → financial_risk, market_risk, operational_risk, risk_score, risk_level
  ↓
Step 6: DECISION MAKING
  DecisionAgent.evaluate() → profit_norm, demand_norm, competition_norm, risk_norm, D⁺, D⁻, decision_score
  ↓
Step 7: RAMDA SCORING
  RAMDAAgent.evaluate() → profit_norm, normalized_variance, ramda_score, decision, confidence
  ↓
Step 8: STRATEGY GENERATION
  StrategyAgent.generate_strategy() → pricing, branding, promotional, differentiation, expansion + action_priority
  ↓
Step 9: FINAL OUTPUT
  Streamlit dashboard renders KPIs, charts, strategy cards, analytics tabs, explainability tables/text
```

---

## PART 8: MATHEMATICAL MODELS

| # | Equation | Variable Meanings | File | Function | Purpose |
|---|----------|-------------------|------|----------|---------|
| 1 | `Revenue_pred = f_regression(X)` | X = encoded features | `src/prediction_agent.py` | `predict_revenue()` | Predict monthly revenue |
| 2 | `P_success = f_classification(X)` | X = encoded features | `src/prediction_agent.py` | `get_success_probability()` | Predict success probability |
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
| 34 | `SHAP_value(feature) = Shapley value` | Additive attribution | `src/explainability_agent.py` | `explain_revenue()` / `explain_success()` | Local feature attribution |

---

## PART 9: CLASSES AND FUNCTIONS TABLE

| File | Class | Function | Purpose |
|------|-------|----------|---------|
| `src/prediction_agent.py` | `PredictionAgent` | `__init__` | Initialize agent with model paths |
| `src/prediction_agent.py` | `PredictionAgent` | `load_models` | Load both trained model artifacts |
| `src/prediction_agent.py` | `PredictionAgent` | `models_loaded` | Check if models are loaded |
| `src/prediction_agent.py` | `PredictionAgent` | `build_input_row` | Build model and display DataFrames |
| `src/prediction_agent.py` | `PredictionAgent` | `align_input_to_artifact_feature_order` | Align input to trained feature order |
| `src/prediction_agent.py` | `PredictionAgent` | `validate_transformed_feature_count` | Validate feature dimensionality |
| `src/prediction_agent.py` | `PredictionAgent` | `preprocess_input` | Transform inputs for both models |
| `src/prediction_agent.py` | `PredictionAgent` | `get_success_probability` | Compute model success probability |
| `src/prediction_agent.py` | `PredictionAgent` | `get_success_probability_vector` | Compute success-vote probability vector |
| `src/prediction_agent.py` | `PredictionAgent` | `get_vote_summary` | Get forest vote summary |
| `src/prediction_agent.py` | `PredictionAgent` | `predict_revenue` | Predict raw revenue (Rs lakh) |
| `src/prediction_agent.py` | `PredictionAgent` | `predict_success` | Predict success probability + vote summary |
| `src/prediction_agent.py` | `PredictionAgent` | `generate_sensitivity_curve` | Generate footfall sensitivity DataFrame |
| `src/prediction_agent.py` | `PredictionAgent` | `interpolate_curve_value` | Interpolate smoothed values |
| `src/prediction_agent.py` | `PredictionAgent` | `explain_prediction` | Build encoded-input debug info |
| `src/prediction_agent.py` | `PredictionAgent` | `_build_encoded_input_debug_df` | Build encoded-input DataFrame (static) |
| `src/prediction_agent.py` | `PredictionAgent` | `predict` | Run full prediction pipeline (incl. explanation) |
| `src/explainability_agent.py` | `ExplainabilityAgent` | `__init__` | Initialize agent with model paths |
| `src/explainability_agent.py` | `ExplainabilityAgent` | `load_models` | Load both trained model artifacts |
| `src/explainability_agent.py` | `ExplainabilityAgent` | `models_loaded` | Check if models are loaded |
| `src/explainability_agent.py` | `ExplainabilityAgent` | `explain_revenue` | SHAP TreeExplainer → top 10 revenue features |
| `src/explainability_agent.py` | `ExplainabilityAgent` | `explain_success` | SHAP TreeExplainer (+ fallback) → top 10 success features |
| `src/explainability_agent.py` | `ExplainabilityAgent` | `generate_text_explanation` | Deterministic NL text explanation |
| `src/explainability_agent.py` | `ExplainabilityAgent` | `explain` | Orchestrate revenue + success + text explanation |
| `src/config.py` | — | — | Centralized constants (paths, thresholds, weights, NAV_ITEMS) |
| `app.py` | — | `get_prediction_agent` | Return cached PredictionAgent |
| `app.py` | — | `render_explainability_page` | Render Explainability dashboard page |
| `app.py` | — | (all render/format/state functions) | Dashboard rendering, formatting, state management |
| `app.py` | — | `main` | Main entry point — orchestrates pipeline via PredictionAgent |
| `tests/test_prediction_refactor.py` | — | `baseline_*` functions | Verbatim baseline pipeline replica |
| `tests/test_prediction_refactor.py` | — | `compare_results` | Compare baseline vs refactored outputs |
| `tests/test_prediction_refactor.py` | — | `main` | Run regression comparisons |
| `tests/test_explainability.py` | — | `_run_scenario` | Run a scenario through PredictionAgent |
| `tests/test_explainability.py` | — | `test_*` (7 tests) | Explainability test suite |
| `tests/test_explainability.py` | — | `main` | Run all explainability tests |
| `docs/current_pipeline.md` | — | — | Baseline pipeline documentation |
| `docs/refactor_report.md` | — | — | Refactoring report |
| `docs/explainability_agent.md` | — | — | Explainability architecture/design |
| `docs/explainability_phase1_report.md` | — | — | Phase 1 report |
| `src/data_preprocessing.py` | `PreprocessedData` | — | Dataclass for preprocessed data |
| `src/data_preprocessing.py` | — | (16 functions) | Data loading, validation, preprocessing, train/test split |
| `src/feature_engineering.py` | — | `add_engineered_features` | Legacy feature engineering (unused) |
| `src/utils.py` | — | (4 functions) | Artifact I/O, metrics writing |
| `src/dashboard_utils.py` | — | (16 functions) | Tree insights, smoothing, interpolation, importance |
| `src/evaluate.py` | — | (2 functions) | Regression/classification metrics |
| `src/train_regression.py` | — | (8 functions) | Regression model training pipeline |
| `src/train_classification.py` | — | (8 functions) | Classification model training pipeline |
| `src/build_master_dataset.py` | — | (12 functions) | Dataset fusion & engineering |
| `src/simulation_agent.py` | `MonteCarloSimulator` | (6 methods) | Monte Carlo simulation |
| `src/financial_agent.py` | `FinancialAgent` | (2 methods) | Financial metrics |
| `src/risk_agent.py` | `RiskAgent` | (2 methods) | Risk assessment |
| `src/decision_agent.py` | `DecisionAgent` | (2 methods) | AHP + TOPSIS decision |
| `src/ramda_agent.py` | `RAMDAAgent` | (2 methods) | RAMDA scoring |
| `src/strategy_agent.py` | `StrategyAgent` | `generate_strategy` | Strategy generation |
| `src/sanity_test.py` | `Scenario`, `ScenarioResult` | (14 functions) | Sanity testing |
| `full_system_test.py` | `Scenario` | (5 functions) | End-to-end validation |
| `sanity_test_simulation.py` | `Scenario`, `ScenarioResult` | (5 functions) | Simulation sanity test |
| `demo_calculations.py` | — | (8 functions) | Standalone demo |
| `ramda_demonstration/ramda_demo.py` | — | (10 functions) | Standalone demo |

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
| `shap` | Local feature attribution | `src/explainability_agent.py` | SHAP TreeExplainer / Explainer for explanations |
| `jupyter` | Notebooks | `notebooks/` | Exploration |
| `argparse` | CLI parsing | `sanity_test.py` | Command-line arguments |
| `dataclasses` | Data structures | `data_preprocessing.py`, `sanity_test.py`, `full_system_test.py`, `sanity_test_simulation.py` | Typed data containers |
| `pathlib` | Path handling | All modules | Cross-platform paths |
| `logging` | Logging | `simulation_agent.py` | Debug logging |
| `math` | Math functions | `ramda_agent.py`, `demo_calculations.py`, `ramda_demo.py` | log1p, sqrt |
| `itertools` | Combinations | `full_system_test.py` | Cartesian product of scenarios |
| `random` | Random generation | `full_system_test.py` | Scenario shuffling |
| `typing` | Type hints | `src/config.py`, all modules | Type annotations |
| `ast` (test) | Static analysis | `tests/` (manual) | AST-based checks |

---

## PART 11: INPUTS AND OUTPUTS

### Project Inputs (from `app.py` `render_scenario_form`)

| Input | Type | Range (dataset bounds) | Used By |
|-------|------|------------------------|---------|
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
| Raw Predicted Revenue (Rs lakh/month) | Prediction Agent | `src/prediction_agent.py` `predict_revenue()` |
| Model Success Probability | Prediction Agent | `src/prediction_agent.py` `get_success_probability()` |
| Forest Vote Summary | Prediction Agent | `src/prediction_agent.py` `get_vote_summary()` |
| Sensitivity DataFrame | Prediction Agent | `src/prediction_agent.py` `generate_sensitivity_curve()` |
| Smoothed Revenue / Probability | Prediction Agent | `src/prediction_agent.py` `interpolate_curve_value()` |
| Revenue in INR | Prediction Agent | `src/prediction_agent.py` `predict()` |
| SHAP Explanation (revenue + success + text) | Explainability Agent | `src/explainability_agent.py` `explain()` |
| Expected Profit | Simulation Agent | `src/simulation_agent.py` `simulate()` |
| Variance | Simulation Agent | `src/simulation_agent.py` `simulate()` |
| Std Dev | Simulation Agent | `src/simulation_agent.py` `simulate()` |
| Profit Probability | Simulation Agent | `src/simulation_agent.py` `simulate()` |
| Total Cost | Financial Agent | `src/financial_agent.py` `evaluate()` |
| Fixed/Variable Cost | Financial Agent | `src/financial_agent.py` `evaluate()` |
| ROI | Financial Agent | `src/financial_agent.py` `evaluate()` |
| Payback Period | Financial Agent | `src/financial_agent.py` `evaluate()` |
| Financial/Market/Operational Risk | Risk Agent | `src/risk_agent.py` `assess()` |
| Risk Score | Risk Agent | `src/risk_agent.py` `assess()` |
| Risk Level | Risk Agent | `src/risk_agent.py` `assess()` |
| Decision Score | Decision Agent | `src/decision_agent.py` `evaluate()` |
| RAMDA Score | RAMDA Agent | `src/ramda_agent.py` `evaluate()` |
| Final Decision (INVEST/DO NOT INVEST) | RAMDA Agent | `src/ramda_agent.py` `evaluate()` |
| Confidence | RAMDA Agent | `src/ramda_agent.py` `evaluate()` |
| Strategies (5) + Action Priority | Strategy Agent | `src/strategy_agent.py` `generate_strategy()` |
| Strategic Summary | Strategy Agent | `src/strategy_agent.py` `generate_strategy()` |
| PASS/FAIL test results | Regression Test | `tests/test_prediction_refactor.py` |
| PASS/FAIL explainability results | Explainability Test | `tests/test_explainability.py` |

---

## PART 12: CURRENT PROGRESS

| Module | Status | Complete % | Notes |
|--------|--------|-----------|-------|
| `src/build_master_dataset.py` | Completed | 100% | Fuses 3 datasets, balanced Success, realistic distributions |
| `src/config.py` | Completed | 100% | Centralized configuration (incl. `"Explainability"` in NAV_ITEMS) |
| `src/prediction_agent.py` | Completed | 100% | Standalone PredictionAgent (incl. explanation integration) |
| `src/explainability_agent.py` | Completed | 100% | NEW — SHAP-based ExplainabilityAgent (Phase 1) |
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
| `app.py` | Completed | 100% | Post-refactor dashboard (incl. Explainability page) |
| `full_system_test.py` | Completed | 100% | End-to-end validation |
| `sanity_test_simulation.py` | Completed | 100% | Simulation sanity test |
| `tests/test_prediction_refactor.py` | Completed | 100% | Regression test (6/6 PASS) |
| `tests/test_explainability.py` | Completed | 100% | NEW — explainability test suite (7/7 PASS) |
| `docs/current_pipeline.md` | Completed | 100% | Baseline documentation |
| `docs/refactor_report.md` | Completed | 100% | Refactoring report |
| `docs/explainability_agent.md` | Completed | 100% | NEW — explainability design doc |
| `docs/explainability_phase1_report.md` | Completed | 100% | NEW — Phase 1 report |
| `demo_calculations.py` | Completed | 100% | Standalone demo |
| `ramda_demonstration/ramda_demo.py` | Completed | 100% | Standalone demo |
| `notebooks/exploration.ipynb` | Partially Completed | 30% | Only 3 cells, initial exploration |
| `README.md` | Completed | 100% | Covers all agents, config, explainability, and tests |
| `AUDIT_FIXES_SUMMARY.md` | Completed | 100% | Dataset engineering audit |

---

## PART 13: MISSING COMPONENTS

### Missing Files

- **Not found in the current codebase**: No unit test framework (pytest/unittest). Only integration/sanity/regression test scripts exist.
- **Not found in the current codebase**: No `Dockerfile` or deployment configuration.
- **Not found in the current codebase**: No CI/CD pipeline configuration.
- **Not found in the current codebase**: No API layer (REST/GraphQL) — Streamlit only.

### Missing Algorithms

- **Not found in the current codebase**: No deep learning models (LSTM, transformers).
- **Not found in the current codebase**: No time-series forecasting.
- **Not found in the current codebase**: No clustering or segmentation algorithms.
- **Not found in the current codebase**: No SHAP plots (waterfall/force) — Phase 1 is tables + text only; plots are planned for Phase 2.
- **Not found in the current codebase**: No global explainability aggregation (only local per-prediction SHAP).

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

1. **Line 1–30**: Imports — includes `src.config`, `src.prediction_agent`, and all agents.
2. **`if __name__ == "__main__": main()`** — entry point.
3. **`st.set_page_config(...)`** — page title, icon, layout.
4. **`apply_dashboard_styles()`** — injects CSS.
5. **`render_top_navbar()`** — renders nav (now includes `"Explainability"`), returns active page.
6. **Model path check** — `REVENUE_MODEL_PATH.exists()` and `SUCCESS_MODEL_PATH.exists()` (from config).
7. **`load_reference_data()`** — loads `datasets/final_business_dataset.csv`.
8. **`load_city_options()`** — loads city dropdown.
9. **`load_cuisine_options()`** — loads cuisine dropdown.
10. **`init_scenario_state()`** — initializes session state with defaults.
11. **`build_scenario_from_state()`** — reads session state into dict.
12. **`get_prediction_agent()`** — returns cached `PredictionAgent` instance.
13. **`prediction_agent.predict(...)`** — runs full prediction pipeline:
    - `build_input_row` → model & display DataFrames
    - `preprocess_input` → transformed features + feature order info
    - `predict_revenue` → raw revenue (Rs lakh)
    - `predict_success` → success probability + vote summary
    - `generate_sensitivity_curve` → sensitivity DataFrame
    - `interpolate_curve_value` → smoothed revenue & probability
    - `_get_explainability_agent().explain()` → SHAP explanation (appended as `"explanation"` key)
    - INR conversion (`predicted_revenue * 100000`)
14. **Extract prediction results** — sensitivity_df, predicted_revenue, success_probability, revenue_features, explanation, etc.
15. **Print feature order debug info**.
16. **`save_sensitivity_plot()`** — saves PNG.
17. **`MonteCarloSimulator.simulate()`** — simulation.
18. **`FinancialAgent.evaluate()`** — financial metrics.
19. **`RiskAgent.assess()`** — risk metrics.
20. **`DecisionAgent.evaluate()`** — decision score.
21. **`RAMDAAgent.evaluate()`** — RAMDA score + decision.
22. **`StrategyAgent.generate_strategy()`** — strategies.
23. **If `active_page == "Analytics"`** → `render_analytics_page()` and return.
24. **If `active_page == "Explainability"`** → `render_explainability_page()` and return.
25. **Else** → `render_executive_dashboard()` with all results.

---

## PART 15: IMPROVEMENT SUGGESTIONS

### Code Improvements

1. **Remove unused code**: `src/feature_engineering.py` and `app.py:render_dashboard_section` are dead code.
2. **Use the `roi` parameter in `RiskAgent.assess()`** — currently discarded (`_ = roi`).
3. **Add config imports to remaining modules** — `train_*.py`, `sanity_test.py`, `full_system_test.py`, `sanity_test_simulation.py` still use local hardcoded path constants; migrate to `src.config` for full centralization.
4. **Add unit tests** — only integration/sanity/regression scripts exist; no pytest/unittest suite.

### Refactoring Opportunities

1. **Create a `Pipeline` orchestrator class** to encapsulate the agent chain (Prediction → Simulation → Financial → Risk → Decision → RAMDA → Strategy) instead of repeating the chain in `app.py`, `full_system_test.py`, and `render_*_section` functions.
2. **DRY the prediction logic** — `predict_scenario` is duplicated in `full_system_test.py` and `sanity_test_simulation.py`; both could use `PredictionAgent`.

### Better Architecture

1. **Add a `PipelineResult` dataclass** to hold all agent outputs.
2. **Separate UI rendering from business logic** — move computation out of `render_*` functions.
3. **Expand config usage** — migrate all remaining module constants to `src/config.py`.
4. **Explainability Phase 2** — add SHAP waterfall/force plots, aggregate one-hot features back to original categorical columns, and add global explainability.

### Performance Improvements

1. **Cache sensitivity analysis** — `generate_sensitivity_curve` runs on every interaction; cache by input signature.
2. **Precompute feature importance** — already stored in artifacts; avoid recomputation.
3. **Cache SHAP explanations** — SHAP adds ~0.1–0.5s per prediction; cache by input signature for batch use.

### Documentation Improvements

1. **Add docstrings to all public functions** — many still lack them.
2. **Add a `docs/` folder entry** — architecture diagrams and API reference.

---

## PART 16: FINAL SUMMARY

### What Has Been Completed

- ✅ **Dataset engineering**: 3 source datasets fused into `final_business_dataset.csv` (36,936 rows, 8 columns, balanced Success).
- ✅ **Model training**: Revenue model (RandomForestRegressor, R²=0.997) and Success model (HistGradientBoostingClassifier, F1=0.935).
- ✅ **Prediction Agent refactor**: Prediction logic extracted from `app.py` into standalone `src/prediction_agent.py` (`PredictionAgent` class).
- ✅ **Config centralization**: Constants moved to `src/config.py` (paths, thresholds, weights, defaults).
- ✅ **Explainability Agent (Phase 1)**: SHAP-based local explanations integrated into `PredictionAgent.predict()` via the `"explanation"` key; dedicated dashboard page; 7-test suite; design + phase-1 docs.
- ✅ **All 8 agents implemented**: Prediction, Explainability, Simulation, Financial, Risk, Decision (AHP+TOPSIS), RAMDA, Strategy.
- ✅ **Streamlit dashboard**: Executive dashboard + Analytics workspace (7 agent tabs) + Explainability page.
- ✅ **Testing**: `full_system_test.py` (30/30), `sanity_test_simulation.py` (16/16), `src/sanity_test.py` (20/20 system-adjusted), `tests/test_prediction_refactor.py` (6/6), `tests/test_explainability.py` (7/7).
- ✅ **Documentation**: `docs/current_pipeline.md`, `docs/refactor_report.md`, `docs/explainability_agent.md`, `docs/explainability_phase1_report.md`, `TECHNICAL_REPORT.md`.
- ✅ **Demonstrations**: `demo_calculations.py` and `ramda_demonstration/ramda_demo.py`.
- ✅ **Outputs**: All metrics, plots, feature order audits, and processed arrays generated.

### What Still Remains

- ⬜ **Notebook exploration** is incomplete (only 3 cells).
- ⬜ **No unit tests** (only integration/sanity/regression tests).
- ⬜ **No deployment configuration** (Docker, CI/CD).
- ⬜ **No API layer** (Streamlit only).
- ⬜ **Config migration** of remaining modules (train/sanity/test scripts still use local constants).
- ⬜ **Explainability Phase 2** (SHAP plots, feature aggregation, global explanations).

### Files Requiring Further Work

| File | Issue |
|------|-------|
| `notebooks/exploration.ipynb` | Incomplete exploration |
| `src/feature_engineering.py` | Unused legacy code |
| `app.py` | `render_dashboard_section` unused |
| `src/train_regression.py`, `src/train_classification.py` | Use local constants; migrate to `src.config` |
| `src/sanity_test.py`, `full_system_test.py`, `sanity_test_simulation.py` | Use local constants; migrate to `src.config` |

### Production-Ready Modules

- ✅ `src/prediction_agent.py`
- ✅ `src/explainability_agent.py` (NEW)
- ✅ `src/config.py`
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

**~94%**

The core system is fully functional and production-ready. The Explainability Agent (Phase 1) is complete and integrated without changing any predictions. Remaining work: notebook completion, unit tests, deployment configuration, migrating remaining modules to `src/config.py`, and Explainability Phase 2 (plots/aggregation/global).

---

## INSTALLATION

```bash
# 1. Clone the repository
git clone https://github.com/Sachin-Ananthakrishna/multi-agent-entrepreneurship-decision-ai.git
cd multi-agent-entrepreneurship-decision-ai

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the regression model (revenue)
python src/train_regression.py

# 5. Train the classification model (success)
python src/train_classification.py

# 6. Run the Streamlit dashboard
streamlit run app.py
```

## DATASET

The system fuses **three source datasets** into one master training dataset via `src/build_master_dataset.py`:

| Dataset | File | Rows | Columns |
|---------|------|------|---------|
| Zomato (enhanced) | `datasets/enhanced_zomato_dataset_clean.csv` | 123,657 | 26 |
| Indian Restaurants | `datasets/indian_restaurants.csv` | 27,656 | 11 |
| Restaurant Data | `datasets/restaurant_data.csv` | 8,368 | 17 |
| **Master Dataset (output)** | `datasets/final_business_dataset.csv` | **36,936** | **8** |

The master dataset contains balanced Success classes and realistic distributions, engineered as:

```
Footfall = (0.6×reservation + 0.4×popularity) × rating_multiplier
Success_Score = 0.5×rev_norm + 0.3×footfall_norm + 0.2×rating_norm
Success = (Success_Score > median)
```

## AI MODELS

| Model | Algorithm | Features | Performance |
|-------|-----------|----------|-------------|
| Revenue Model (`models/revenue_model.pkl`) | RandomForestRegressor (300 trees) | 212 encoded | RMSE 0.1461, R² 0.9970 |
| Success Model (`models/success_model.pkl`) | HistGradientBoostingClassifier | 214 encoded | F1 0.9352, Accuracy 0.9345 |

Both artifacts are trained by `src/train_regression.py` and `src/train_classification.py` and consumed by `PredictionAgent` and `ExplainabilityAgent`.

## EXPLAINABILITY AGENT

The **Explainability Agent** (`src/explainability_agent.py`) is a read-only, post-hoc module that uses **SHAP (TreeExplainer)** to explain every prediction:

- **Revenue explanation**: `shap.TreeExplainer(revenue_model)` → top 10 features with direction/magnitude.
- **Success explanation**: `shap.TreeExplainer(success_model)` (+ `shap.Explainer` fallback for multi-class) → top 10 features.
- **Text explanation**: Deterministic natural-language summary identifying the most influential feature.
- **Dashboard page**: Dedicated "Explainability" page in the Streamlit UI.
- **Non-invasive**: Appends an `"explanation"` key to the prediction result — never modifies existing keys, predictions, or formulas.

Test results: **7/7 PASS** (`tests/test_explainability.py`). Verified read-only via `test_prediction_values_unchanged`.

## TECHNOLOGIES

- **Python 3** — core language
- **scikit-learn** — RandomForest, HistGradientBoosting, preprocessing, metrics
- **Streamlit** — interactive web dashboard
- **SHAP** — local model explainability
- **NumPy / pandas** — numerical computation and data manipulation
- **Matplotlib / Altair** — static and interactive visualizations
- **joblib** — model serialization
- **Git LFS** — large model artifact storage

## TESTING

| Test | Command | Result |
|------|---------|--------|
| Prediction refactor regression | `python tests/test_prediction_refactor.py` | 6/6 PASS (tolerance 1e-6) |
| Explainability suite | `python tests/test_explainability.py` | 7/7 PASS |
| Full system validation | `python full_system_test.py` | 30/30 PASS |
| Simulation sanity | `python sanity_test_simulation.py` | 16/16 PASS |
| Sanity test | `python src/sanity_test.py --num-scenarios 20` | 20/20 system-adjusted PASS |
| Compile check | `python -m compileall .` | PASS |

## DASHBOARD

The Streamlit dashboard (`app.py`) provides:

- **Executive view**: KPI grid (revenue, profit, ROI, risk, decision, RAMDA score), sensitivity chart, strategy cards.
- **Analytics workspace**: 7 agent tabs (Prediction, Simulation, Financial, Risk, Decision, RAMDA, Strategy) with full derivation details.
- **Explainability page**: SHAP-based top-10 feature tables and natural-language explanations for revenue and success predictions.

## SCREENSHOTS

> Screenshots of the dashboard (executive view, analytics workspace, and explainability page) will be added here in a future commit.

![Screenshot placeholder — Executive Dashboard](docs/screenshots/executive_dashboard.png)
![Screenshot placeholder — Analytics Workspace](docs/screenshots/analytics_workspace.png)
![Screenshot placeholder — Explainability Page](docs/screenshots/explainability_page.png)

*(Placeholders — screenshots not yet captured.)*

## RESEARCH CONTRIBUTION

This project contributes a **multi-agent AI decision-support framework** that combines probabilistic forecasting, multi-criteria decision analysis (AHP + TOPSIS), a proprietary RAMDA investment score, and **SHAP-based local explainability** into a single reproducible pipeline for entrepreneurial business feasibility assessment. It demonstrates:

1. A **refactored, testable Prediction Agent** decoupled from the UI layer.
2. A **centralized configuration module** eliminating hardcoded constants.
3. A **read-only Explainability Agent** that adds model transparency without altering any prediction.
4. A **validated end-to-end pipeline** with five automated test suites.

## CURRENT IMPLEMENTATION STATUS

| Component | Status |
|-----------|--------|
| Prediction Agent refactor | ✅ Merged into `main` (`research-refactor`) |
| Config module | ✅ Merged into `main` (`research-refactor`) |
| Explainability Agent | ✅ Merged into `main` (`feature/explainability-agent`) |
| All 8 agents | ✅ Complete |
| Streamlit dashboard | ✅ Complete (executive + analytics + explainability) |
| Tests | ✅ All passing |
| Documentation | ✅ README + TECHNICAL_REPORT + docs/ |
| Overall project completion | ~94% |