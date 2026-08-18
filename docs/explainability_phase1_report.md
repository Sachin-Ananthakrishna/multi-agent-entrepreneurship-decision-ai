# Explainability Agent — Phase 1 Report

**Date**: 8/6/2026  
**Branch**: `feature/explainability-agent`  
**Phase**: 1 (SHAP Local Explanations)  
**Status**: ✅ Complete

---

## 1. Files Created

| File | Purpose |
|------|---------|
| `src/explainability_agent.py` | ExplainabilityAgent class with SHAP-based local explanations |
| `tests/test_explainability.py` | Automated test suite (7 tests) for the ExplainabilityAgent |
| `docs/explainability_agent.md` | Architecture and design documentation |
| `docs/explainability_phase1_report.md` | This report |

## 2. Files Modified

| File | Change |
|------|--------|
| `requirements.txt` | Added `shap>=0.46` dependency |
| `src/config.py` | Added `"Explainability"` to `NAV_ITEMS` list |
| `src/prediction_agent.py` | Added `_get_explainability_agent()` cache function; integrated `ExplainabilityAgent.explain()` call in `predict()` method; appended `"explanation"` key to returned dict (no existing keys modified) |
| `app.py` | Added `render_explainability_page()` function; added routing for `"Explainability"` page in `main()` |

## 3. Test Results

### 3.1 Explainability Tests (`tests/test_explainability.py`)

```
PASS: test_explanation_executes_successfully
PASS: test_shap_values_returned
PASS: test_feature_count_matches_transformed_features
PASS: test_explanation_contains_top_10_features
PASS: test_no_nan_values
PASS: test_prediction_values_unchanged
PASS: test_explainability_agent_independent

============================================================
Results: 7 passed, 0 failed, 7 total
============================================================
```

### 3.2 Regression Tests (all must still pass)

| Test | Result |
|------|--------|
| `python tests/test_prediction_refactor.py` | ✅ 6/6 PASS (tolerance 1e-06) |
| `python full_system_test.py` | ✅ 30/30 PASS (100%) |
| `python sanity_test_simulation.py` | ✅ 16/16 PASS (100%) |
| `python src/sanity_test.py --num-scenarios 20` | ✅ 20/20 PASS (system-adjusted, 100%) |

### 3.3 Test Coverage

The explainability test suite verifies:

1. **Explanation executes successfully** — The `"explanation"` key exists in the
   prediction result dict and contains `revenue`, `success`, and
   `text_explanation` sub-keys.
2. **SHAP values are returned** — Both revenue and success explanations
   contain non-empty `top_features` lists with `feature`, `shap_value`, and
   `impact` keys.
3. **Feature count matches transformed features** — The `feature_count` in
   each explanation matches the width of the transformed feature array
   (212 for revenue, 214 for success).
4. **Top 10 features** — Each explanation contains exactly 10 features
   (sorted by absolute SHAP value, descending).
5. **No NaN values** — All SHAP values and predictions are finite.
6. **Prediction values unchanged** — The prediction values in the explanation
   dict match the raw predictions from the PredictionAgent (within 1e-6
   tolerance).
7. **Agent independence** — The ExplainabilityAgent can be instantiated and
   used independently of the PredictionAgent.

## 4. Sample Output

### Scenario: Bangalore, Capacity=50, Avg Spend=₹300, Footfall=100, Competition=Medium, Cuisine=North Indian

#### Revenue Explanation

```
Prediction: 9.2914 lakh / month
Explainer: TreeExplainer
Feature count: 212

Top features:
  Avg_Spend: 3.789099 (Positive)
  Capacity: 2.119614 (Positive)
  Footfall_per_Day: -0.146638 (Negative)
  Location_urban: -0.143775 (Negative)
  Cuisine_Japanese: -0.042734 (Negative)
  Competition_High: 0.027893 (Positive)
  Location_rural: -0.027039 (Negative)
  Cuisine_Mexican: 0.016047 (Positive)
  Cuisine_North Indian: -0.013306 (Negative)
  Competition_Medium: -0.00888 (Negative)
```

#### Success Explanation

```
Prediction: 99.73%
Explainer: TreeExplainer
Feature count: 214

Top features:
  Footfall_per_Day: 4.879376 (Positive)
  Avg_Spend: 1.577727 (Positive)
  Capacity: 0.446162 (Positive)
  Cuisine_North Indian: -0.423358 (Negative)
  Location_Bangalore: -0.302263 (Negative)
  Competition_Low: 0.101751 (Positive)
  Competition_High: -0.075195 (Negative)
  Location_rural: -0.019536 (Negative)
  Cuisine_Japanese: -0.011312 (Negative)
  Location_urban: -0.005123 (Negative)
```

#### Natural Language Explanation

```
Predicted monthly revenue is primarily influenced by (predicted: Rs 9.2914 lakh / month):
  • Avg_Spend (increased the prediction by 3.7891)
  • Capacity (increased the prediction by 2.1196)
  • Footfall_per_Day (reduced the prediction by 0.1466)
  • Location_urban (reduced the prediction by 0.1438)
  • Cuisine_Japanese (reduced the prediction by 0.0427)
  • Competition_High (increased the prediction by 0.0279)
  • Location_rural (reduced the prediction by 0.0270)
  • Cuisine_Mexican (increased the prediction by 0.0160)
  • Cuisine_North Indian (reduced the prediction by 0.0133)
  • Competition_Medium (reduced the prediction by 0.0089)
Overall, Avg_Spend had the strongest influence on revenue (increased by 3.7891).

Predicted success probability is primarily influenced by (predicted: 99.73%):
  • Footfall_per_Day (increased the prediction by 4.8794)
  • Avg_Spend (increased the prediction by 1.5777)
  • Capacity (increased the prediction by 0.4462)
  • Cuisine_North Indian (reduced the prediction by 0.4234)
  • Location_Bangalore (reduced the prediction by 0.3023)
  • Competition_Low (increased the prediction by 0.1018)
  • Competition_High (reduced the prediction by 0.0752)
  • Location_rural (reduced the prediction by 0.0195)
  • Cuisine_Japanese (reduced the prediction by 0.0113)
  • Location_urban (reduced the prediction by 0.0051)
Overall, Footfall_per_Day had the strongest influence on success probability (increased by 4.8794).
```

## 5. Screenshots

> **Note**: Screenshots are described below. In a live Streamlit session, the
> Explainability page renders as follows:

### 5.1 Scenario Summary Table

A table showing the 7 input parameters (Capacity, Average Spend, Footfall,
Competition, City, Cuisine, Investment) for the current scenario.

### 5.2 Revenue Prediction Section

- **Header**: "Predicted Revenue: Rs 9.2914 lakh / month (Explainer: TreeExplainer, Features: 212)"
- **Table**: 10 rows × 3 columns (Feature, shap_value, impact)
  - Sorted by absolute SHAP value descending
  - Impact column shows "Positive" (green) or "Negative" (red)

### 5.3 Success Prediction Section

- **Header**: "Predicted Success Probability: 99.73% (Explainer: TreeExplainer, Features: 214)"
- **Table**: 10 rows × 3 columns (Feature, shap_value, impact)
  - Sorted by absolute SHAP value descending

### 5.4 Natural Language Explanation

A styled card containing the full text explanation, showing:
- Top revenue drivers with direction and magnitude
- Top success drivers with direction and magnitude
- The single most influential feature for each prediction

## 6. Performance Overhead

| Metric | Value |
|--------|-------|
| Average `predict()` time (with explanation) | 0.3802s |
| Minimum time | 0.3737s |
| Maximum time | 0.3855s |
| SHAP computation overhead (estimated) | ~0.1–0.3s per prediction |
| Explainer type | `shap.TreeExplainer` (deterministic, no background data needed) |

The overhead is primarily from computing SHAP values for 212 features
(revenue) and 214 features (success) using `TreeExplainer`. This is
acceptable for interactive use in the Streamlit dashboard. For batch
processing, the explanation can be disabled or cached.

## 7. Confirmation: Prediction Outputs Are Unchanged

### 7.1 Regression Test Results

The `tests/test_prediction_refactor.py` regression test compares the
refactored `PredictionAgent` (which now includes the ExplainabilityAgent
integration) against the pre-refactor baseline. All 6 scenarios pass within
a tolerance of 1e-06, confirming that:

- **Revenue predictions** are numerically identical.
- **Success probabilities** are numerically identical.
- **Sensitivity curves** are numerically identical.
- **All existing dict keys** are unchanged.

### 7.2 Explainability Test Results

The `tests/test_explainability.py` test suite includes
`test_prediction_values_unchanged`, which verifies that:

- The `prediction` value in `explanation["revenue"]` matches
  `raw_predicted_revenue` (within 1e-6).
- The `prediction` value in `explanation["success"]` matches
  `model_success_probability` (within 1e-6).
- All existing keys (`predicted_revenue`, `success_probability`,
  `predicted_revenue_in_inr`, etc.) are present and unchanged.

### 7.3 What Was NOT Changed

- ✅ No model retraining
- ✅ No dataset modification
- ✅ No preprocessing changes
- ✅ No prediction output changes
- ✅ No threshold changes
- ✅ No RAMDA changes
- ✅ No Decision Agent changes
- ✅ No Risk Agent changes
- ✅ No Financial Agent changes
- ✅ No Simulation Agent changes
- ✅ No Strategy Agent changes

The ExplainabilityAgent is **completely independent** and **read-only** with
respect to the prediction pipeline. It only *explains* the existing outputs.

## 8. Summary

Phase 1 of the Explainability Agent is complete. The agent:

1. ✅ Loads the same trained model artifacts (no retraining)
2. ✅ Uses `shap.TreeExplainer` for both RandomForestRegressor and
   HistGradientBoostingClassifier
3. ✅ Falls back to `shap.Explainer` if TreeExplainer is incompatible
4. ✅ Returns top 10 features by absolute SHAP value for each model
5. ✅ Generates deterministic natural-language explanations (no LLM)
6. ✅ Is integrated into `PredictionAgent.predict()` via the `"explanation"` key
7. ✅ Has a dedicated dashboard page with tables and text (no plots)
8. ✅ Has a comprehensive test suite (7 tests, all passing)
9. ✅ Does not modify any existing predictions or calculations
10. ✅ All existing regression tests still pass
