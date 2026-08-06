# Explainability Agent — SHAP Local Explanations

## Architecture

The Explainability Agent (`src/explainability_agent.py`) is a **standalone,
independent** module that provides local, model-level explanations for the
Prediction Agent's revenue regression and success classification outputs.

```
User Input (Scenario)
      ↓
PredictionAgent.predict()
      ├── build_input_row()         → model_input_df
      ├── preprocess_input()        → revenue_features, success_features
      ├── predict_revenue()         → raw_predicted_revenue
      ├── predict_success()         → model_success_probability
      ├── generate_sensitivity_curve()
      ├── interpolate_curve_value() → smoothed predictions
      └── _get_explainability_agent().explain()  ← NEW
            ├── explain_revenue()   → SHAP values (TreeExplainer)
            ├── explain_success()   → SHAP values (TreeExplainer + fallback)
            └── generate_text_explanation() → deterministic NL text
      ↓
Returned dict includes "explanation" key (appended, no existing keys modified)
```

### Key Design Principles

1. **Independence** — The ExplainabilityAgent does not modify any prediction,
   preprocessing, threshold, or mathematical calculation. It only *explains*
   the existing model outputs.

2. **No Retraining** — The same trained artifacts loaded by `PredictionAgent`
   are reused. No models are retrained or modified.

3. **Deterministic** — SHAP `TreeExplainer` is deterministic for tree
   ensembles. No randomness is introduced.

4. **Fallback** — If `shap.TreeExplainer` is incompatible with a model, the
   agent automatically falls back to `shap.Explainer` (the SHAP-recommended
   general-purpose explainer) without changing the trained model.

5. **Lazy Loading** — SHAP is imported lazily (inside methods) to avoid
   slowing down module import time. The `ExplainabilityAgent` instance is
   cached at the module level in `prediction_agent.py` via
   `_get_explainability_agent()`.

## Why SHAP Was Selected

| Criterion | SHAP (TreeExplainer) | Alternatives |
|-----------|---------------------|--------------|
| **Theoretical soundness** | Based on Shapley values from cooperative game theory — provably consistent and locally accurate | LIME is heuristic, not theoretically grounded |
| **Model compatibility** | Native support for tree ensembles (RandomForest, HistGradientBoosting) | LIME requires perturbation sampling |
| **Determinism** | Deterministic for tree models — same input always yields same output | LIME uses random sampling → non-deterministic |
| **Performance** | Fast for tree models (polynomial tree-shap algorithm) | LIME requires many model evaluations |
| **Feature attribution** | Provides per-feature contribution that sums to the model output | LIME provides local linear approximation |
| **Industry adoption** | Widely used in production ML systems | Less standardized |

SHAP was selected because:
- The revenue model is a **RandomForestRegressor** (300 trees) — `TreeExplainer`
  is the optimal explainer for this model type.
- The success model is a **HistGradientBoostingClassifier** — `TreeExplainer`
  also supports this model type in SHAP 0.52.0.
- SHAP values are **additive**: the sum of SHAP values plus the expected value
  equals the model's raw output, providing a mathematically consistent
  decomposition.

## Local Explainability

The ExplainabilityAgent computes **local** (instance-level) explanations —
i.e., it explains *why* the model produced a specific prediction for a
specific input, not global model behavior.

### Revenue Explanation

For the revenue regression model (`RandomForestRegressor`, 212 features):

1. The transformed feature vector (1 × 212) is passed to
   `shap.TreeExplainer(model).shap_values(row)`.
2. SHAP values are returned as a 1-D array of length 212.
3. Features are sorted by absolute SHAP value (descending).
4. The top 10 features are returned with their SHAP value and impact
   direction ("Positive" or "Negative").

### Success Explanation

For the success classification model (`HistGradientBoostingClassifier`, 214
features):

1. The transformed feature vector (1 × 214) is passed to
   `shap.TreeExplainer(model).shap_values(row)`.
2. If `TreeExplainer` returns a list (multi-class), the positive class
   (index 1) SHAP values are used.
3. If `TreeExplainer` fails, the agent falls back to `shap.Explainer`.
4. Features are sorted by absolute SHAP value (descending).
5. The top 10 features are returned.

### Natural Language Explanation

The `generate_text_explanation()` method produces a deterministic, rule-based
text summary directly from the SHAP values. No LLM is used. The text:

- States the predicted revenue and success probability.
- Lists the top 10 features for each model with their direction and magnitude.
- Identifies the single most influential feature for each prediction.

## Difference Between Prediction and Explanation

| Aspect | Prediction | Explanation |
|--------|-----------|-------------|
| **Purpose** | Produce a numerical output (revenue, probability) | Explain *why* that output was produced |
| **Method** | `model.predict()` / `model.predict_proba()` | `shap.TreeExplainer.shap_values()` |
| **Output** | Single scalar value | Per-feature contribution values |
| **Additivity** | N/A | SHAP values sum to (prediction - expected_value) |
| **Determinism** | Deterministic | Deterministic (for tree models) |
| **Model modification** | None | None — explanation is read-only |
| **Performance impact** | Baseline | Additional ~0.1–0.5s per prediction |

The explanation is **post-hoc** — it is computed *after* the prediction and
does not influence the prediction itself. The prediction values in the
explanation dict are passed through from the PredictionAgent's output,
ensuring they are identical.

## Advantages

1. **Transparency** — Stakeholders can see exactly which features drove a
   prediction, building trust in the AI system.
2. **Auditability** — Regulators or internal auditors can verify that the
   model is using sensible features.
3. **Debugging** — Developers can identify unexpected feature contributions
   that may indicate data quality issues.
4. **No model change** — The explanation is computed without modifying the
   trained model, ensuring predictions remain identical.
5. **Consistent with existing pipeline** — Uses the same transformed features
   and model artifacts as the PredictionAgent.

## Limitations

1. **TreeExplainer dependency** — SHAP's `TreeExplainer` is optimized for tree
   ensembles. If the model type changes to a non-tree model (e.g., neural
   network, linear model), the fallback `shap.Explainer` would be used, which
   may be slower and less precise.
2. **Feature name granularity** — SHAP values are computed at the
   one-hot-encoded feature level (e.g., `Location_Bangalore`,
   `Cuisine_North Indian`). The natural language explanation uses these
   encoded names directly. A future enhancement could aggregate one-hot
   features back to their original categorical columns.
3. **No global explanations** — Phase 1 provides only local (per-prediction)
   explanations. Global feature importance is already available via
   `computed_importances` in the model artifacts.
4. **No plots (Phase 1)** — Per the Phase 1 scope, only tables and text are
   displayed. SHAP waterfall plots and force plots are planned for Phase 2.
5. **Performance overhead** — Computing SHAP values adds ~0.1–0.5 seconds per
   prediction. This is acceptable for interactive use but may need caching
   for batch processing.
6. **Background data** — The fallback explainer uses the input row itself as
   the background dataset. For more accurate SHAP values with the fallback
   explainer, a representative background dataset could be provided.
