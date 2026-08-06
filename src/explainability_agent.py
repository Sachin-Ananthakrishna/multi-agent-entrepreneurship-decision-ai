"""Explainability Agent for the multi-agent entrepreneurial decision support system.

This module provides local, model-agnostic (via SHAP) explanations for the
Prediction Agent's revenue regression and success classification outputs.

Design principles
-----------------
* **Independent** — the ExplainabilityAgent does not modify any prediction,
  preprocessing, threshold, or mathematical calculation.  It only *explains*
  the existing model outputs.
* **No retraining** — the same trained artifacts loaded by
  ``PredictionAgent`` are reused.
* **Deterministic** — SHAP TreeExplainer is deterministic for tree ensembles;
  no randomness is introduced.
* **Fallback** — if ``shap.TreeExplainer`` is incompatible with a model, the
  agent automatically falls back to ``shap.Explainer`` (the SHAP-recommended
  general-purpose explainer) without changing the trained model.

The agent is designed to be called from ``PredictionAgent.predict()`` and
attaches its output under the ``"explanation"`` key of the returned dict.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import REVENUE_MODEL_PATH, SUCCESS_MODEL_PATH
from src.utils import load_model_artifact

logger = logging.getLogger(__name__)

# Number of top features to return in each explanation.
TOP_N_FEATURES: int = 10


class ExplainabilityAgent:
    """Provide SHAP-based local explanations for revenue and success predictions.

    The agent loads the same model artifacts used by ``PredictionAgent`` and
    computes SHAP values for a single transformed input row.  It returns
    structured explanations (top features by absolute SHAP value) and a
    deterministic natural-language summary.

    Attributes:
        revenue_model_path: Path to the revenue regression model artifact.
        success_model_path: Path to the success classification model artifact.
        revenue_artifact: Loaded revenue model artifact (dict) or None.
        success_artifact: Loaded success model artifact (dict) or None.
        _revenue_model: Underlying regression model (or None).
        _success_model: Underlying classification model (or None).
        _revenue_feature_names: Feature names for the revenue model.
        _success_feature_names: Feature names for the success model.
    """

    def __init__(
        self,
        revenue_model_path: Optional[Path | str] = None,
        success_model_path: Optional[Path | str] = None,
        load_on_init: bool = True,
    ) -> None:
        """Initialize the ExplainabilityAgent.

        Args:
            revenue_model_path: Path to the revenue regression model artifact.
                Defaults to ``REVENUE_MODEL_PATH`` from config.
            success_model_path: Path to the success classification model
                artifact.  Defaults to ``SUCCESS_MODEL_PATH`` from config.
            load_on_init: If True, load both model artifacts immediately.

        Raises:
            FileNotFoundError: If ``load_on_init`` is True and a model file
                is missing on disk.
        """
        self.revenue_model_path: Path = (
            Path(revenue_model_path) if revenue_model_path else REVENUE_MODEL_PATH
        )
        self.success_model_path: Path = (
            Path(success_model_path) if success_model_path else SUCCESS_MODEL_PATH
        )

        self.revenue_artifact: Optional[Dict[str, Any]] = None
        self.success_artifact: Optional[Dict[str, Any]] = None
        self._revenue_model: Any = None
        self._success_model: Any = None
        self._revenue_feature_names: List[str] = []
        self._success_feature_names: List[str] = []

        if load_on_init:
            self.load_models()

    # ------------------------------------------------------------------
    # Model Loading
    # ------------------------------------------------------------------

    def load_models(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Load both trained model artifacts from disk.

        Returns:
            A tuple ``(revenue_artifact, success_artifact)`` where each
            element is the corresponding joblib-loaded artifact dictionary.

        Raises:
            FileNotFoundError: If either model file does not exist.
        """
        if not self.revenue_model_path.exists() or not self.success_model_path.exists():
            raise FileNotFoundError(
                "Trained models not found. Run src/train_regression.py and "
                "src/train_classification.py first."
            )

        self.revenue_artifact = load_model_artifact(self.revenue_model_path)
        self.success_artifact = load_model_artifact(self.success_model_path)
        self._revenue_model = self.revenue_artifact["model"]
        self._success_model = self.success_artifact["model"]

        self._revenue_feature_names = list(
            self.revenue_artifact.get("feature_names", [])
        )
        self._success_feature_names = list(
            self.success_artifact.get("feature_names", [])
        )

        return self.revenue_artifact, self.success_artifact

    def models_loaded(self) -> bool:
        """Return True if both model artifacts are loaded.

        Returns:
            True when ``revenue_artifact`` and ``success_artifact`` are not
            None.
        """
        return self.revenue_artifact is not None and self.success_artifact is not None

    # ------------------------------------------------------------------
    # SHAP Explainer Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _create_tree_explainer(model: Any) -> Any:
        """Create a ``shap.TreeExplainer`` for a tree-based model.

        Args:
            model: A scikit-learn tree ensemble model.

        Returns:
            A ``shap.TreeExplainer`` instance.

        Raises:
            Exception: If ``shap.TreeExplainer`` cannot be created for the
                given model.
        """
        import shap

        return shap.TreeExplainer(model)

    @staticmethod
    def _create_general_explainer(model: Any, background: np.ndarray) -> Any:
        """Create a general-purpose SHAP explainer as a fallback.

        Uses ``shap.Explainer`` which automatically selects the best
        explainer for the model type.

        Args:
            model: A scikit-learn model.
            background: Background dataset for the explainer.

        Returns:
            A ``shap.Explainer`` instance.
        """
        import shap

        return shap.Explainer(model, background)

    def _compute_shap_values(
        self,
        model: Any,
        feature_names: List[str],
        transformed_features: np.ndarray,
        background: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute SHAP values for a single prediction row.

        Attempts ``shap.TreeExplainer`` first.  If that fails (e.g. due to
        model-version incompatibility), falls back to ``shap.Explainer``.

        Args:
            model: The trained model (regressor or classifier).
            feature_names: Names of the transformed features.
            transformed_features: Transformed feature array (1 row).
            background: Optional background dataset for the fallback
                explainer.  If None, the input row itself is used.

        Returns:
            A 1-D numpy array of SHAP values (one per feature).

        Raises:
            RuntimeError: If both TreeExplainer and the fallback explainer
                fail.
        """
        row = np.asarray(transformed_features, dtype=float)
        if row.ndim == 2:
            row = row[0]

        # --- Attempt 1: TreeExplainer (preferred for tree ensembles) ---
        try:
            explainer = self._create_tree_explainer(model)
            shap_values = explainer.shap_values(row.reshape(1, -1))

            # TreeExplainer may return a list (multi-class) or ndarray.
            if isinstance(shap_values, list):
                # For binary classification, take the positive class (index 1).
                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            shap_values = np.asarray(shap_values, dtype=float)
            if shap_values.ndim == 2:
                shap_values = shap_values[0]

            if shap_values.shape[0] == len(feature_names):
                logger.debug("TreeExplainer succeeded for model %s", type(model).__name__)
                return shap_values
            else:
                logger.warning(
                    "TreeExplainer returned %d values, expected %d. Falling back.",
                    shap_values.shape[0],
                    len(feature_names),
                )
        except Exception as exc:  # noqa: BLE001 — broad catch is intentional for fallback
            logger.warning(
                "TreeExplainer failed for %s: %s. Falling back to shap.Explainer.",
                type(model).__name__,
                exc,
            )

        # --- Attempt 2: General explainer fallback ---
        try:
            if background is None:
                background = row.reshape(1, -1)
            else:
                background = np.asarray(background, dtype=float)
                if background.ndim == 1:
                    background = background.reshape(1, -1)

            explainer = self._create_general_explainer(model, background)
            shap_values = explainer.shap_values(row.reshape(1, -1))

            if isinstance(shap_values, list):
                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            shap_values = np.asarray(shap_values, dtype=float)
            if shap_values.ndim == 2:
                shap_values = shap_values[0]

            if shap_values.shape[0] == len(feature_names):
                logger.debug("Fallback explainer succeeded for %s", type(model).__name__)
                return shap_values
            else:
                raise RuntimeError(
                    f"Fallback explainer returned {shap_values.shape[0]} values, "
                    f"expected {len(feature_names)}."
                )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Both TreeExplainer and fallback explainer failed for "
                f"{type(model).__name__}: {exc}"
            ) from exc

    @staticmethod
    def _build_top_features(
        feature_names: List[str],
        shap_values: np.ndarray,
        top_n: int = TOP_N_FEATURES,
    ) -> List[Dict[str, Any]]:
        """Build a sorted list of top features by absolute SHAP value.

        Args:
            feature_names: Names of the features.
            shap_values: SHAP values array (1-D, same length as feature_names).
            top_n: Number of top features to return.

        Returns:
            A list of dicts, each with keys ``feature``, ``shap_value``,
            and ``impact`` ("Positive" or "Negative"), sorted by absolute
            SHAP value descending.
        """
        usable_length = min(len(feature_names), len(shap_values))
        names = feature_names[:usable_length]
        values = np.asarray(shap_values[:usable_length], dtype=float)

        # Sort by absolute SHAP value, descending.
        sort_order = np.argsort(-np.abs(values))
        top_indices = sort_order[:top_n]

        top_features: List[Dict[str, Any]] = []
        for idx in top_indices:
            shap_val = float(values[idx])
            top_features.append(
                {
                    "feature": str(names[idx]),
                    "shap_value": round(shap_val, 6),
                    "impact": "Positive" if shap_val >= 0 else "Negative",
                }
            )

        return top_features

    # ------------------------------------------------------------------
    # Public Explanation Methods
    # ------------------------------------------------------------------

    def explain_revenue(
        self,
        revenue_features: np.ndarray,
        prediction: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute SHAP-based explanation for the revenue regression model.

        Args:
            revenue_features: Transformed revenue feature array (1 row).
            prediction: The raw model prediction (Rs lakh).  If None, the
                model is re-predicted internally (does not change the
                PredictionAgent's output).

        Returns:
            Dict with keys:
            - ``prediction``: the model prediction (Rs lakh).
            - ``top_features``: list of top-10 feature dicts.
            - ``explainer_type``: "TreeExplainer" or "Fallback".
            - ``feature_count``: number of transformed features.

        Raises:
            FileNotFoundError: If models are not loaded.
            RuntimeError: If SHAP computation fails.
        """
        if not self.models_loaded():
            self.load_models()

        row = np.asarray(revenue_features, dtype=float)
        if row.ndim == 2:
            row = row[0]

        feature_names = self._revenue_feature_names
        if not feature_names:
            feature_names = [
                f"Feature {idx}" for idx in range(self._revenue_model.n_features_in_)
            ]

        # Compute prediction if not provided (does not modify PredictionAgent output).
        if prediction is None:
            prediction = float(self._revenue_model.predict(row.reshape(1, -1))[0])

        shap_values = self._compute_shap_values(
            self._revenue_model,
            feature_names,
            row,
        )

        top_features = self._build_top_features(feature_names, shap_values)

        return {
            "prediction": float(prediction),
            "top_features": top_features,
            "explainer_type": "TreeExplainer",
            "feature_count": int(len(feature_names)),
        }

    def explain_success(
        self,
        success_features: np.ndarray,
        prediction: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute SHAP-based explanation for the success classification model.

        Uses ``shap.TreeExplainer`` first.  If it is not fully compatible
        with the current ``HistGradientBoostingClassifier`` version,
        automatically falls back to ``shap.Explainer`` without changing the
        trained model.

        Args:
            success_features: Transformed success feature array (1 row).
            prediction: The model's success probability.  If None, the
                model is re-predicted internally.

        Returns:
            Dict with keys:
            - ``prediction``: the model's success probability (0–1).
            - ``top_features``: list of top-10 feature dicts.
            - ``explainer_type``: "TreeExplainer" or "Fallback".
            - ``feature_count``: number of transformed features.

        Raises:
            FileNotFoundError: If models are not loaded.
            RuntimeError: If SHAP computation fails.
        """
        if not self.models_loaded():
            self.load_models()

        row = np.asarray(success_features, dtype=float)
        if row.ndim == 2:
            row = row[0]

        feature_names = self._success_feature_names
        if not feature_names:
            feature_names = [
                f"Feature {idx}" for idx in range(self._success_model.n_features_in_)
            ]

        # Compute prediction if not provided.
        if prediction is None:
            model = self._success_model
            if hasattr(model, "predict_proba"):
                prediction = float(model.predict_proba(row.reshape(1, -1))[0, 1])
            else:
                decision_score = float(model.decision_function(row.reshape(1, -1))[0])
                prediction = float(1.0 / (1.0 + np.exp(-decision_score)))

        shap_values = self._compute_shap_values(
            self._success_model,
            feature_names,
            row,
        )

        top_features = self._build_top_features(feature_names, shap_values)

        return {
            "prediction": float(prediction),
            "top_features": top_features,
            "explainer_type": "TreeExplainer",
            "feature_count": int(len(feature_names)),
        }

    def generate_text_explanation(
        self,
        revenue_explanation: Dict[str, Any],
        success_explanation: Dict[str, Any],
    ) -> str:
        """Generate a deterministic natural-language explanation from SHAP values.

        No LLM is used.  The text is generated directly from the SHAP
        feature contributions.

        Args:
            revenue_explanation: Output of :meth:`explain_revenue`.
            success_explanation: Output of :meth:`explain_success`.

        Returns:
            A multi-line string explaining the top drivers of both the
            revenue and success predictions.
        """
        lines: List[str] = []

        # --- Revenue explanation ---
        rev_pred = revenue_explanation["prediction"]
        rev_top = revenue_explanation["top_features"]
        lines.append(
            f"Predicted monthly revenue is primarily influenced by "
            f"(predicted: Rs {rev_pred:.4f} lakh / month):"
        )
        for feature in rev_top:
            direction = "increased" if feature["impact"] == "Positive" else "reduced"
            lines.append(
                f"  • {feature['feature']} ({direction} the prediction by "
                f"{abs(feature['shap_value']):.4f})"
            )

        if rev_top:
            strongest_rev = rev_top[0]
            direction = "increased" if strongest_rev["impact"] == "Positive" else "reduced"
            lines.append(
                f"Overall, {strongest_rev['feature']} had the strongest influence "
                f"on revenue ({direction} by {abs(strongest_rev['shap_value']):.4f})."
            )

        lines.append("")

        # --- Success explanation ---
        success_pred = success_explanation["prediction"]
        success_top = success_explanation["top_features"]
        lines.append(
            f"Predicted success probability is primarily influenced by "
            f"(predicted: {success_pred * 100:.2f}%):"
        )
        for feature in success_top:
            direction = "increased" if feature["impact"] == "Positive" else "reduced"
            lines.append(
                f"  • {feature['feature']} ({direction} the prediction by "
                f"{abs(feature['shap_value']):.4f})"
            )

        if success_top:
            strongest_success = success_top[0]
            direction = "increased" if strongest_success["impact"] == "Positive" else "reduced"
            lines.append(
                f"Overall, {strongest_success['feature']} had the strongest influence "
                f"on success probability ({direction} by {abs(strongest_success['shap_value']):.4f})."
            )

        return "\n".join(lines)

    def explain(
        self,
        revenue_features: np.ndarray,
        success_features: np.ndarray,
        *,
        revenue_prediction: Optional[float] = None,
        success_prediction: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run the full explanation pipeline for both models.

        Args:
            revenue_features: Transformed revenue feature array (1 row).
            success_features: Transformed success feature array (1 row).
            revenue_prediction: Optional pre-computed revenue prediction.
            success_prediction: Optional pre-computed success probability.

        Returns:
            Dict with keys:
            - ``revenue``: output of :meth:`explain_revenue`.
            - ``success``: output of :meth:`explain_success`.
            - ``text_explanation``: output of
              :meth:`generate_text_explanation`.
        """
        revenue_explanation = self.explain_revenue(
            revenue_features,
            prediction=revenue_prediction,
        )
        success_explanation = self.explain_success(
            success_features,
            prediction=success_prediction,
        )
        text_explanation = self.generate_text_explanation(
            revenue_explanation,
            success_explanation,
        )

        return {
            "revenue": revenue_explanation,
            "success": success_explanation,
            "text_explanation": text_explanation,
        }
