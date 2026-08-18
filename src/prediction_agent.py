"""Prediction Agent for the multi-agent entrepreneurial decision support system.

This module encapsulates all prediction-related functionality that was previously
embedded inside ``app.py``. It provides a single ``PredictionAgent`` class that
loads trained model artifacts, preprocesses business scenario inputs, predicts
revenue and success probability, generates footfall sensitivity curves, and
exposes prediction explanations for the dashboard.

The implementation preserves the exact baseline behavior:
- Same model artifacts are loaded (``models/revenue_model.pkl``,
  ``models/success_model.pkl``).
- Same preprocessing pipeline is applied (``add_engineered_features`` +
  ``align_input_to_artifact_feature_order`` + ColumnTransformer transform).
- Same sensitivity smoothing parameters are used (elasticity 0.9/1.0,
  trend weights 0.75/0.05).
- No formulas, thresholds, or algorithms are modified.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    INR_PER_LAKH,
    REVENUE_MODEL_PATH,
    SENSITIVITY_ANCHOR_FOOTFALL,
    SENSITIVITY_FOOTFALL_MAX,
    SENSITIVITY_FOOTFALL_MIN,
    SENSITIVITY_FOOTFALL_STEP,
    SENSITIVITY_REVENUE_ELASTICITY,
    SENSITIVITY_REVENUE_TREND_WEIGHT,
    SENSITIVITY_SUCCESS_ELASTICITY,
    SENSITIVITY_SUCCESS_TREND_WEIGHT,
    SUCCESS_MODEL_PATH,
)
from src.dashboard_utils import (
    classification_forest_vote_probability_vector,
    classification_forest_vote_summary,
    interpolate_curve_value,
    monotonic_footfall_adjustment,
    to_dense_array,
)
from src.data_preprocessing import add_engineered_features, map_location_to_category
from src.utils import load_model_artifact

# Module-level cache for the ExplainabilityAgent (lazy-loaded to avoid
# importing SHAP at module import time).
_explainability_agent: Optional["ExplainabilityAgent"] = None


def _get_explainability_agent() -> "ExplainabilityAgent":
    """Return a cached ExplainabilityAgent instance (models loaded once)."""
    global _explainability_agent
    if _explainability_agent is None:
        from src.explainability_agent import ExplainabilityAgent

        _explainability_agent = ExplainabilityAgent(load_on_init=True)
    return _explainability_agent


class PredictionAgent:
    """Encapsulate revenue prediction and success classification.

    The PredictionAgent owns the trained model artifacts and exposes a clean
    interface for predicting revenue (Rs lakh per month), success probability,
    footfall sensitivity curves, and prediction explanations.

    Attributes:
        revenue_model_path: Path to the revenue regression model artifact.
        success_model_path: Path to the success classification model artifact.
        revenue_artifact: Loaded revenue model artifact (dict) or None.
        success_artifact: Loaded success model artifact (dict) or None.
        _revenue_model: Underlying regression model (or None).
        _success_model: Underlying classification model (or None).
    """

    def __init__(
        self,
        revenue_model_path: Optional[Path | str] = None,
        success_model_path: Optional[Path | str] = None,
        load_on_init: bool = True,
    ) -> None:
        """Initialize the PredictionAgent.

        Args:
            revenue_model_path: Path to the revenue regression model artifact.
                Defaults to ``REVENUE_MODEL_PATH`` from config.
            success_model_path: Path to the success classification model artifact.
                Defaults to ``SUCCESS_MODEL_PATH`` from config.
            load_on_init: If True, load both model artifacts immediately.

        Raises:
            FileNotFoundError: If ``load_on_init`` is True and a model file is
                missing on disk.
        """
        self.revenue_model_path = Path(revenue_model_path) if revenue_model_path else REVENUE_MODEL_PATH
        self.success_model_path = Path(success_model_path) if success_model_path else SUCCESS_MODEL_PATH

        self.revenue_artifact: Optional[Dict] = None
        self.success_artifact: Optional[Dict] = None
        self._revenue_model = None
        self._success_model = None

        if load_on_init:
            self.load_models()

    # ------------------------------------------------------------------
    # Model Loading
    # ------------------------------------------------------------------

    def load_models(self) -> Tuple[Dict, Dict]:
        """Load both trained model artifacts from disk.

        Returns:
            A tuple ``(revenue_artifact, success_artifact)`` where each element
            is the corresponding joblib-loaded artifact dictionary.

        Raises:
            FileNotFoundError: If either model file does not exist.

        Example:
            >>> agent = PredictionAgent()
            >>> revenue_art, success_art = agent.load_models()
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

        return self.revenue_artifact, self.success_artifact

    def models_loaded(self) -> bool:
        """Return True if both model artifacts are loaded.

        Returns:
            True when ``revenue_artifact`` and ``success_artifact`` are not None.
        """
        return self.revenue_artifact is not None and self.success_artifact is not None

    # ------------------------------------------------------------------
    # Input Construction & Alignment
    # ------------------------------------------------------------------

    def build_input_row(
        self,
        *,
        seating_capacity: int,
        average_meal_price: float,
        expected_footfall: int,
        city: str,
        cuisine: str,
        competition: str = "Medium",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
        """Build model and display DataFrames from a business scenario.

        Args:
            seating_capacity: Number of seats.
            average_meal_price: Average meal price in rupees.
            expected_footfall: Expected footfall per day.
            city: City / location label.
            cuisine: Cuisine type.
            competition: Competition level ("Low", "Medium", or "High").

        Returns:
            A tuple ``(model_input_df, display_df, location_category)``:
            - ``model_input_df``: DataFrame with model feature columns.
            - ``display_df``: Human-readable DataFrame for dashboard display.
            - ``location_category``: Mapped location category string.
        """
        location_category = map_location_to_category(city)

        model_row = {
            "Capacity": seating_capacity,
            "Avg_Spend": average_meal_price,
            "Footfall_per_Day": expected_footfall,
            "Competition": competition,
            "Location": location_category,
            "Cuisine": cuisine,
        }
        model_input_df = pd.DataFrame([model_row])
        model_input_df = add_engineered_features(model_input_df)
        model_input_df = model_input_df.reindex(columns=FEATURE_COLUMNS)

        display_row = {
            "Capacity": seating_capacity,
            "Avg Meal Price / Average Spend": average_meal_price,
            "Footfall per day": expected_footfall,
            "Competition": competition,
            "Actual Location / City": city,
            "Mapped Location": location_category,
            "Cuisine Type": cuisine,
        }
        display_df = pd.DataFrame([display_row])

        return model_input_df, display_df, location_category

    def align_input_to_artifact_feature_order(
        self,
        input_df: pd.DataFrame,
        artifact: Dict,
        *,
        model_name: str,
    ) -> Tuple[pd.DataFrame, bool, List[str], List[str]]:
        """Align inference input columns to the artifact's trained feature order.

        Args:
            input_df: DataFrame whose columns must be reordered.
            artifact: Model artifact dict containing ``feature_columns``.
            model_name: Human-readable model name used in error messages.

        Returns:
            Tuple ``(aligned_df, order_matches, trained_order, inference_order)``.

        Raises:
            ValueError: If the input DataFrame is missing required feature columns.
        """
        trained_feature_order = list(artifact.get("feature_columns", FEATURE_COLUMNS))
        inference_feature_order = input_df.columns.tolist()

        missing_features = [name for name in trained_feature_order if name not in input_df.columns]
        if missing_features:
            missing_text = ", ".join(missing_features)
            raise ValueError(f"{model_name} inference input is missing features: {missing_text}")

        aligned_input_df = input_df.reindex(columns=trained_feature_order)
        order_matches = inference_feature_order == trained_feature_order
        return aligned_input_df, order_matches, trained_feature_order, inference_feature_order

    def validate_transformed_feature_count(
        self,
        model,
        transformed: np.ndarray,
        model_name: str,
    ) -> None:
        """Validate that transformed feature width matches the model expectation.

        Args:
            model: sklearn model with ``n_features_in_`` attribute.
            transformed: Transformed feature array (dense or sparse).
            model_name: Human-readable model name for error messages.

        Raises:
            ValueError: If the transformed width does not match ``n_features_in_``.
        """
        transformed_array = to_dense_array(transformed)
        if transformed_array.ndim == 1:
            transformed_array = transformed_array.reshape(1, -1)

        expected = getattr(model, "n_features_in_", transformed_array.shape[1])
        actual = transformed_array.shape[1]
        if int(actual) != int(expected):
            raise ValueError(
                f"{model_name} received transformed width {actual}, expected {expected}. "
                "Check preprocessing feature order alignment."
            )

    def preprocess_input(
        self,
        input_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, bool, bool, List[str], List[str], List[str], List[str]]:
        """Preprocess raw input rows into transformed feature arrays for both models.

        Args:
            input_df: Raw model input DataFrame with feature columns.

        Returns:
            Tuple containing:
            - ``revenue_features``: transformed revenue feature array.
            - ``success_features``: transformed success feature array.
            - ``revenue_order_matches``: whether inference order matched training.
            - ``success_order_matches``: whether inference order matched training.
            - ``regression_training_feature_order``: trained regression columns.
            - ``regression_inference_feature_order``: inference regression columns.
            - ``success_training_feature_order``: trained classification columns.
            - ``success_inference_feature_order``: inference classification columns.

        Raises:
            FileNotFoundError: If models are not loaded.
            ValueError: If transformed feature counts are inconsistent with models.
        """
        if not self.models_loaded():
            self.load_models()

        aligned_revenue_input, revenue_order_matches, reg_train_order, reg_infer_order = (
            self.align_input_to_artifact_feature_order(
                input_df,
                self.revenue_artifact,
                model_name="Revenue model",
            )
        )
        aligned_success_input, success_order_matches, cls_train_order, cls_infer_order = (
            self.align_input_to_artifact_feature_order(
                input_df,
                self.success_artifact,
                model_name="Success model",
            )
        )

        revenue_features = to_dense_array(
            self.revenue_artifact["preprocessor"].transform(aligned_revenue_input)
        )
        success_features = to_dense_array(
            self.success_artifact["preprocessor"].transform(aligned_success_input)
        )

        self.validate_transformed_feature_count(
            self._revenue_model,
            revenue_features,
            "Revenue model",
        )
        self.validate_transformed_feature_count(
            self._success_model,
            success_features,
            "Success model",
        )

        return (
            revenue_features,
            success_features,
            revenue_order_matches,
            success_order_matches,
            reg_train_order,
            reg_infer_order,
            cls_train_order,
            cls_infer_order,
        )

    # ------------------------------------------------------------------
    # Prediction Helpers
    # ------------------------------------------------------------------

    def get_success_probability(self, transformed_features: np.ndarray) -> float:
        """Compute model-level success probability for a single row.

        Args:
            transformed_features: Transformed feature array (1 row).

        Returns:
            Success probability in [0, 1].
        """
        model = self._success_model
        if hasattr(model, "predict_proba"):
            return float(model.predict_proba(transformed_features)[0, 1])

        decision_score = float(model.decision_function(transformed_features)[0])
        return float(1.0 / (1.0 + np.exp(-decision_score)))

    def get_success_probability_vector(self, transformed_features: np.ndarray) -> np.ndarray:
        """Compute success-vote probability vector from the classification model.

        Args:
            transformed_features: Transformed feature array (one or more rows).

        Returns:
            Array of success probabilities (one per row).
        """
        model = self._success_model
        if hasattr(model, "estimators_"):
            return classification_forest_vote_probability_vector(model, transformed_features)

        if hasattr(model, "predict_proba"):
            return np.asarray(model.predict_proba(transformed_features)[:, 1], dtype=float)

        decision_scores = np.asarray(model.decision_function(transformed_features), dtype=float)
        return 1.0 / (1.0 + np.exp(-decision_scores))

    def get_vote_summary(self, transformed_features: np.ndarray) -> Dict[str, float]:
        """Return forest vote summary for the success classification model.

        Args:
            transformed_features: Transformed feature array (1 row).

        Returns:
            Dict with ``total_trees``, ``success_votes``, ``failure_votes``,
            and ``success_probability``.
        """
        model = self._success_model
        if hasattr(model, "estimators_"):
            return classification_forest_vote_summary(model, transformed_features)

        probability = self.get_success_probability(transformed_features)
        return {
            "total_trees": 0,
            "success_votes": float(probability),
            "failure_votes": float(1.0 - probability),
            "success_probability": float(probability),
        }

    def predict_revenue(self, transformed_features: np.ndarray) -> float:
        """Predict raw monthly revenue in Rs lakh.

        Args:
            transformed_features: Transformed revenue feature array (1 row).

        Returns:
            Predicted revenue in Rs lakh per month.

        Raises:
            FileNotFoundError: If models are not loaded.
        """
        if not self.models_loaded():
            self.load_models()
        return float(self._revenue_model.predict(transformed_features)[0])

    def predict_success(self, transformed_features: np.ndarray) -> Dict[str, float]:
        """Predict success probability and return vote summary.

        Args:
            transformed_features: Transformed success feature array (1 row).

        Returns:
            Dict containing ``model_success_probability`` and ``vote_summary``.

        Raises:
            FileNotFoundError: If models are not loaded.
        """
        if not self.models_loaded():
            self.load_models()

        model_success_probability = self.get_success_probability(transformed_features)
        vote_summary = self.get_vote_summary(transformed_features)

        return {
            "model_success_probability": model_success_probability,
            "vote_summary": vote_summary,
        }

    # ------------------------------------------------------------------
    # Sensitivity Curve
    # ------------------------------------------------------------------

    def generate_sensitivity_curve(
        self,
        *,
        seating_capacity: int,
        average_meal_price: float,
        city: str,
        cuisine: str,
        selected_footfall: int,
        competition: str,
    ) -> pd.DataFrame:
        """Generate footfall sensitivity DataFrame for a single scenario.

        Evaluates the models across a fixed footfall grid (20–200 in steps of
        10, plus the selected footfall if outside the grid) and returns raw
        and smoothed revenue / success probability columns.

        Args:
            seating_capacity: Number of seats.
            average_meal_price: Average meal price in rupees.
            city: City / location label.
            cuisine: Cuisine type.
            selected_footfall: User-selected footfall per day.
            competition: Competition level ("Low", "Medium", or "High").

        Returns:
            DataFrame with columns:
            ``Footfall_per_Day``, ``Revenue (Raw)``, ``Revenue (Smoothed)``,
            ``Success Probability (Raw)``, ``Success Probability (Smoothed)``.

        Raises:
            FileNotFoundError: If models are not loaded.
        """
        if not self.models_loaded():
            self.load_models()

        location_category = map_location_to_category(city)

        footfall_grid = np.arange(
            SENSITIVITY_FOOTFALL_MIN,
            SENSITIVITY_FOOTFALL_MAX + SENSITIVITY_FOOTFALL_STEP,
            SENSITIVITY_FOOTFALL_STEP,
            dtype=int,
        )
        if selected_footfall not in footfall_grid:
            footfall_grid = np.sort(np.unique(np.append(footfall_grid, selected_footfall)))

        sensitivity_rows = [
            {
                "Capacity": seating_capacity,
                "Avg_Spend": average_meal_price,
                "Footfall_per_Day": int(footfall),
                "Competition": competition,
                "Location": location_category,
                "Cuisine": cuisine,
            }
            for footfall in footfall_grid
        ]

        base_df = pd.DataFrame(sensitivity_rows)
        base_df = add_engineered_features(base_df)

        revenue_input_df = base_df.reindex(
            columns=list(self.revenue_artifact.get("feature_columns", FEATURE_COLUMNS))
        )
        success_input_df = base_df.reindex(
            columns=list(self.success_artifact.get("feature_columns", FEATURE_COLUMNS))
        )

        revenue_transformed = to_dense_array(
            self.revenue_artifact["preprocessor"].transform(revenue_input_df)
        )
        success_transformed = to_dense_array(
            self.success_artifact["preprocessor"].transform(success_input_df)
        )

        revenue_raw = np.asarray(
            self._revenue_model.predict(revenue_transformed),
            dtype=float,
        )
        success_vote_raw = self.get_success_probability_vector(success_transformed)

        revenue_smoothed = monotonic_footfall_adjustment(
            footfall_grid,
            revenue_raw,
            anchor_footfall=SENSITIVITY_ANCHOR_FOOTFALL,
            elasticity=SENSITIVITY_REVENUE_ELASTICITY,
            trend_weight=SENSITIVITY_REVENUE_TREND_WEIGHT,
        )
        success_smoothed = monotonic_footfall_adjustment(
            footfall_grid,
            success_vote_raw,
            anchor_footfall=SENSITIVITY_ANCHOR_FOOTFALL,
            elasticity=SENSITIVITY_SUCCESS_ELASTICITY,
            trend_weight=SENSITIVITY_SUCCESS_TREND_WEIGHT,
        )
        success_smoothed = np.clip(success_smoothed, 0.0, 1.0)

        return pd.DataFrame(
            {
                "Footfall_per_Day": footfall_grid,
                "Revenue (Raw)": revenue_raw,
                "Revenue (Smoothed)": revenue_smoothed,
                "Success Probability (Raw)": success_vote_raw,
                "Success Probability (Smoothed)": success_smoothed,
            }
        )

    @staticmethod
    def interpolate_curve_value(
        x_values: np.ndarray,
        y_values: np.ndarray,
        target_x: float,
    ) -> float:
        """Interpolate y for a target x from a 1D curve.

        Args:
            x_values: 1D array of x coordinates.
            y_values: 1D array of y coordinates.
            target_x: Target x value to interpolate.

        Returns:
            Interpolated y value.
        """
        return interpolate_curve_value(x_values, y_values, target_x)

    # ------------------------------------------------------------------
    # Prediction Explanation
    # ------------------------------------------------------------------

    def explain_prediction(
        self,
        revenue_features: np.ndarray,
        classification_features: np.ndarray,
    ) -> Dict[str, object]:
        """Build encoded-input debug information for prediction explanation.

        Args:
            revenue_features: Transformed revenue feature array (1 row).
            classification_features: Transformed success feature array (1 row).

        Returns:
            Dict containing:
            - ``encoded_regression_df``: DataFrame of encoded revenue features.
            - ``encoded_classification_df``: DataFrame of encoded success features.
            - ``regression_contribution_df``: contribution proxy DataFrame.
            - ``classification_contribution_df``: contribution proxy DataFrame.

        Raises:
            FileNotFoundError: If models are not loaded.
        """
        if not self.models_loaded():
            self.load_models()

        from src.dashboard_utils import feature_contribution_proxy

        encoded_regression_df = self._build_encoded_input_debug_df(
            revenue_features,
            list(self.revenue_artifact.get("feature_names", [])),
        )
        encoded_classification_df = self._build_encoded_input_debug_df(
            classification_features,
            list(self.success_artifact.get("feature_names", [])),
        )

        regression_contribution_df = feature_contribution_proxy(
            revenue_features,
            self.revenue_artifact.get("feature_names", []),
            self.revenue_artifact.get("computed_importances", []),
        )
        classification_contribution_df = feature_contribution_proxy(
            classification_features,
            self.success_artifact.get("feature_names", []),
            self.success_artifact.get("computed_importances", []),
        )

        return {
            "encoded_regression_df": encoded_regression_df,
            "encoded_classification_df": encoded_classification_df,
            "regression_contribution_df": regression_contribution_df,
            "classification_contribution_df": classification_contribution_df,
        }

    @staticmethod
    def _build_encoded_input_debug_df(
        transformed_row: np.ndarray,
        feature_names: List[str],
    ) -> pd.DataFrame:
        """Build a DataFrame view of the encoded input vector for debugging.

        Args:
            transformed_row: Transformed feature array (1 or 2 dimensions).
            feature_names: Names of the encoded features.

        Returns:
            DataFrame with columns ``Encoded Feature`` and ``Encoded Value``.
        """
        if transformed_row.ndim == 2:
            row_values = transformed_row[0]
        else:
            row_values = transformed_row

        encoded_df = pd.DataFrame(
            {
                "Encoded Feature": feature_names,
                "Encoded Value": np.asarray(row_values, dtype=float),
            }
        )
        encoded_df["Encoded Value"] = encoded_df["Encoded Value"].round(6)
        return encoded_df

    # ------------------------------------------------------------------
    # High-Level Orchestration
    # ------------------------------------------------------------------

    def predict(
        self,
        *,
        seating_capacity: int,
        average_meal_price: float,
        expected_footfall: int,
        city: str,
        cuisine: str,
        competition: str = "Medium",
    ) -> Dict[str, object]:
        """Run the full prediction pipeline for a single business scenario.

        This performs: input row construction, preprocessing, raw revenue and
        success probability prediction, sensitivity curve generation, smoothing,
        and interpolation.

        Args:
            seating_capacity: Number of seats.
            average_meal_price: Average meal price in rupees.
            expected_footfall: Expected footfall per day.
            city: City / location label.
            cuisine: Cuisine type.
            competition: Competition level ("Low", "Medium", or "High").

        Returns:
            Dict containing:
            - ``model_input_df``: raw model input DataFrame.
            - ``display_df``: human-readable display DataFrame.
            - ``location_category``: mapped location category.
            - ``raw_predicted_revenue``: raw revenue (Rs lakh / month).
            - ``model_success_probability``: model success probability.
            - ``vote_summary``: forest vote summary dict.
            - ``raw_success_vote_probability``: raw forest vote probability.
            - ``sensitivity_df``: sensitivity curve DataFrame.
            - ``predicted_revenue``: smoothed revenue (Rs lakh / month).
            - ``success_probability``: smoothed success probability.
            - ``predicted_revenue_in_inr``: smoothed revenue in INR.
            - ``revenue_features``: transformed revenue features.
            - ``success_features``: transformed success features.
            - ``revenue_order_matches``: feature order match flag.
            - ``success_order_matches``: feature order match flag.
            - ``regression_training_feature_order``: trained regression order.
            - ``regression_inference_feature_order``: inference regression order.
            - ``success_training_feature_order``: trained classification order.
            - ``success_inference_feature_order``: inference classification order.

        Raises:
            FileNotFoundError: If models are not loaded.
            ValueError: If transformed feature counts are inconsistent.
        """
        if not self.models_loaded():
            self.load_models()

        # 1. Build input rows.
        model_input_df, display_df, location_category = self.build_input_row(
            seating_capacity=seating_capacity,
            average_meal_price=average_meal_price,
            expected_footfall=expected_footfall,
            city=city,
            cuisine=cuisine,
            competition=competition,
        )

        # 2. Preprocess input.
        (
            revenue_features,
            success_features,
            revenue_order_matches,
            success_order_matches,
            reg_train_order,
            reg_infer_order,
            cls_train_order,
            cls_infer_order,
        ) = self.preprocess_input(model_input_df)

        # 3. Raw predictions.
        raw_predicted_revenue = self.predict_revenue(revenue_features)
        success_result = self.predict_success(success_features)
        model_success_probability = success_result["model_success_probability"]
        vote_summary = success_result["vote_summary"]
        raw_success_vote_probability = float(vote_summary["success_probability"])

        # 4. Sensitivity curve.
        sensitivity_df = self.generate_sensitivity_curve(
            seating_capacity=seating_capacity,
            average_meal_price=average_meal_price,
            city=city,
            cuisine=cuisine,
            selected_footfall=expected_footfall,
            competition=competition,
        )

        # 5. Smoothing via interpolation.
        predicted_revenue = self.interpolate_curve_value(
            sensitivity_df["Footfall_per_Day"],
            sensitivity_df["Revenue (Smoothed)"],
            float(expected_footfall),
        )
        success_probability = self.interpolate_curve_value(
            sensitivity_df["Footfall_per_Day"],
            sensitivity_df["Success Probability (Smoothed)"],
            float(expected_footfall),
        )
        predicted_revenue_in_inr = predicted_revenue * INR_PER_LAKH

        # 6. SHAP-based explanation (independent — does not modify any
        #    existing prediction values or calculations).
        explanation = _get_explainability_agent().explain(
            revenue_features=revenue_features,
            success_features=success_features,
            revenue_prediction=raw_predicted_revenue,
            success_prediction=model_success_probability,
        )

        return {
            "model_input_df": model_input_df,
            "display_df": display_df,
            "location_category": location_category,
            "raw_predicted_revenue": raw_predicted_revenue,
            "model_success_probability": model_success_probability,
            "vote_summary": vote_summary,
            "raw_success_vote_probability": raw_success_vote_probability,
            "sensitivity_df": sensitivity_df,
            "predicted_revenue": predicted_revenue,
            "success_probability": success_probability,
            "predicted_revenue_in_inr": predicted_revenue_in_inr,
            "revenue_features": revenue_features,
            "success_features": success_features,
            "revenue_order_matches": revenue_order_matches,
            "success_order_matches": success_order_matches,
            "regression_training_feature_order": reg_train_order,
            "regression_inference_feature_order": reg_infer_order,
            "success_training_feature_order": cls_train_order,
            "success_inference_feature_order": cls_infer_order,
            "explanation": explanation,
        }
