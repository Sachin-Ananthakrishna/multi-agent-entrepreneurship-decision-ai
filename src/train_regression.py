from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV

from data_preprocessing import FEATURE_COLUMNS, prepare_regression_data
from evaluate import evaluate_regression
from utils import save_model_artifact, write_metrics_section

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "datasets" / "final_business_dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "revenue_model.pkl"
METRICS_PATH = ROOT_DIR / "outputs" / "metrics.txt"
FEATURE_IMPORTANCE_PATH = ROOT_DIR / "outputs" / "feature_importance.png"
PROCESSED_DATA_PATH = ROOT_DIR / "outputs" / "processed_regression.npz"
FEATURE_ORDER_LOG_PATH = ROOT_DIR / "outputs" / "feature_order_regression.txt"
FOOTFALL_IMPORTANCE_LOG_PATH = ROOT_DIR / "outputs" / "footfall_importance.txt"
MODEL_COMPARISON_PATH = ROOT_DIR / "outputs" / "model_comparison.txt"


def log_feature_order(
    *,
    raw_feature_order: list[str],
    transformed_feature_order: list[str],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Regression Feature Order Audit",
        f"Raw feature order: {raw_feature_order}",
        f"Transformed feature count: {len(transformed_feature_order)}",
        f"Transformed feature order: {transformed_feature_order}",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def tune_random_forest_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> tuple[RandomForestRegressor, Dict[str, object]]:
    model = RandomForestRegressor(random_state=random_state, n_jobs=1)
    param_distributions = {
        "n_estimators": [300, 600],
        "max_depth": [16, 30],
        "min_samples_split": [4, 12],
        "min_samples_leaf": [2, 6],
        "max_features": ["sqrt", 0.75],
    }
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=8,
        scoring="neg_root_mean_squared_error",
        cv=3,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def train_hgb_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        random_state=random_state,
        learning_rate=0.05,
        max_iter=500,
        max_depth=10,
        min_samples_leaf=12,
        l2_regularization=0.1,
    )
    model.fit(X_train, y_train)
    return model


def _model_importances(
    *,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int,
) -> np.ndarray:
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_, dtype=float)

    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=random_state,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    return np.asarray(result.importances_mean, dtype=float)


def save_feature_importance_plot(
    *,
    importances: np.ndarray,
    feature_names: list[str],
    model_label: str,
    output_path: Path,
    top_n: int = 20,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sorted_indices = importances.argsort()[::-1][:top_n]
    sorted_names = [feature_names[idx] for idx in sorted_indices]
    sorted_scores = [float(importances[idx]) for idx in sorted_indices]

    plt.figure(figsize=(11, 7))
    plt.barh(sorted_names[::-1], sorted_scores[::-1], color="#1f7a8c")
    plt.xlabel("Importance")
    plt.title(f"{model_label} Feature Importance (Regression)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def write_regression_comparison(
    *,
    rf_metrics: Dict[str, float],
    hgb_metrics: Dict[str, float],
    best_model_name: str,
    output_path: Path,
) -> None:
    lines = [
        "Regression Model Comparison",
        "RandomForestRegressor:",
        f"  MAE: {rf_metrics['MAE']:.4f}",
        f"  RMSE: {rf_metrics['RMSE']:.4f}",
        f"  R2: {rf_metrics['R2']:.4f}",
        "HistGradientBoostingRegressor:",
        f"  MAE: {hgb_metrics['MAE']:.4f}",
        f"  RMSE: {hgb_metrics['RMSE']:.4f}",
        f"  R2: {hgb_metrics['R2']:.4f}",
        f"Selected best regression model: {best_model_name}",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def log_footfall_importance(importance: float, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Regression Footfall Importance",
        f"Footfall_per_Day importance: {importance:.8f}",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_revenue_model(random_state: int = 42) -> Dict[str, float]:
    prepared_data = prepare_regression_data(
        data_path=DATA_PATH,
        processed_output_path=PROCESSED_DATA_PATH,
    )

    log_feature_order(
        raw_feature_order=list(FEATURE_COLUMNS),
        transformed_feature_order=prepared_data.feature_names,
        output_path=FEATURE_ORDER_LOG_PATH,
    )

    rf_model, rf_best_params = tune_random_forest_regressor(
        prepared_data.X_train,
        prepared_data.y_train,
        random_state=random_state,
    )
    hgb_model = train_hgb_regressor(
        prepared_data.X_train,
        prepared_data.y_train,
        random_state=random_state,
    )

    rf_predictions = rf_model.predict(prepared_data.X_test)
    hgb_predictions = hgb_model.predict(prepared_data.X_test)

    rf_metrics = evaluate_regression(prepared_data.y_test, rf_predictions)
    hgb_metrics = evaluate_regression(prepared_data.y_test, hgb_predictions)

    if hgb_metrics["RMSE"] < rf_metrics["RMSE"]:
        best_model = hgb_model
        best_name = "HistGradientBoostingRegressor"
        best_params: Dict[str, object] = {
            "learning_rate": 0.05,
            "max_iter": 500,
            "max_depth": 10,
            "min_samples_leaf": 12,
            "l2_regularization": 0.1,
        }
        best_metrics = hgb_metrics
    else:
        best_model = rf_model
        best_name = "RandomForestRegressor"
        best_params = rf_best_params
        best_metrics = rf_metrics

    best_importances = _model_importances(
        model=best_model,
        X_test=prepared_data.X_test,
        y_test=prepared_data.y_test,
        random_state=random_state,
    )

    footfall_importance = 0.0
    if "Footfall_per_Day" in prepared_data.feature_names:
        idx = prepared_data.feature_names.index("Footfall_per_Day")
        if idx < len(best_importances):
            footfall_importance = float(best_importances[idx])

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "candidate_models": ["RandomForestRegressor", "HistGradientBoostingRegressor"],
        "model_selection_metric": "RMSE",
        "model_selection_rule": "Lower RMSE on held-out test set",
        "preprocessor": prepared_data.preprocessor,
        "feature_columns": FEATURE_COLUMNS,
        "feature_names": prepared_data.feature_names,
        "best_params": best_params,
        "footfall_importance": footfall_importance,
        "rf_metrics": rf_metrics,
        "hgb_metrics": hgb_metrics,
        "computed_importances": best_importances.tolist(),
    }
    save_model_artifact(artifact, MODEL_PATH)

    save_feature_importance_plot(
        importances=best_importances,
        feature_names=prepared_data.feature_names,
        model_label=best_name,
        output_path=FEATURE_IMPORTANCE_PATH,
    )

    log_footfall_importance(footfall_importance, FOOTFALL_IMPORTANCE_LOG_PATH)

    write_regression_comparison(
        rf_metrics=rf_metrics,
        hgb_metrics=hgb_metrics,
        best_model_name=best_name,
        output_path=MODEL_COMPARISON_PATH,
    )

    write_metrics_section(METRICS_PATH, "Regression Metrics", best_metrics, append=False)

    return best_metrics


if __name__ == "__main__":
    metrics = train_revenue_model()
    print("Regression training complete.")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")
