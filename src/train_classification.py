from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV

from data_preprocessing import FEATURE_COLUMNS, prepare_classification_data
from evaluate import evaluate_classification
from utils import load_model_artifact, save_model_artifact, write_metrics_section

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "datasets" / "final_business_dataset.csv"
REVENUE_MODEL_PATH = ROOT_DIR / "models" / "revenue_model.pkl"
MODEL_PATH = ROOT_DIR / "models" / "success_model.pkl"
METRICS_PATH = ROOT_DIR / "outputs" / "metrics.txt"
PROCESSED_DATA_PATH = ROOT_DIR / "outputs" / "processed_classification.npz"
FEATURE_IMPORTANCE_PATH = ROOT_DIR / "outputs" / "feature_importance.png"
FEATURE_ORDER_LOG_PATH = ROOT_DIR / "outputs" / "feature_order_classification.txt"
FOOTFALL_IMPORTANCE_LOG_PATH = ROOT_DIR / "outputs" / "footfall_importance.txt"
MODEL_COMPARISON_PATH = ROOT_DIR / "outputs" / "model_comparison.txt"


def tune_random_forest_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> tuple[RandomForestClassifier, Dict[str, object]]:
    model = RandomForestClassifier(random_state=random_state, class_weight="balanced", n_jobs=1)
    param_distributions = {
        "n_estimators": [300, 600],
        "max_depth": [12, 16],
        "min_samples_split": [4, 12],
        "min_samples_leaf": [2, 6],
        "max_features": ["sqrt", 0.75],
    }
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=8,
        scoring="f1",
        cv=3,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def train_hgb_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        random_state=random_state,
        learning_rate=0.05,
        max_iter=500,
        max_depth=10,
        min_samples_leaf=12,
        l2_regularization=0.1,
        class_weight="balanced",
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
        scoring="f1",
        n_jobs=-1,
    )
    return np.asarray(result.importances_mean, dtype=float)


def _plot_importance_on_axis(
    axis,
    *,
    importances: np.ndarray,
    feature_names: list[str],
    title: str,
    color: str,
    top_n: int,
) -> None:
    sorted_indices = importances.argsort()[::-1][:top_n]
    sorted_names = [feature_names[idx] for idx in sorted_indices]
    sorted_scores = [float(importances[idx]) for idx in sorted_indices]

    axis.barh(sorted_names[::-1], sorted_scores[::-1], color=color)
    axis.set_xlabel("Importance")
    axis.set_title(title)


def save_combined_feature_importance_plot(
    *,
    classification_importances: np.ndarray,
    classification_feature_names: list[str],
    regression_artifact_path: Path,
    output_path: Path,
    top_n: int = 15,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if regression_artifact_path.exists():
        revenue_artifact = load_model_artifact(regression_artifact_path)
        regression_importances = np.asarray(revenue_artifact.get("computed_importances", []), dtype=float)
        regression_names = list(revenue_artifact.get("feature_names", []))

        if len(regression_importances) == len(regression_names) and len(regression_names) > 0:
            figure, axes = plt.subplots(1, 2, figsize=(16, 7))
            _plot_importance_on_axis(
                axes[0],
                importances=regression_importances,
                feature_names=regression_names,
                title="Regression Feature Importance",
                color="#1f7a8c",
                top_n=top_n,
            )
            _plot_importance_on_axis(
                axes[1],
                importances=classification_importances,
                feature_names=classification_feature_names,
                title="Classification Feature Importance",
                color="#2f6f48",
                top_n=top_n,
            )
            plt.tight_layout()
            plt.savefig(output_path, dpi=300)
            plt.close(figure)
            return

    figure, axis = plt.subplots(1, 1, figsize=(11, 7))
    _plot_importance_on_axis(
        axis,
        importances=classification_importances,
        feature_names=classification_feature_names,
        title="Classification Feature Importance",
        color="#2f6f48",
        top_n=top_n,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(figure)


def log_feature_order(
    *,
    raw_feature_order: list[str],
    transformed_feature_order: list[str],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Classification Feature Order Audit",
        f"Raw feature order: {raw_feature_order}",
        f"Transformed feature count: {len(transformed_feature_order)}",
        f"Transformed feature order: {transformed_feature_order}",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_footfall_importance(importance: float, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Classification Footfall Importance",
        f"Footfall_per_Day importance: {importance:.8f}",
    ]
    prefix = "\n" if output_path.exists() and output_path.stat().st_size > 0 else ""
    with output_path.open("a", encoding="utf-8") as file_handle:
        file_handle.write(prefix + "\n".join(lines) + "\n")


def append_classification_comparison(
    *,
    rf_metrics: Dict[str, float],
    hgb_metrics: Dict[str, float],
    best_model_name: str,
    output_path: Path,
) -> None:
    lines = [
        "Classification Model Comparison",
        "RandomForestClassifier:",
        f"  Accuracy: {rf_metrics['Accuracy']:.4f}",
        f"  Precision: {rf_metrics['Precision']:.4f}",
        f"  Recall: {rf_metrics['Recall']:.4f}",
        f"  F1: {rf_metrics['F1']:.4f}",
        "HistGradientBoostingClassifier:",
        f"  Accuracy: {hgb_metrics['Accuracy']:.4f}",
        f"  Precision: {hgb_metrics['Precision']:.4f}",
        f"  Recall: {hgb_metrics['Recall']:.4f}",
        f"  F1: {hgb_metrics['F1']:.4f}",
        f"Selected best classification model: {best_model_name}",
    ]
    prefix = "\n" if output_path.exists() and output_path.stat().st_size > 0 else ""
    with output_path.open("a", encoding="utf-8") as file_handle:
        file_handle.write(prefix + "\n".join(lines) + "\n")


def train_success_model(random_state: int = 42) -> Dict[str, float]:
    prepared_data = prepare_classification_data(
        data_path=DATA_PATH,
        processed_output_path=PROCESSED_DATA_PATH,
    )

    log_feature_order(
        raw_feature_order=list(FEATURE_COLUMNS),
        transformed_feature_order=prepared_data.feature_names,
        output_path=FEATURE_ORDER_LOG_PATH,
    )

    rf_model, rf_best_params = tune_random_forest_classifier(
        prepared_data.X_train,
        prepared_data.y_train,
        random_state=random_state,
    )
    hgb_model = train_hgb_classifier(
        prepared_data.X_train,
        prepared_data.y_train,
        random_state=random_state,
    )

    rf_predictions = rf_model.predict(prepared_data.X_test)
    hgb_predictions = hgb_model.predict(prepared_data.X_test)

    rf_metrics = evaluate_classification(prepared_data.y_test, rf_predictions)
    hgb_metrics = evaluate_classification(prepared_data.y_test, hgb_predictions)

    if hgb_metrics["F1"] > rf_metrics["F1"]:
        best_model = hgb_model
        best_name = "HistGradientBoostingClassifier"
        best_params: Dict[str, object] = {
            "learning_rate": 0.05,
            "max_iter": 500,
            "max_depth": 10,
            "min_samples_leaf": 12,
            "l2_regularization": 0.1,
            "class_weight": "balanced",
        }
        best_metrics = hgb_metrics
    else:
        best_model = rf_model
        best_name = "RandomForestClassifier"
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
        "candidate_models": ["RandomForestClassifier", "HistGradientBoostingClassifier"],
        "model_selection_metric": "F1",
        "model_selection_rule": "Higher F1 on held-out test set",
        "preprocessor": prepared_data.preprocessor,
        "feature_columns": FEATURE_COLUMNS,
        "feature_names": prepared_data.feature_names,
        "best_params": best_params,
        "footfall_importance": footfall_importance,
        "rf_metrics": rf_metrics,
        "hgb_metrics": hgb_metrics,
        "success_rule": {
            "median_revenue": prepared_data.success_revenue_median,
            "median_footfall": prepared_data.success_footfall_median,
            "rule": "Provided by dataset or generated from median-based score",
        },
        "computed_importances": best_importances.tolist(),
    }
    save_model_artifact(artifact, MODEL_PATH)

    save_combined_feature_importance_plot(
        classification_importances=best_importances,
        classification_feature_names=prepared_data.feature_names,
        regression_artifact_path=REVENUE_MODEL_PATH,
        output_path=FEATURE_IMPORTANCE_PATH,
    )

    append_footfall_importance(footfall_importance, FOOTFALL_IMPORTANCE_LOG_PATH)
    append_classification_comparison(
        rf_metrics=rf_metrics,
        hgb_metrics=hgb_metrics,
        best_model_name=best_name,
        output_path=MODEL_COMPARISON_PATH,
    )

    write_metrics_section(METRICS_PATH, "Classification Metrics", best_metrics, append=True)
    return best_metrics


if __name__ == "__main__":
    metrics = train_success_model()
    print("Classification training complete.")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")
