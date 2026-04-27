from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


def to_dense_array(matrix: Any) -> np.ndarray:
    """Convert sparse matrices to dense arrays for tree-level predictions."""
    if hasattr(matrix, "toarray"):
        return matrix.toarray()
    return np.asarray(matrix)


def format_inr_lakh(amount: float) -> str:
    """Format revenue value already represented in lakh units."""
    return f"Rs {amount:.2f}L"


def get_sample_tree_indices(total_trees: int, sample_size: int = 5) -> List[int]:
    """Select a representative set of tree indices across the forest."""
    if total_trees <= 0:
        return []

    bounded_size = max(1, min(sample_size, total_trees))
    if bounded_size == total_trees:
        return list(range(total_trees))

    return np.linspace(0, total_trees - 1, bounded_size, dtype=int).tolist()


def build_input_summary(input_row: pd.Series) -> str:
    """Create a compact text summary of the selected input scenario."""
    location_category = input_row.get("Location", input_row.get("Location Category", "Unknown"))
    city = input_row.get("City", "N/A")
    capacity = input_row.get("Capacity", input_row.get("Seating Capacity", 0))
    avg_spend = input_row.get("Avg_Spend", input_row.get("Average Meal Price", 0.0))
    footfall = input_row.get("Footfall_per_Day", input_row.get("Expected Footfall", 0))
    return (
        f"Capacity={int(capacity)}, "
        f"AvgSpend={float(avg_spend):.2f}, "
        f"Footfall={int(footfall)}, "
        f"City={city}, "
        f"Location={location_category}, "
        f"Cuisine={input_row['Cuisine']}"
    )


def regression_tree_insights(
    model: Any,
    transformed_input: np.ndarray,
    input_summary: str,
    sample_size: int = 5,
) -> Tuple[pd.DataFrame, float]:
    """Return tree-level predictions and average revenue for sample trees."""
    rows: List[Dict[str, Any]] = []

    for index in get_sample_tree_indices(len(model.estimators_), sample_size):
        tree_prediction = float(model.estimators_[index].predict(transformed_input)[0])
        rows.append(
            {
                "Tree Number": index + 1,
                "Input Sample": input_summary,
                "Tree Revenue": tree_prediction,
                "Tree Revenue (Formatted)": format_inr_lakh(tree_prediction),
            }
        )

    insight_df = pd.DataFrame(rows)
    final_revenue = float(insight_df["Tree Revenue"].mean()) if not insight_df.empty else 0.0
    return insight_df, final_revenue


def classification_tree_insights(
    model: Any,
    transformed_input: np.ndarray,
    input_summary: str,
    sample_size: int = 5,
) -> Tuple[pd.DataFrame, int, float]:
    """Return tree-level votes with final success vote ratio for sample trees."""
    rows: List[Dict[str, Any]] = []

    for index in get_sample_tree_indices(len(model.estimators_), sample_size):
        vote_raw = int(model.estimators_[index].predict(transformed_input)[0])
        vote_label = "Success" if vote_raw == 1 else "Failure"
        rows.append(
            {
                "Tree Number": index + 1,
                "Input Sample": input_summary,
                "Vote": vote_label,
                "Vote Numeric": vote_raw,
            }
        )

    insight_df = pd.DataFrame(rows)
    success_votes = (
        int(insight_df["Vote Numeric"].sum()) if "Vote Numeric" in insight_df.columns else 0
    )
    total_votes = len(insight_df)
    success_probability = (success_votes / total_votes) if total_votes else 0.0

    return insight_df, success_votes, success_probability


def classification_forest_vote_summary(model: Any, transformed_input: np.ndarray) -> Dict[str, float]:
    """Return vote counts and probability across all trees in classifier forest."""
    total_trees = len(getattr(model, "estimators_", []))
    if total_trees == 0:
        return {
            "total_trees": 0,
            "success_votes": 0,
            "failure_votes": 0,
            "success_probability": 0.0,
        }

    votes = np.asarray(
        [int(tree.predict(transformed_input)[0]) for tree in model.estimators_], dtype=int
    )
    success_votes = int(votes.sum())
    failure_votes = int(total_trees - success_votes)
    success_probability = success_votes / total_trees

    return {
        "total_trees": int(total_trees),
        "success_votes": success_votes,
        "failure_votes": failure_votes,
        "success_probability": float(success_probability),
    }


def classification_forest_vote_probability_vector(
    model: Any,
    transformed_matrix: np.ndarray,
) -> np.ndarray:
    """Return success-vote probabilities for each row from full forest tree votes."""
    matrix = to_dense_array(transformed_matrix)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)

    total_trees = len(getattr(model, "estimators_", []))
    if total_trees == 0:
        return np.zeros(matrix.shape[0], dtype=float)

    probabilities = np.zeros(matrix.shape[0], dtype=float)
    for row_index in range(matrix.shape[0]):
        row = matrix[row_index : row_index + 1]
        votes = np.asarray([int(tree.predict(row)[0]) for tree in model.estimators_], dtype=int)
        probabilities[row_index] = float(votes.sum() / total_trees)

    return probabilities


def enforce_monotonic_increasing(
    x_values: Iterable[float],
    y_values: Iterable[float],
) -> np.ndarray:
    """Fit isotonic smoothing so output is monotonic increasing with x."""
    x_array = np.asarray(list(x_values), dtype=float)
    y_array = np.asarray(list(y_values), dtype=float)

    if len(x_array) <= 1:
        return y_array

    sorter = np.argsort(x_array)
    sorted_x = x_array[sorter]
    sorted_y = y_array[sorter]

    isotonic_model = IsotonicRegression(increasing=True, out_of_bounds="clip")
    smoothed_sorted = isotonic_model.fit_transform(sorted_x, sorted_y)

    smoothed = np.empty_like(smoothed_sorted)
    smoothed[sorter] = smoothed_sorted
    return smoothed


def monotonic_footfall_adjustment(
    footfall_values: Iterable[float],
    raw_values: Iterable[float],
    *,
    anchor_footfall: float = 100.0,
    elasticity: float = 0.9,
    trend_weight: float = 0.65,
) -> np.ndarray:
    """Blend model output with an elasticity trend and enforce monotonic increase."""
    footfall = np.asarray(list(footfall_values), dtype=float)
    raw = np.asarray(list(raw_values), dtype=float)

    if len(footfall) <= 1:
        return raw

    anchor_value = interpolate_curve_value(footfall, raw, anchor_footfall)
    safe_footfall = np.clip(footfall, a_min=1.0, a_max=None)
    trend_curve = anchor_value * np.power(safe_footfall / max(anchor_footfall, 1.0), elasticity)

    weight = float(np.clip(trend_weight, 0.0, 1.0))
    blended = ((1.0 - weight) * raw) + (weight * trend_curve)

    return enforce_monotonic_increasing(footfall, blended)


def interpolate_curve_value(
    x_values: Iterable[float],
    y_values: Iterable[float],
    target_x: float,
) -> float:
    """Interpolate y for a target x from a 1D curve."""
    x_array = np.asarray(list(x_values), dtype=float)
    y_array = np.asarray(list(y_values), dtype=float)

    if len(x_array) == 0:
        return 0.0
    if len(x_array) == 1:
        return float(y_array[0])

    sorter = np.argsort(x_array)
    sorted_x = x_array[sorter]
    sorted_y = y_array[sorter]
    return float(np.interp(target_x, sorted_x, sorted_y))


def feature_contribution_proxy(
    transformed_row: np.ndarray,
    feature_names: Iterable[str],
    importances: Iterable[float],
    top_n: int = 12,
) -> pd.DataFrame:
    """Approximate per-feature contribution as value * importance for debugging."""
    row = to_dense_array(transformed_row)
    if row.ndim == 2:
        row_values = row[0]
    else:
        row_values = row

    feature_name_list = list(feature_names)
    importance_array = np.asarray(list(importances), dtype=float)

    usable_length = min(len(feature_name_list), len(importance_array), len(row_values))
    if usable_length == 0:
        return pd.DataFrame(columns=["Feature", "Encoded Value", "Importance", "Contribution Proxy"])

    values = np.asarray(row_values[:usable_length], dtype=float)
    names = feature_name_list[:usable_length]
    importances_used = importance_array[:usable_length]

    contribution_df = pd.DataFrame(
        {
            "Feature": names,
            "Encoded Value": values,
            "Importance": importances_used,
            "Contribution Proxy": values * importances_used,
        }
    )
    contribution_df = contribution_df.reindex(
        contribution_df["Contribution Proxy"].abs().sort_values(ascending=False).index
    )
    contribution_df = contribution_df.head(top_n).reset_index(drop=True)

    for column in ("Encoded Value", "Importance", "Contribution Proxy"):
        contribution_df[column] = contribution_df[column].round(6)

    return contribution_df


def feature_importance_dataframe(
    feature_names: Iterable[str],
    importances: Iterable[float],
    top_n: int = 15,
) -> pd.DataFrame:
    """Build sorted feature importance dataframe for charts and tables."""
    feature_name_list = list(feature_names)
    importance_array = np.asarray(list(importances), dtype=float)

    if len(feature_name_list) != len(importance_array):
        feature_name_list = [f"Feature {idx}" for idx in range(len(importance_array))]

    importance_df = pd.DataFrame(
        {
            "Feature": feature_name_list,
            "Importance": importance_array,
        }
    ).sort_values("Importance", ascending=False)

    importance_df = importance_df.head(top_n).reset_index(drop=True)
    importance_df["Importance %"] = (importance_df["Importance"] * 100).round(2)

    return importance_df


def get_split_info(processed_path: Path) -> Dict[str, float]:
    """Read train and test sizes from saved processed feature files."""
    if not processed_path.exists():
        return {
            "train_size": 0,
            "test_size": 0,
            "test_ratio": 0.0,
        }

    with np.load(processed_path, allow_pickle=False) as data:
        train_size = int(len(data["y_train"]))
        test_size = int(len(data["y_test"]))

    total = train_size + test_size
    test_ratio = (test_size / total) if total else 0.0

    return {
        "train_size": train_size,
        "test_size": test_size,
        "test_ratio": test_ratio,
    }


def get_forest_max_depth(model: Any) -> int:
    """Compute the maximum observed depth across all trees in a forest."""
    if not hasattr(model, "estimators_"):
        return 0

    estimators = model.estimators_
    if not estimators:
        return 0

    return int(max(estimator.tree_.max_depth for estimator in estimators))
