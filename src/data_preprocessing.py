from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2

FEATURE_COLUMNS = [
    "Capacity",
    "Avg_Spend",
    "Footfall_per_Day",
    "Competition",
    "Location",
    "Cuisine",
]

NUMERIC_COLUMNS = [
    "Capacity",
    "Avg_Spend",
    "Footfall_per_Day",
]

CATEGORICAL_COLUMNS = ["Competition", "Location", "Cuisine"]
TARGET_COLUMN = "Monthly_Revenue_L"
SUCCESS_COLUMN = "Success"

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT_DIR / "datasets" / "final_business_dataset.csv"

RAW_COLUMNS_REQUIRED_FOR_FEATURES = FEATURE_COLUMNS + [TARGET_COLUMN]


@dataclass
class PreprocessedData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    feature_names: List[str]
    success_revenue_median: Optional[float] = None
    success_footfall_median: Optional[float] = None


def load_dataset(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    dataset_path = Path(data_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {dataset_path}")
    return pd.read_csv(dataset_path)


def validate_required_columns(df: pd.DataFrame, required_columns: List[str]) -> None:
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"Dataset is missing required columns: {missing_text}")


def map_location_to_category(city: str) -> str:
    """Compatibility helper used by app/sanity scripts; normalize city text."""
    normalized = " ".join(str(city).strip().split())
    return normalized.title() if normalized else "Unknown"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compatibility helper; normalize and clean fields without adding legacy features."""
    engineered_df = df.copy()

    if "Capacity" in engineered_df.columns:
        engineered_df["Capacity"] = pd.to_numeric(engineered_df["Capacity"], errors="coerce")
    if "Avg_Spend" in engineered_df.columns:
        engineered_df["Avg_Spend"] = pd.to_numeric(engineered_df["Avg_Spend"], errors="coerce")
    if "Footfall_per_Day" in engineered_df.columns:
        engineered_df["Footfall_per_Day"] = pd.to_numeric(
            engineered_df["Footfall_per_Day"], errors="coerce"
        )

    for column, fallback in (("Competition", "Low"), ("Location", "Unknown"), ("Cuisine", "General")):
        if column in engineered_df.columns:
            engineered_df[column] = (
                engineered_df[column]
                .astype(str)
                .str.strip()
                .replace("", np.nan)
                .fillna(fallback)
            )

    return engineered_df


def build_modeling_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    validate_required_columns(df, RAW_COLUMNS_REQUIRED_FOR_FEATURES)
    modeled_df = add_engineered_features(df)

    modeled_df["Capacity"] = modeled_df["Capacity"].fillna(modeled_df["Capacity"].median())
    modeled_df["Avg_Spend"] = modeled_df["Avg_Spend"].fillna(modeled_df["Avg_Spend"].median())
    modeled_df["Footfall_per_Day"] = modeled_df["Footfall_per_Day"].fillna(
        modeled_df["Footfall_per_Day"].median()
    )

    return modeled_df


def add_success_column(
    df: pd.DataFrame,
    revenue_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, float, float]:
    """Create success target if missing; otherwise return medians for logging."""
    output_df = add_engineered_features(df.copy())

    median_revenue = float(pd.to_numeric(output_df[revenue_column], errors="coerce").median())
    median_footfall = float(pd.to_numeric(output_df["Footfall_per_Day"], errors="coerce").median())

    if SUCCESS_COLUMN not in output_df.columns:
        revenue_norm = (pd.to_numeric(output_df[revenue_column], errors="coerce") - output_df[revenue_column].min())
        revenue_range = float(output_df[revenue_column].max() - output_df[revenue_column].min())
        revenue_norm = revenue_norm / revenue_range if revenue_range > 0 else 0.5

        footfall_norm = (
            pd.to_numeric(output_df["Footfall_per_Day"], errors="coerce")
            - output_df["Footfall_per_Day"].min()
        )
        footfall_range = float(output_df["Footfall_per_Day"].max() - output_df["Footfall_per_Day"].min())
        footfall_norm = footfall_norm / footfall_range if footfall_range > 0 else 0.5

        score = (0.6 * revenue_norm) + (0.4 * footfall_norm)
        threshold = float(np.nanmedian(score))
        output_df[SUCCESS_COLUMN] = (score > threshold).astype(int)

    output_df[SUCCESS_COLUMN] = pd.to_numeric(output_df[SUCCESS_COLUMN], errors="coerce").fillna(0).astype(int)

    return output_df, median_revenue, median_footfall


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLUMNS),
            ("cat", categorical_pipeline, CATEGORICAL_COLUMNS),
        ]
    )


def _to_dense_array(matrix: np.ndarray) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        return matrix.toarray()
    return np.asarray(matrix)


def extract_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    feature_names = list(NUMERIC_COLUMNS)
    cat_pipeline = preprocessor.named_transformers_["cat"]
    encoder: OneHotEncoder = cat_pipeline.named_steps["encoder"]
    feature_names.extend(encoder.get_feature_names_out(CATEGORICAL_COLUMNS).tolist())
    return feature_names


def save_processed_features(
    output_path: Path | str,
    *,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_file,
        X_train=X_train,
        X_test=X_test,
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test),
        feature_names=np.asarray(feature_names, dtype=str),
    )


def _prepare_train_test_data(
    df: pd.DataFrame,
    target_column: str,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = RANDOM_STATE,
    scale_numeric: bool = False,
    processed_output_path: Path | str | None = None,
    stratify: bool = False,
) -> PreprocessedData:
    modeled_df = build_modeling_dataframe(df)

    required_columns = FEATURE_COLUMNS + [target_column]
    validate_required_columns(modeled_df, required_columns)

    X = modeled_df[FEATURE_COLUMNS]
    y = modeled_df[target_column]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if stratify else None,
    )

    preprocessor = build_preprocessor(scale_numeric=scale_numeric)
    X_train = _to_dense_array(preprocessor.fit_transform(X_train_raw))
    X_test = _to_dense_array(preprocessor.transform(X_test_raw))
    feature_names = extract_feature_names(preprocessor)

    if processed_output_path:
        save_processed_features(
            processed_output_path,
            X_train=X_train,
            X_test=X_test,
            y_train=np.asarray(y_train),
            y_test=np.asarray(y_test),
            feature_names=feature_names,
        )

    return PreprocessedData(
        X_train=X_train,
        X_test=X_test,
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test),
        preprocessor=preprocessor,
        feature_names=feature_names,
    )


def prepare_regression_data(
    data_path: Path | str = DEFAULT_DATA_PATH,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = RANDOM_STATE,
    scale_numeric: bool = False,
    processed_output_path: Path | str | None = None,
) -> PreprocessedData:
    df = load_dataset(data_path)

    return _prepare_train_test_data(
        df,
        TARGET_COLUMN,
        test_size=test_size,
        random_state=random_state,
        scale_numeric=scale_numeric,
        processed_output_path=processed_output_path,
    )


def prepare_classification_data(
    data_path: Path | str = DEFAULT_DATA_PATH,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = RANDOM_STATE,
    scale_numeric: bool = False,
    processed_output_path: Path | str | None = None,
) -> PreprocessedData:
    df = load_dataset(data_path)
    df, median_revenue, median_footfall = add_success_column(df)

    prepared_data = _prepare_train_test_data(
        df,
        SUCCESS_COLUMN,
        test_size=test_size,
        random_state=random_state,
        scale_numeric=scale_numeric,
        processed_output_path=processed_output_path,
        stratify=True,
    )
    prepared_data.success_revenue_median = median_revenue
    prepared_data.success_footfall_median = median_footfall

    return prepared_data
