from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import export_text, plot_tree

from src.dashboard_utils import (
    build_input_summary,
    classification_forest_vote_summary,
    classification_forest_vote_probability_vector,
    classification_tree_insights,
    enforce_monotonic_increasing,
    feature_contribution_proxy,
    feature_importance_dataframe,
    format_inr_lakh,
    get_forest_max_depth,
    get_split_info,
    interpolate_curve_value,
    monotonic_footfall_adjustment,
    regression_tree_insights,
    to_dense_array,
)
from src.data_preprocessing import (
    FEATURE_COLUMNS,
    add_engineered_features,
    map_location_to_category,
)
from src.decision_agent import DecisionAgent
from src.evaluate import evaluate_classification, evaluate_regression
from src.financial_agent import FinancialAgent
from src.ramda_agent import RAMDAAgent
from src.risk_agent import RiskAgent
from src.simulation_agent import MonteCarloSimulator
from src.strategy_agent import StrategyAgent
from src.utils import load_model_artifact

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "datasets" / "final_business_dataset.csv"
INDIAN_DATA_PATH = ROOT_DIR / "datasets" / "indian_restaurants.csv"
ENHANCED_DATA_PATH = ROOT_DIR / "datasets" / "enhanced_zomato_dataset_clean.csv"
REVENUE_MODEL_PATH = ROOT_DIR / "models" / "revenue_model.pkl"
SUCCESS_MODEL_PATH = ROOT_DIR / "models" / "success_model.pkl"
PROCESSED_REGRESSION_PATH = ROOT_DIR / "outputs" / "processed_regression.npz"
PROCESSED_CLASSIFICATION_PATH = ROOT_DIR / "outputs" / "processed_classification.npz"
SENSITIVITY_ANALYSIS_PATH = ROOT_DIR / "outputs" / "sensitivity_analysis.png"

NAV_ITEMS = ["Dashboard", "Analytics"]


@st.cache_data
def load_reference_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def _normalize_city_label(value: str) -> str:
    cleaned = " ".join(str(value).strip().split())
    return cleaned.title() if cleaned else ""


@st.cache_data
def load_city_options() -> List[str]:
    city_options = {
        "Bangalore",
        "Mumbai",
        "Delhi",
        "Manipal",
        "Mysore",
        "Hyderabad",
        "Chennai",
        "Pune",
        "Kolkata",
    }

    dataset_specs = [
        (ENHANCED_DATA_PATH, "City"),
        (INDIAN_DATA_PATH, "location"),
    ]

    for dataset_path, column_name in dataset_specs:
        if not dataset_path.exists():
            continue

        try:
            city_df = pd.read_csv(dataset_path, usecols=[column_name])
        except ValueError:
            continue

        values = city_df[column_name].dropna().astype(str)
        normalized_values = {_normalize_city_label(value) for value in values}
        city_options.update({value for value in normalized_values if value})

    return sorted(city_options)


@st.cache_data
def load_cuisine_options() -> List[str]:
    reference_df = load_reference_data()
    cuisine_values = (
        reference_df["Cuisine"].dropna().astype(str).str.strip().replace("", np.nan).dropna()
    )

    common_cuisines = {
        "Indian",
        "Chinese",
        "Italian",
        "South Indian",
        "North Indian",
        "Fast Food",
    }
    cuisine_options = set(cuisine_values.tolist()) | common_cuisines
    return sorted(cuisine_options)


@st.cache_resource
def load_model_artifacts() -> Tuple[Dict, Dict]:
    return load_model_artifact(REVENUE_MODEL_PATH), load_model_artifact(SUCCESS_MODEL_PATH)


@st.cache_data
def load_processed_arrays(processed_path: str) -> Dict[str, np.ndarray] | None:
    path = Path(processed_path)
    if not path.exists():
        return None

    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def validate_transformed_feature_count(model, transformed: np.ndarray, model_name: str) -> None:
    """Guardrail for encoded feature dimensionality checks."""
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


def get_success_probability(model, transformed_features: np.ndarray) -> float:
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(transformed_features)[0, 1])

    decision_score = float(model.decision_function(transformed_features)[0])
    return float(1.0 / (1.0 + np.exp(-decision_score)))


def get_success_probability_vector(model, transformed_features: np.ndarray) -> np.ndarray:
    if hasattr(model, "estimators_"):
        return classification_forest_vote_probability_vector(model, transformed_features)

    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(transformed_features)[:, 1], dtype=float)

    decision_scores = np.asarray(model.decision_function(transformed_features), dtype=float)
    return 1.0 / (1.0 + np.exp(-decision_scores))


def get_vote_summary(model, transformed_features: np.ndarray) -> Dict[str, float]:
    if hasattr(model, "estimators_"):
        return classification_forest_vote_summary(model, transformed_features)

    probability = get_success_probability(model, transformed_features)
    return {
        "total_trees": 0,
        "success_votes": float(probability),
        "failure_votes": float(1.0 - probability),
        "success_probability": float(probability),
    }


def build_input_row(
    *,
    seating_capacity: int,
    average_meal_price: float,
    expected_footfall: int,
    city: str,
    cuisine: str,
    competition: str = "Medium",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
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
    input_df: pd.DataFrame,
    artifact: Dict,
    *,
    model_name: str,
) -> Tuple[pd.DataFrame, bool, List[str], List[str]]:
    """Align inference input to training feature order stored in model artifact."""
    trained_feature_order = list(artifact.get("feature_columns", FEATURE_COLUMNS))
    inference_feature_order = input_df.columns.tolist()

    missing_features = [name for name in trained_feature_order if name not in input_df.columns]
    if missing_features:
        missing_text = ", ".join(missing_features)
        raise ValueError(f"{model_name} inference input is missing features: {missing_text}")

    aligned_input_df = input_df.reindex(columns=trained_feature_order)
    order_matches = inference_feature_order == trained_feature_order
    return aligned_input_df, order_matches, trained_feature_order, inference_feature_order


def build_encoded_input_debug_df(
    transformed_row: np.ndarray,
    feature_names: List[str],
) -> pd.DataFrame:
    """Build dataframe view of encoded input vector for debugging."""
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


def generate_footfall_sensitivity_df(
    *,
    seating_capacity: int,
    average_meal_price: float,
    city: str,
    cuisine: str,
    selected_footfall: int,
    competition: str,
    revenue_artifact: Dict,
    success_artifact: Dict,
) -> pd.DataFrame:
    """Evaluate model response across a fixed footfall range for one scenario."""
    location_category = map_location_to_category(city)

    footfall_grid = np.arange(20, 201, 10, dtype=int)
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

    revenue_input_df = base_df.reindex(columns=list(revenue_artifact.get("feature_columns", FEATURE_COLUMNS)))
    success_input_df = base_df.reindex(columns=list(success_artifact.get("feature_columns", FEATURE_COLUMNS)))

    revenue_transformed = to_dense_array(revenue_artifact["preprocessor"].transform(revenue_input_df))
    success_transformed = to_dense_array(success_artifact["preprocessor"].transform(success_input_df))

    revenue_raw = np.asarray(revenue_artifact["model"].predict(revenue_transformed), dtype=float)
    success_vote_raw = get_success_probability_vector(success_artifact["model"], success_transformed)

    revenue_smoothed = monotonic_footfall_adjustment(
        footfall_grid,
        revenue_raw,
        anchor_footfall=100.0,
        elasticity=0.9,
        trend_weight=0.75,
    )
    success_smoothed = monotonic_footfall_adjustment(
        footfall_grid,
        success_vote_raw,
        anchor_footfall=100.0,
        elasticity=1.0,
        trend_weight=0.05,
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


def save_sensitivity_plot(sensitivity_df: pd.DataFrame, output_path: Path) -> None:
    """Persist footfall sensitivity trends to outputs/sensitivity_analysis.png."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(
        sensitivity_df["Footfall_per_Day"],
        sensitivity_df["Revenue (Raw)"],
        marker="o",
        color="#1f7a8c",
        label="Revenue Raw",
    )
    axes[0].plot(
        sensitivity_df["Footfall_per_Day"],
        sensitivity_df["Revenue (Smoothed)"],
        marker="o",
        color="#0b4f6c",
        linestyle="--",
        label="Revenue Smoothed",
    )
    axes[0].set_ylabel("Predicted Revenue (Rs Lakh / month)")
    axes[0].set_title("Footfall vs Revenue")
    axes[0].grid(alpha=0.2)
    axes[0].legend()

    axes[1].plot(
        sensitivity_df["Footfall_per_Day"],
        sensitivity_df["Success Probability (Raw)"] * 100,
        marker="o",
        color="#2f6f48",
        label="Success Probability Raw",
    )
    axes[1].plot(
        sensitivity_df["Footfall_per_Day"],
        sensitivity_df["Success Probability (Smoothed)"] * 100,
        marker="o",
        color="#1d4d2c",
        linestyle="--",
        label="Success Probability Smoothed",
    )
    axes[1].set_xlabel("Footfall per Day")
    axes[1].set_ylabel("Success Probability (%)")
    axes[1].set_title("Footfall vs Success Probability")
    axes[1].grid(alpha=0.2)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(figure)


def apply_dashboard_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        @import url('https://fonts.googleapis.com/icon?family=Material+Icons+Outlined');

        :root {
            --bg: #f5f7fb;
            --card: #ffffff;
            --muted: #6b7280;
            --text: #0f172a;
            --accent: #2f6fe4;
            --accent-soft: #e7f0ff;
            --positive: #16a34a;
            --negative: #dc2626;
            --warning: #f59e0b;
            --border: #e5e7eb;
            --shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', 'Segoe UI', sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 10% 0%, #f3f7ff 0%, #f5f7fb 45%, #ffffff 100%);
            color: var(--text);
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.4rem;
        }

        .top-nav {
            position: sticky;
            top: 0;
            z-index: 999;
            display: grid;
            grid-template-columns: 1.3fr 4fr 1fr;
            align-items: center;
            gap: 1rem;
            padding: 0.9rem 1.6rem;
            background: rgba(255, 255, 255, 0.9);
            border: 1px solid rgba(229, 231, 235, 0.7);
            border-radius: 14px;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
            backdrop-filter: blur(10px);
        }

        .nav-logo {
            font-weight: 700;
            font-size: 1.05rem;
            color: var(--text);
            letter-spacing: 0.02em;
        }

        .nav-profile {
            display: flex;
            justify-content: flex-end;
            color: var(--muted);
        }

        .material-icons-outlined {
            font-size: 22px;
            vertical-align: middle;
        }

        .page-header {
            margin-top: 1.2rem;
            margin-bottom: 1.6rem;
        }

        .page-title {
            font-size: 1.6rem;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }

        .page-subtitle {
            color: var(--muted);
            font-size: 0.95rem;
        }

        .section-title {
            font-size: 1.15rem;
            font-weight: 700;
            margin: 1.8rem 0 0.8rem;
        }

        .section-subtitle {
            color: var(--muted);
            margin-bottom: 0.6rem;
        }

        .card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
        }

        .kpi-card {
            position: relative;
            overflow: hidden;
        }

        .kpi-card.decision-card {
            border: 1px solid rgba(47, 111, 228, 0.4);
            background: linear-gradient(180deg, #ffffff 0%, #f1f6ff 100%);
            box-shadow: 0 10px 20px rgba(47, 111, 228, 0.15);
        }

        .kpi-header {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            color: var(--muted);
            font-size: 0.85rem;
            font-weight: 600;
        }

        .kpi-icon {
            color: var(--accent);
            background: var(--accent-soft);
            border-radius: 10px;
            padding: 0.25rem;
            font-size: 18px;
        }

        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            margin-top: 0.4rem;
        }

        .kpi-subtext {
            color: var(--muted);
            font-size: 0.8rem;
            margin-top: 0.35rem;
        }

        .status-positive {
            color: var(--positive);
        }

        .status-negative {
            color: var(--negative);
        }

        .badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.25rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: #f3f4f6;
            color: var(--muted);
        }

        .badge.green {
            background: #dcfce7;
            color: #15803d;
        }

        .badge.red {
            background: #fee2e2;
            color: #b91c1c;
        }

        .badge.yellow {
            background: #fef3c7;
            color: #92400e;
        }

        .strategy-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 1rem;
        }

        .strategy-title {
            font-weight: 700;
            margin-bottom: 0.35rem;
        }

        .strategy-body {
            color: var(--text);
            font-size: 0.92rem;
            line-height: 1.4;
        }

        .strategy-metrics {
            margin-top: 0.65rem;
            color: var(--muted);
            font-size: 0.8rem;
        }

        .insight-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            background: #eef2ff;
            color: #1e3a8a;
        }

        .summary-card {
            display: flex;
            flex-direction: column;
            gap: 0.75rem;
        }

        .action-tag {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.3rem 0.7rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }

        .action-tag.scale {
            background: #dcfce7;
            color: #166534;
        }

        .action-tag.optimize {
            background: #e0f2fe;
            color: #0369a1;
        }

        .action-tag.reevaluate {
            background: #fee2e2;
            color: #991b1b;
        }

        .metric-card {
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 14px 16px;
            background: var(--card);
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
            min-height: 110px;
            margin-bottom: 10px;
        }
        .metric-card-title {
            color: var(--muted);
            font-size: 0.85rem;
            margin-bottom: 6px;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 0.35rem;
        }
        .metric-card-value {
            color: var(--text);
            font-size: 1.5rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .metric-card-subtitle {
            color: var(--muted);
            font-size: 0.8rem;
            margin-top: 6px;
        }

        .top-nav [data-testid="stRadio"] > label {
            display: none;
        }

        .top-nav [data-testid="stRadio"] div[role="radiogroup"] {
            display: flex;
            justify-content: center;
            gap: 0.35rem;
            background: #f1f5f9;
            border: 1px solid var(--border);
            border-radius: 999px;
            padding: 0.25rem 0.35rem;
        }

        .top-nav [data-testid="stRadio"] div[role="radiogroup"] label {
            margin: 0;
        }

        .top-nav [data-testid="stRadio"] div[role="radiogroup"] label div {
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-weight: 600;
            color: var(--muted);
            border: 1px solid transparent;
        }

        .top-nav [data-testid="stRadio"] div[role="radiogroup"] label input {
            display: none;
        }

        .top-nav [data-testid="stRadio"] div[role="radiogroup"] label input:checked + div {
            background: var(--accent-soft);
            color: #1e3a8a;
            border-color: #bfdbfe;
        }

        .stButton > button,
        .stFormSubmitButton > button {
            background: var(--accent);
            color: #ffffff;
            border: 1px solid #1d4ed8;
            border-radius: 10px;
            padding: 0.55rem 1.1rem;
            font-weight: 600;
            box-shadow: 0 8px 16px rgba(47, 111, 228, 0.2);
        }

        .stButton > button:hover,
        .stFormSubmitButton > button:hover {
            background: #1d4ed8;
            border-color: #1e40af;
        }

        .stButton > button:disabled,
        .stFormSubmitButton > button:disabled {
            background: #cbd5f5;
            border-color: #cbd5f5;
            color: #f8fafc;
            box-shadow: none;
        }

        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] span,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] strong,
        [data-testid="stMarkdownContainer"] em,
        [data-testid="stWidgetLabel"] > div,
        [data-testid="stWidgetLabel"] span,
        label {
            color: var(--text);
        }

        .stTextInput input,
        .stNumberInput input,
        .stTextArea textarea,
        [data-baseweb="select"] > div,
        [data-baseweb="select"] span {
            color: var(--text);
            background-color: #ffffff;
        }

        [data-testid="stDataFrame"] *,
        [data-testid="stTable"] * {
            color: var(--text);
        }

        [data-testid="stTabs"] button {
            color: #1f2937;
        }

        [data-testid="stTabs"] button[aria-selected="true"] {
            color: #1e3a8a;
        }

        div[data-testid="stVegaLiteChart"] > div {
            background: var(--card);
            border-radius: 12px;
            border: 1px solid var(--border);
            padding: 0.75rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
        }

        div[data-testid="stDataFrame"] > div {
            border-radius: 12px;
            border: 1px solid var(--border);
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        }

        @keyframes fadeUp {
            0% { opacity: 0; transform: translateY(8px); }
            100% { opacity: 1; transform: translateY(0); }
        }

        .fade-up {
            animation: fadeUp 0.6s ease both;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(title: str, value: str, subtitle: str = "", icon: str | None = None) -> None:
    icon_html = (
        f"<span class=\"material-icons-outlined\">{icon}</span>" if icon else ""
    )
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-card-title">{icon_html}{title}</div>
            <div class="metric-card-value">{value}</div>
            <div class="metric-card-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_revenue_lakh(value_lakh: float) -> str:
    """Format monthly revenue in lakh units."""
    return f"Rs {value_lakh:,.2f}L"


def format_revenue_rupees_monthly(value_lakh: float) -> str:
    """Show approximate monthly revenue in rupees for readability."""
    return f"Approx monthly: Rs {value_lakh * 100000:,.0f}"


def format_inr(value: float) -> str:
    """Format INR values with separators."""
    return f"Rs {value:,.0f}"


def assess_risk_level(std_dev: float, baseline: float) -> Tuple[str, float]:
    """Classify risk level based on standard deviation as a share of baseline."""
    safe_baseline = max(float(baseline), 1.0)
    ratio = float(std_dev) / safe_baseline
    if ratio <= 0.10:
        return "Low", ratio
    if ratio <= 0.20:
        return "Medium", ratio
    return "High", ratio


def render_top_navbar() -> str:
    if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV_ITEMS:
        st.session_state["active_page"] = NAV_ITEMS[0]

    st.markdown("<div class=\"top-nav fade-up\">", unsafe_allow_html=True)
    nav_cols = st.columns([1.4, 3.2, 0.6])
    with nav_cols[0]:
        st.markdown("<div class=\"nav-logo\">RAMDA Decision Intelligence</div>", unsafe_allow_html=True)
    with nav_cols[1]:
        active_page = st.radio(
            "Navigation",
            NAV_ITEMS,
            index=NAV_ITEMS.index(st.session_state["active_page"]),
            horizontal=True,
            key="active_page",
            label_visibility="collapsed",
        )
    with nav_cols[2]:
        st.markdown(
            "<div class=\"nav-profile\"><span class=\"material-icons-outlined\">account_circle</span></div>",
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)
    return active_page


def init_scenario_state(
    reference_df: pd.DataFrame,
    city_options: List[str],
    cuisine_options: List[str],
) -> None:
    capacity_default = int(reference_df["Capacity"].median())
    spend_default = float(reference_df["Avg_Spend"].median())
    footfall_default = int(round(float(reference_df["Footfall_per_Day"].median())))
    state_defaults = {
        "seating_capacity": capacity_default,
        "average_meal_price": spend_default,
        "expected_footfall": footfall_default,
        "competition": "Medium",
        "city": city_options[0] if city_options else "",
        "cuisine": cuisine_options[0] if cuisine_options else "",
        "investment": 1_000_000.0,
    }
    for key, value in state_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if city_options and st.session_state["city"] not in city_options:
        st.session_state["city"] = city_options[0]
    if cuisine_options and st.session_state["cuisine"] not in cuisine_options:
        st.session_state["cuisine"] = cuisine_options[0]


def build_scenario_from_state() -> Dict[str, float | int | str]:
    return {
        "seating_capacity": int(st.session_state["seating_capacity"]),
        "average_meal_price": float(st.session_state["average_meal_price"]),
        "expected_footfall": int(st.session_state["expected_footfall"]),
        "competition": str(st.session_state["competition"]),
        "city": str(st.session_state["city"]),
        "cuisine": str(st.session_state["cuisine"]),
        "investment": float(st.session_state["investment"]),
    }


def render_scenario_form(
    reference_df: pd.DataFrame,
    city_options: List[str],
    cuisine_options: List[str],
) -> None:
    capacity_min = int(reference_df["Capacity"].min())
    capacity_max = int(reference_df["Capacity"].max())
    spend_min = float(reference_df["Avg_Spend"].min())
    spend_max = float(reference_df["Avg_Spend"].max())
    footfall_min = int(reference_df["Footfall_per_Day"].min())
    footfall_max = int(reference_df["Footfall_per_Day"].max())

    with st.form("scenario_form"):
        st.markdown("<div class=\"section-title\">Input Panel</div>", unsafe_allow_html=True)
        row_one = st.columns(3)
        with row_one[0]:
            st.number_input(
                "Capacity",
                min_value=capacity_min,
                max_value=capacity_max,
                step=1,
                key="seating_capacity",
            )
        with row_one[1]:
            st.number_input(
                "Average Spend",
                min_value=spend_min,
                max_value=spend_max,
                step=5.0,
                key="average_meal_price",
            )
        with row_one[2]:
            st.number_input(
                "Footfall",
                min_value=footfall_min,
                max_value=footfall_max,
                step=5,
                key="expected_footfall",
            )

        row_two = st.columns(3)
        with row_two[0]:
            st.selectbox(
                "Competition",
                options=["Low", "Medium", "High"],
                index=["Low", "Medium", "High"].index(st.session_state["competition"]),
                key="competition",
            )
        with row_two[1]:
            st.selectbox(
                "Location",
                options=city_options,
                index=city_options.index(st.session_state["city"]) if city_options else 0,
                key="city",
            )
        with row_two[2]:
            st.selectbox(
                "Cuisine",
                options=cuisine_options,
                index=cuisine_options.index(st.session_state["cuisine"]) if cuisine_options else 0,
                key="cuisine",
            )

        with st.expander("Financial Assumptions", expanded=False):
            st.number_input(
                "Investment (₹)",
                min_value=100000.0,
                step=50000.0,
                key="investment",
            )

        submitted = st.form_submit_button("Run Analysis")
    if submitted:
        st.success("Analysis refreshed with the latest inputs.")


def render_kpi_grid(cards: List[Dict[str, str]]) -> None:
    card_html = "".join(
        [
            (
                f"<div class=\"card kpi-card {card.get('card_class', '')} fade-up\">"
                f"<div class=\"kpi-header\">"
                f"<span class=\"material-icons-outlined kpi-icon\">{card['icon']}</span>"
                f"<span>{card['label']}</span>"
                f"</div>"
                f"<div class=\"kpi-value {card.get('value_class', '')}\">{card['value']}</div>"
                f"<div class=\"kpi-subtext\">{card['subtext']}</div>"
                f"</div>"
            )
            for card in cards
        ]
    )
    st.markdown(f"<div class=\"kpi-grid\">{card_html}</div>", unsafe_allow_html=True)


def render_strategy_cards(strategy_result: Dict[str, str], metrics_line: str) -> None:
    strategies = [
        ("Pricing Strategy", "pricing_strategy"),
        ("Branding Strategy", "branding_strategy"),
        ("Promotional Strategy", "promotional_strategy"),
        ("Differentiation Strategy", "differentiation_strategy"),
        ("Expansion Strategy", "expansion_strategy"),
    ]
    card_html = "".join(
        [
            (
                "<div class=\"card fade-up\">"
                f"<div class=\"strategy-title\">{title}</div>"
                f"<div class=\"strategy-body\">{strategy_result[key]}</div>"
                f"<div class=\"strategy-metrics\">{metrics_line}</div>"
                "</div>"
            )
            for title, key in strategies
        ]
    )
    st.markdown(f"<div class=\"strategy-grid\">{card_html}</div>", unsafe_allow_html=True)


def render_executive_dashboard(
    *,
    scenario: Dict[str, float | int | str],
    reference_df: pd.DataFrame,
    city_options: List[str],
    cuisine_options: List[str],
    predicted_revenue_in_inr: float,
    expected_profit: float,
    total_cost: float,
    roi_value: float,
    success_probability: float,
    profit_probability: float,
    risk_result: Dict[str, float | str],
    decision_score: float,
    ramda_result: Dict[str, float | str],
    strategy_result: Dict[str, str],
) -> None:
    decision_label = str(ramda_result["decision"])
    decision_class = "status-positive" if decision_label == "INVEST" else "status-negative"
    risk_score = float(risk_result["risk_score"])
    risk_level = str(risk_result["risk_level"])

    st.markdown(
        """
        <div class="page-header fade-up">
            <div class="page-title">AI-Driven Entrepreneurial Decision Support</div>
            <div class="page-subtitle">Business-grade insights from prediction, simulation, and RAMDA scoring.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_scenario_form(reference_df, city_options, cuisine_options)

    summary_cards = [
        {
            "icon": "trending_up",
            "label": "Predicted Revenue",
            "value": f"₹{predicted_revenue_in_inr:,.0f}",
            "subtext": "Based on simulation",
        },
        {
            "icon": "savings",
            "label": "Expected Profit",
            "value": f"₹{expected_profit:,.0f}",
            "subtext": "Mean monthly profit",
        },
        {
            "icon": "percent",
            "label": "ROI",
            "value": f"{roi_value:.2f}%",
            "subtext": "Return on investment",
        },
        {
            "icon": "shield",
            "label": "Risk Score",
            "value": f"{risk_score:.2f}",
            "subtext": risk_level,
        },
        {
            "icon": "gavel",
            "label": "Final Decision",
            "value": decision_label,
            "subtext": f"RAMDA {float(ramda_result['ramda_score']):.2f} · {ramda_result['confidence']}",
            "value_class": decision_class,
            "card_class": "decision-card",
        },
    ]
    render_kpi_grid(summary_cards)

    st.markdown("<div class=\"section-title\">Visual Analytics</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class=\"section-subtitle\">Revenue and risk trends with transparent breakdowns.</div>",
        unsafe_allow_html=True,
    )

    months = np.arange(1, 13)
    revenue_series = predicted_revenue_in_inr * (1 + 0.018 * (months - 1))
    cost_series = total_cost * (1 + 0.012 * (months - 1))
    trend_df = pd.DataFrame(
        {
            "Month": months,
            "Revenue": revenue_series,
            "Cost": cost_series,
        }
    )
    trend_long = trend_df.melt("Month", var_name="Metric", value_name="Amount")

    revenue_chart = (
        alt.Chart(trend_long)
        .mark_line(point=True)
        .encode(
            x=alt.X("Month:O", title="Month"),
            y=alt.Y("Amount:Q", title="Amount (₹)", axis=alt.Axis(format="~s")),
            color=alt.Color("Metric:N", scale=alt.Scale(range=["#2f6fe4", "#f59e0b"])),
            tooltip=["Month", "Metric", alt.Tooltip("Amount:Q", format=",.0f")],
        )
        .properties(height=260)
    )

    risk_df = pd.DataFrame(
        {
            "Category": ["Financial", "Market", "Operational"],
            "Score": [
                float(risk_result["financial_risk"]),
                float(risk_result["market_risk"]),
                float(risk_result["operational_risk"]),
            ],
        }
    )
    risk_chart = (
        alt.Chart(risk_df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("Category:N", title=""),
            y=alt.Y("Score:Q", title="Risk Score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Category:N", scale=alt.Scale(range=["#ef4444", "#f59e0b", "#3b82f6"])),
            tooltip=["Category", alt.Tooltip("Score:Q", format=".2f")],
        )
        .properties(height=260)
    )

    chart_cols = st.columns([2, 1])
    with chart_cols[0]:
        st.altair_chart(revenue_chart, use_container_width=True)
    with chart_cols[1]:
        st.altair_chart(risk_chart, use_container_width=True)

    st.markdown("<div class=\"section-title\">Decision & Risk Panel</div>", unsafe_allow_html=True)
    panel_cols = st.columns(3)
    with panel_cols[0]:
        st.markdown(
            f"""
            <div class="card fade-up">
                <div class="strategy-title">Decision Score</div>
                <div class="kpi-value">{decision_score:.2f}</div>
                <div class="badge {'green' if decision_score >= 0.7 else 'yellow' if decision_score >= 0.5 else 'red'}">
                    {decision_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with panel_cols[1]:
        risk_badge = "green" if risk_score <= 0.4 else "yellow" if risk_score <= 0.65 else "red"
        st.markdown(
            f"""
            <div class="card fade-up">
                <div class="strategy-title">Risk Level</div>
                <div class="kpi-value">{risk_level}</div>
                <div class="badge {risk_badge}">{risk_score:.2f} score</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with panel_cols[2]:
        st.markdown(
            f"""
            <div class="card fade-up">
                <div class="strategy-title">Success Probability</div>
                <div class="kpi-value">{success_probability * 100:.1f}%</div>
                <div class="badge yellow">Simulation-based</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div class=\"section-subtitle\">Risk and profit confidence</div>", unsafe_allow_html=True)
    progress_cols = st.columns(2)
    with progress_cols[0]:
        st.markdown("Risk Score")
        st.progress(min(max(risk_score, 0.0), 1.0))
    with progress_cols[1]:
        st.markdown("Profit Probability")
        st.progress(min(max(profit_probability, 0.0), 1.0))

    st.markdown("<div class=\"section-title\">Strategy Recommendations</div>", unsafe_allow_html=True)
    metrics_line = (
        f"ROI {roi_value:.1f}% · Risk {risk_score:.2f} · Success {success_probability:.2f}"
    )
    render_strategy_cards(strategy_result, metrics_line)

    st.markdown("<div class=\"section-title\">Operational Insights</div>", unsafe_allow_html=True)
    utilization = float(scenario["expected_footfall"]) / max(float(scenario["seating_capacity"]), 1.0)
    if utilization < 0.5:
        utilization_label = "Low Utilization"
        utilization_text = "Boost demand with localized campaigns and tactical promotions."
        utilization_badge = "yellow"
    elif utilization > 0.85:
        utilization_label = "High Utilization"
        utilization_text = "Consider capacity expansion or process optimization."
        utilization_badge = "green"
    else:
        utilization_label = "Balanced Utilization"
        utilization_text = "Maintain operational tempo and protect service quality."
        utilization_badge = "green"

    st.markdown(
        f"""
        <div class="card fade-up">
            <div class="strategy-title">{utilization_label}</div>
            <div class="section-subtitle">{utilization_text}</div>
            <div class="badge {utilization_badge}">Utilization {utilization:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div class=\"section-title\">Formulas & Model Transparency</div>", unsafe_allow_html=True)
    with st.expander("View formulas used in the decision pipeline", expanded=False):
        st.markdown(
            """
            ROI = (Expected Profit / Total Cost) × 100  
            Risk Score = Weighted(Financial + Market + Operational Risk)  
            Profit Probability = Successful Simulations / Total Simulations  
            RAMDA Score = (Profit_norm × Success × Decision) / (1 + λ × Variance_norm)
            """
        )

    st.markdown("<div class=\"section-title\">Strategic Summary</div>", unsafe_allow_html=True)
    action_priority = strategy_result["action_priority"]
    if "Scale" in action_priority or "Expansion" in action_priority:
        tag_class = "scale"
    elif "Re-evaluate" in action_priority:
        tag_class = "reevaluate"
    else:
        tag_class = "optimize"

    st.markdown(
        f"""
        <div class="card summary-card fade-up">
            <div class="strategy-title">Strategic Summary</div>
            <div class="strategy-body">{strategy_result['strategic_summary']}</div>
            <div class="action-tag {tag_class}">Action Priority: {action_priority}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_analytics_page(
    *,
    user_inputs_df: pd.DataFrame,
    predicted_revenue: float,
    success_probability: float,
    predicted_revenue_in_inr: float,
    investment: float,
    competition: str,
    capacity: int,
    footfall: int,
    avg_spend: float,
    revenue_artifact: Dict,
    success_artifact: Dict,
) -> None:
    st.markdown(
        """
        <div class="page-header fade-up">
            <div class="page-title">Analytics Workspace</div>
            <div class="page-subtitle">Full working of each agent in the decision pipeline.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tabs = st.tabs(
        [
            "Prediction Agent",
            "Simulation Agent",
            "Financial Agent",
            "Decision Agent",
            "Risk Agent",
            "Strategy Agent",
            "RAMDA Agent",
        ]
    )
    with tabs[0]:
        st.subheader("Input Data Used")
        st.dataframe(user_inputs_df, hide_index=True, width="stretch")
        render_prediction_section(
            user_inputs_df,
            predicted_revenue,
            success_probability,
            predicted_revenue_in_inr,
            competition=competition,
            revenue_artifact=revenue_artifact,
            success_artifact=success_artifact,
        )
    with tabs[1]:
        st.subheader("Input Data Used")
        st.dataframe(user_inputs_df, hide_index=True, width="stretch")
        render_simulation_detail_section(
            user_inputs_df=user_inputs_df,
            predicted_revenue_in_inr=predicted_revenue_in_inr,
            success_probability=success_probability,
        )
    with tabs[2]:
        st.subheader("Input Data Used")
        st.dataframe(user_inputs_df, hide_index=True, width="stretch")
        render_financial_analysis_section(
            user_inputs_df=user_inputs_df,
            predicted_revenue_in_inr=predicted_revenue_in_inr,
            investment=investment,
            competition=competition,
        )
    with tabs[3]:
        st.subheader("Input Data Used")
        st.dataframe(user_inputs_df, hide_index=True, width="stretch")
        render_decision_analysis_section(
            predicted_revenue_in_inr=predicted_revenue_in_inr,
            success_probability=success_probability,
            competition=competition,
            investment=investment,
            capacity=capacity,
            footfall=footfall,
        )
    with tabs[4]:
        st.subheader("Input Data Used")
        st.dataframe(user_inputs_df, hide_index=True, width="stretch")
        render_risk_analysis_section(
            user_inputs_df=user_inputs_df,
            predicted_revenue_in_inr=predicted_revenue_in_inr,
            investment=investment,
            competition=competition,
            capacity=capacity,
            footfall=footfall,
        )
    with tabs[5]:
        st.subheader("Input Data Used")
        st.dataframe(user_inputs_df, hide_index=True, width="stretch")
        render_strategy_section(
            predicted_revenue_in_inr=predicted_revenue_in_inr,
            success_probability=success_probability,
            competition=competition,
            avg_spend=avg_spend,
            investment=investment,
            capacity=capacity,
            footfall=footfall,
        )
    with tabs[6]:
        st.subheader("Input Data Used")
        st.dataframe(user_inputs_df, hide_index=True, width="stretch")
        render_ramda_analysis_section(
            predicted_revenue_in_inr=predicted_revenue_in_inr,
            success_probability=success_probability,
            competition=competition,
            investment=investment,
            capacity=capacity,
            footfall=footfall,
        )


def compute_model_metrics(revenue_artifact: Dict, success_artifact: Dict) -> Tuple[Dict, Dict]:
    regression_metrics: Dict[str, float] = {}
    classification_metrics: Dict[str, float] = {}

    regression_arrays = load_processed_arrays(str(PROCESSED_REGRESSION_PATH))
    if regression_arrays is not None:
        reg_predictions = revenue_artifact["model"].predict(regression_arrays["X_test"])
        regression_metrics = evaluate_regression(regression_arrays["y_test"], reg_predictions)

    classification_arrays = load_processed_arrays(str(PROCESSED_CLASSIFICATION_PATH))
    if classification_arrays is not None:
        cls_predictions = success_artifact["model"].predict(classification_arrays["X_test"])
        classification_metrics = evaluate_classification(
            classification_arrays["y_test"], cls_predictions
        )

    return regression_metrics, classification_metrics


def render_prediction_section(
    user_inputs_df: pd.DataFrame,
    predicted_revenue: float,
    success_probability: float,
    predicted_revenue_in_inr: float,
    competition: str,
    revenue_artifact: Dict,
    success_artifact: Dict,
) -> None:
    st.title("Prediction Agent: Revenue and Success Forecast")
    st.caption(
        "Revenue is predicted in Rs lakh per month using models trained on final_business_dataset.csv."
    )

    st.subheader("User Inputs")
    st.dataframe(user_inputs_df, hide_index=True, width="stretch")

    st.subheader("Formulas Used")
    st.latex(r"Revenue_{pred} = f_{regression}(X)")
    st.latex(r"P_{success} = f_{classification}(X)")

    result_col1, result_col2 = st.columns(2)
    with result_col1:
        render_metric_card(
            "Predicted Revenue",
            format_revenue_lakh(predicted_revenue),
            subtitle=format_revenue_rupees_monthly(predicted_revenue),
        )
    with result_col2:
        render_metric_card("Success Probability", f"{success_probability * 100:.2f}%")

    verdict = "Likely Successful" if success_probability >= 0.5 else "Needs Attention"
    st.info(f"Model Verdict: {verdict}")

    simulator = MonteCarloSimulator(random_state=42)
    sim_result = simulator.simulate(predicted_revenue_in_inr, competition=competition)
    risk_label, _ = assess_risk_level(
        sim_result["std_dev"],
        predicted_revenue_in_inr,
    )

    st.subheader("Simulation Summary")
    st.markdown(
        "\n".join(
            [
                f"Expected Profit: {format_inr(sim_result['expected_profit'])}",
                f"Profit Probability: {sim_result['profit_probability'] * 100:.2f}%",
                (
                    f"Risk (Std Dev): {format_inr(sim_result['std_dev'])} "
                    f"({risk_label})"
                ),
            ]
        )
    )

    st.subheader("Random Forest Tree Viewer")
    st.caption("Select a tree to inspect its structure and node count.")

    model_choice = st.radio(
        "Select model",
        options=["Regression", "Classification"],
        horizontal=True,
        key="prediction_tree_model",
    )

    if model_choice == "Regression":
        selected_artifact = revenue_artifact
        class_names = None
    else:
        selected_artifact = success_artifact
        class_names = ["Failure", "Success"]

    selected_model = selected_artifact["model"]
    feature_names = list(selected_artifact.get("feature_names", []))
    if not feature_names:
        inferred_count = int(getattr(selected_model, "n_features_in_", 0))
        feature_names = [f"Feature {idx + 1}" for idx in range(inferred_count)]

    tree_count = len(getattr(selected_model, "estimators_", []))
    if tree_count == 0:
        st.info("Selected model does not expose individual trees for visualization.")
    else:
        tree_number = st.slider(
            "Tree number",
            min_value=1,
            max_value=tree_count,
            value=1,
            key="prediction_tree_number",
        )
        preview_depth = st.slider(
            "Preview depth",
            min_value=1,
            max_value=8,
            value=4,
            key="prediction_tree_depth",
        )

        selected_tree = selected_model.estimators_[tree_number - 1]
        node_count = int(selected_tree.tree_.node_count)
        leaf_count = int(selected_tree.tree_.n_leaves)
        max_depth = int(selected_tree.tree_.max_depth)

        stat_cols = st.columns(3)
        with stat_cols[0]:
            render_metric_card("Total Nodes", str(node_count))
        with stat_cols[1]:
            render_metric_card("Leaves", str(leaf_count))
        with stat_cols[2]:
            render_metric_card("Max Depth", str(max_depth))

        st.caption("Node count includes the root node and all internal/leaf nodes.")

        figure, axis = plt.subplots(figsize=(16, 8))
        plot_tree(
            selected_tree,
            feature_names=feature_names,
            class_names=class_names,
            filled=True,
            rounded=True,
            max_depth=preview_depth,
            impurity=False,
            fontsize=7,
            ax=axis,
        )
        axis.set_title(f"{model_choice} Tree {tree_number} (depth preview: {preview_depth})")
        st.pyplot(figure, width="stretch")
        plt.close(figure)

        rules_text = export_text(selected_tree, feature_names=feature_names, max_depth=8)
        st.code(rules_text, language="text")


def render_simulation_detail_section(
    *,
    user_inputs_df: pd.DataFrame,
    predicted_revenue_in_inr: float,
    success_probability: float,
) -> None:
    st.title("Detailed Simulation Analysis")
    st.caption("Monte Carlo simulation for revenue, cost, and profit uncertainty.")

    st.subheader("User Inputs")
    st.dataframe(user_inputs_df, hide_index=True, width="stretch")

    st.subheader("1) Inputs Used")
    cost_ratio = st.slider("Cost Ratio", min_value=0.6, max_value=0.8, value=0.7, step=0.01)
    num_simulations = st.slider(
        "Number of Simulations",
        min_value=500,
        max_value=5000,
        value=1000,
        step=100,
    )
    revenue_uncertainty = st.slider(
        "Revenue Uncertainty (Std Dev %)",
        min_value=0.05,
        max_value=0.2,
        value=0.1,
        step=0.01,
    )
    cost_uncertainty = st.slider(
        "Cost Uncertainty (Std Dev %)",
        min_value=0.05,
        max_value=0.2,
        value=0.1,
        step=0.01,
    )

    input_cols = st.columns(2)
    with input_cols[0]:
        render_metric_card("Predicted Revenue (μ_R)", f"₹{predicted_revenue_in_inr:,.0f}")
        render_metric_card("Cost Ratio", f"{cost_ratio:.2f}")
    with input_cols[1]:
        render_metric_card("Simulations", str(num_simulations))
        render_metric_card(
            "Uncertainty",
            f"Revenue {revenue_uncertainty * 100:.0f}% | Cost {cost_uncertainty * 100:.0f}%",
        )

    st.subheader("2) Distribution Model")
    mu_cost = cost_ratio * predicted_revenue_in_inr
    st.latex(r"Revenue_i \sim \mathcal{N}(\mu_R, \sigma_R)")
    st.latex(r"Cost_i \sim \mathcal{N}(\mu_C, \sigma_C)")
    st.latex(r"Profit_i = Revenue_i - Cost_i")
    st.latex(r"E(Profit) = \frac{1}{N} \sum_{i=1}^{N} Profit_i")
    st.latex(r"Var(Profit) = \frac{1}{N} \sum_{i=1}^{N} (Profit_i - E(Profit))^2")
    st.latex(r"\sigma_R = \alpha \cdot \mu_R")
    st.latex(r"\sigma_C = \beta \cdot \mu_C")

    st.markdown(
        f"μ_R = ₹{predicted_revenue_in_inr:,.0f}  \n"
        f"σ_R = {revenue_uncertainty * 100:.0f}% × μ_R  \n"
        f"μ_C = ₹{mu_cost:,.0f}  \n"
        f"σ_C = {cost_uncertainty * 100:.0f}% × μ_C"
    )

    st.subheader("3) Mathematical Formulation")
    st.markdown(
        "The simulation draws revenue and cost samples from the normal distributions above, then computes profit for each iteration."
    )
    st.latex(r"\mu_R = \text{Predicted Revenue}")
    st.latex(r"\mu_C = \text{Cost Ratio} \times \mu_R")

    simulator = MonteCarloSimulator(
        cost_ratio=cost_ratio,
        num_simulations=num_simulations,
        revenue_uncertainty=revenue_uncertainty,
        cost_uncertainty=cost_uncertainty,
        random_state=42,
    )
    sim_result = simulator.simulate(predicted_revenue_in_inr, return_distribution=True)
    profit_samples = sim_result.get("profit_distribution", np.array([]))
    revenue_samples = sim_result.get("revenue_distribution", np.array([]))
    cost_samples = sim_result.get("cost_distribution", np.array([]))

    st.subheader("4) Simulation Results")
    result_cols = st.columns(3)
    expected_profit = sim_result["expected_profit"]
    variance = sim_result["variance"]
    std_dev = sim_result["std_dev"]
    profit_probability = sim_result["profit_probability"]
    cv = float(std_dev / expected_profit) if expected_profit != 0 else float("nan")

    with result_cols[0]:
        render_metric_card("Expected Profit", f"₹{expected_profit:,.0f}")
        render_metric_card("Variance", f"₹{variance:,.0f}")
    with result_cols[1]:
        render_metric_card("Std Dev", f"₹{std_dev:,.0f}")
        render_metric_card("Risk Ratio (CV)", f"{cv:.2f}")
    with result_cols[2]:
        render_metric_card("Profit Probability", f"{profit_probability * 100:.2f}%")
        render_metric_card("Simulated Scenarios", str(num_simulations))

    st.subheader("5) Sample Simulation Runs")
    if revenue_samples.size and cost_samples.size and profit_samples.size:
        sample_df = pd.DataFrame(
            {
                "Iteration": range(1, min(6, len(profit_samples) + 1)),
                "Revenue": [f"₹{value:,.0f}" for value in revenue_samples[:5]],
                "Cost": [f"₹{value:,.0f}" for value in cost_samples[:5]],
                "Profit": [f"₹{value:,.0f}" for value in profit_samples[:5]],
            }
        )
        st.table(sample_df)
    else:
        st.info("Simulation distributions are unavailable for sample display.")

    st.subheader("6) Visualization")
    if profit_samples.size:
        fig = simulator.plot_profit_distribution(profit_samples)
        st.pyplot(fig, width="stretch")
    else:
        st.info("Profit distribution is unavailable for plotting.")

    st.subheader("7) Interpretation")
    if profit_probability > 0.8:
        profit_text = "High probability of profit — favorable business scenario."
    elif profit_probability > 0.5:
        profit_text = "Moderate probability — moderate risk."
    else:
        profit_text = "Low probability — high risk."

    volatility_ratio = float(std_dev / max(abs(expected_profit), 1.0))
    if volatility_ratio > 0.20:
        volatility_text = "High volatility → risky returns."
    elif volatility_ratio > 0.10:
        volatility_text = "Moderate volatility — pay attention to uncertainty."
    else:
        volatility_text = "Stable returns → safer outcome profile."

    st.markdown(
        "\n".join(
            [
                f"**Profit Probability:** {profit_text}",
                f"**Volatility:** {volatility_text}",
                f"**Expected Profit:** {format_inr(expected_profit)}",
                f"**Standard Deviation:** {format_inr(std_dev)}",
                f"**Risk Ratio:** {cv:.2f}",
            ]
        )
    )


def render_financial_analysis_section(
    *,
    user_inputs_df: pd.DataFrame,
    predicted_revenue_in_inr: float,
    investment: float,
    competition: str,
) -> None:
    st.title("Financial Analysis")
    st.caption("Cost structure, ROI, and payback derived from prediction and simulation outputs.")

    st.subheader("1) Inputs Used")
    simulator = MonteCarloSimulator(random_state=42)
    sim_result = simulator.simulate(predicted_revenue_in_inr, competition=competition)
    expected_profit = float(sim_result["expected_profit"])

    input_cols = st.columns(3)
    with input_cols[0]:
        render_metric_card("Predicted Revenue", f"₹{predicted_revenue_in_inr:,.0f}")
    with input_cols[1]:
        render_metric_card("Expected Profit", f"₹{expected_profit:,.0f}")
    with input_cols[2]:
        render_metric_card("Investment", f"₹{investment:,.0f}")

    st.subheader("2) Cost Structure")
    financial_agent = FinancialAgent()
    financial_result = financial_agent.evaluate(
        predicted_revenue=predicted_revenue_in_inr,
        expected_profit=expected_profit,
        investment=investment,
    )

    cost_cols = st.columns(3)
    with cost_cols[0]:
        render_metric_card("Total Cost", f"₹{financial_result['total_cost']:,.0f}")
    with cost_cols[1]:
        render_metric_card("Fixed Cost (40%)", f"₹{financial_result['fixed_cost']:,.0f}")
    with cost_cols[2]:
        render_metric_card("Variable Cost (60%)", f"₹{financial_result['variable_cost']:,.0f}")

    st.subheader("How Cost is Derived")
    total_cost = float(financial_result["total_cost"])
    fixed_cost = float(financial_result["fixed_cost"])
    variable_cost = float(financial_result["variable_cost"])
    st.markdown(
        "\n".join(
            [
                f"Revenue = ₹{predicted_revenue_in_inr:,.0f}",
                f"Expected Profit = ₹{expected_profit:,.0f}",
                (
                    f"Total Cost = ₹{predicted_revenue_in_inr:,.0f} - "
                    f"₹{expected_profit:,.0f} = ₹{total_cost:,.0f}"
                ),
                f"Fixed Cost = 40% × Total Cost = ₹{fixed_cost:,.0f}",
                f"Variable Cost = 60% × Total Cost = ₹{variable_cost:,.0f}",
            ]
        )
    )

    st.subheader("3) Formulas")
    st.latex(r"Profit = Revenue - TotalCost")
    st.latex(r"TotalCost = FixedCost + VariableCost")
    st.latex(r"ROI = \frac{Profit}{Investment} \times 100")
    st.latex(r"Payback = \frac{Investment}{Annual\ Profit}")

    st.subheader("ROI + Payback Breakdown")
    annual_profit = expected_profit * 12.0
    roi_value = float(financial_result["roi"])
    payback = float(financial_result["payback_period"])
    payback_step = f"{payback:.2f} years" if np.isfinite(payback) else "N/A"
    st.markdown(
        "\n".join(
            [
                (
                    f"Annual Profit = ₹{expected_profit:,.0f} × 12 = "
                    f"₹{annual_profit:,.0f}"
                ),
                (
                    f"ROI = (₹{expected_profit:,.0f} / "
                    f"₹{investment:,.0f}) × 100 = {roi_value:.2f}%"
                ),
                (
                    f"Payback = ₹{investment:,.0f} / ₹{annual_profit:,.0f} = "
                    f"{payback_step}"
                ),
                (
                    "ROI is calculated based on monthly profit, while Payback Period "
                    "is calculated using annual profit. Hence both values are consistent."
                ),
            ]
        )
    )

    st.subheader("4) Results")
    payback_text = f"{payback:.2f} years" if np.isfinite(payback) else "N/A"

    result_cols = st.columns(2)
    with result_cols[0]:
        render_metric_card("ROI", f"{roi_value:.2f}%")
        render_metric_card("Payback Period", payback_text)
    with result_cols[1]:
        render_metric_card("Total Cost", f"₹{financial_result['total_cost']:,.0f}")
        render_metric_card("Fixed Cost", f"₹{financial_result['fixed_cost']:,.0f}")
        render_metric_card("Variable Cost", f"₹{financial_result['variable_cost']:,.0f}")

    st.subheader("5) Interpretation")
    if roi_value > 20:
        roi_text = "High return investment."
    elif roi_value > 10:
        roi_text = "Moderate return."
    else:
        roi_text = "Low return."

    if np.isfinite(payback):
        if payback < 2:
            payback_text = "Fast recovery."
        elif payback < 5:
            payback_text = "Moderate recovery."
        else:
            payback_text = "Slow recovery."
    else:
        payback_text = "No payback expected (profit is non-positive)."

    st.markdown(
        "\n".join(
            [
                f"**ROI Insight:** {roi_text}",
                f"**Payback Insight:** {payback_text}",
            ]
        )
    )


def render_risk_analysis_section(
    *,
    user_inputs_df: pd.DataFrame,
    predicted_revenue_in_inr: float,
    investment: float,
    competition: str,
    capacity: int,
    footfall: int,
) -> None:
    st.title("Risk Analysis")
    st.caption("Risk decomposition using simulation output and operating context.")

    st.subheader("1) Inputs Used")
    simulator = MonteCarloSimulator(random_state=42)
    sim_result = simulator.simulate(predicted_revenue_in_inr, competition=competition)
    expected_profit = float(sim_result["expected_profit"])
    std_dev = float(sim_result["std_dev"])

    input_cols = st.columns(3)
    with input_cols[0]:
        render_metric_card("Std Dev", f"₹{std_dev:,.0f}")
    with input_cols[1]:
        render_metric_card("Expected Profit", f"₹{expected_profit:,.0f}")
    with input_cols[2]:
        render_metric_card("Competition", str(competition))

    st.markdown(
        f"**Capacity:** {capacity}  \n"
        f"**Footfall:** {footfall}"
    )

    st.subheader("2) Risk Formulas")
    st.latex(r"Financial\ Risk = \frac{\sigma}{Profit}")
    st.latex(r"Market\ Risk = f(Competition)")
    st.latex(r"Operational\ Risk = \frac{Footfall}{Capacity}")
    st.latex(r"Risk = w_1 F + w_2 M + w_3 O")

    financial_agent = FinancialAgent()
    financial_result = financial_agent.evaluate(
        predicted_revenue=predicted_revenue_in_inr,
        expected_profit=expected_profit,
        investment=investment,
    )

    risk_agent = RiskAgent()
    risk_result = risk_agent.assess(
        std_dev=std_dev,
        expected_profit=expected_profit,
        roi=float(financial_result["roi"]),
        competition=competition,
        capacity=capacity,
        footfall=footfall,
    )

    financial_risk = float(risk_result["financial_risk"])
    market_risk = float(risk_result["market_risk"])
    operational_risk = float(risk_result["operational_risk"])

    st.subheader("3) How Each Risk Component is Derived")
    utilization = float(footfall) / float(max(capacity, 1))
    if expected_profit <= 0:
        financial_step = "Expected Profit ≤ 0, so Financial Risk is capped at 1.00."
    else:
        financial_step = (
            f"Financial Risk = ₹{std_dev:,.0f} / ₹{expected_profit:,.0f} = "
            f"{financial_risk:.2f}"
        )

    st.markdown(
        "\n".join(
            [
                "**Financial Risk**: Measures uncertainty in profit.",
                financial_step,
                "Higher variance → higher financial uncertainty.",
                "",
                "**Market Risk**: Based on competition level.",
                "Low → 0.3 | Medium → 0.6 | High → 1.0",
                f"Competition = {competition} → Market Risk = {market_risk:.2f}",
                "",
                "**Operational Risk**: Based on capacity utilization.",
                f"Utilization = Footfall / Capacity = {footfall} / {capacity} = {utilization:.2f}",
                "If < 0.5 → 0.8 | If 0.5–0.8 → 0.5 | If > 0.8 → 0.3",
                f"Operational Risk = {operational_risk:.2f}",
            ]
        )
    )

    st.subheader("4) Risk Components")
    risk_cols = st.columns(3)

    with risk_cols[0]:
        st.write(f"Financial Risk: {financial_risk:.2f}")
        st.progress(min(max(financial_risk, 0.0), 1.0))
    with risk_cols[1]:
        st.write(f"Market Risk: {market_risk:.2f}")
        st.progress(min(max(market_risk, 0.0), 1.0))
    with risk_cols[2]:
        st.write(f"Operational Risk: {operational_risk:.2f}")
        st.progress(min(max(operational_risk, 0.0), 1.0))

    st.subheader("5) Final Risk Score")
    risk_score = float(risk_result["risk_score"])
    w1 = risk_agent.financial_weight
    w2 = risk_agent.market_weight
    w3 = risk_agent.operational_weight
    financial_term = w1 * financial_risk
    market_term = w2 * market_risk
    operational_term = w3 * operational_risk
    st.markdown(
        "\n".join(
            [
                f"w1 = {w1:.2f} | w2 = {w2:.2f} | w3 = {w3:.2f}",
                "Risk Score = (w1 × Financial) + (w2 × Market) + (w3 × Operational)",
                (
                    f"= ({w1:.2f} × {financial_risk:.2f}) + "
                    f"({w2:.2f} × {market_risk:.2f}) + "
                    f"({w3:.2f} × {operational_risk:.2f})"
                ),
                (
                    f"= {financial_term:.3f} + {market_term:.3f} + "
                    f"{operational_term:.3f} = {risk_score:.3f}"
                ),
                f"**Risk Score:** {risk_score:.2f}",
                f"**Risk Level:** {risk_result['risk_level']}",
            ]
        )
    )

    st.subheader("6) Interpretation")
    risk_level = str(risk_result["risk_level"])
    if risk_level == "Low Risk":
        risk_text = "Stable and safe business."
    elif risk_level == "Medium Risk":
        risk_text = "Moderate uncertainty."
    else:
        risk_text = "High uncertainty, caution advised."
    st.info(
        "\n".join(
            [
                f"Financial Risk → instability in earnings. {risk_text}",
                "Market Risk → external competition pressure.",
                "Operational Risk → internal efficiency driven by utilization.",
            ]
        )
    )

    st.subheader("7) Risk Contribution")
    contribution_values = np.array(
        [
            risk_agent.financial_weight * financial_risk,
            risk_agent.market_weight * market_risk,
            risk_agent.operational_weight * operational_risk,
        ],
        dtype=float,
    )
    total_contribution = float(contribution_values.sum())
    if total_contribution > 0:
        contribution_percentages = (contribution_values / total_contribution) * 100.0
        st.markdown(
            "\n".join(
                [
                    f"Financial = {contribution_percentages[0]:.0f}%",
                    f"Market = {contribution_percentages[1]:.0f}%",
                    f"Operational = {contribution_percentages[2]:.0f}%",
                ]
            )
        )
        fig, axis = plt.subplots(figsize=(6, 4))
        axis.pie(
            contribution_values,
            labels=["Financial", "Market", "Operational"],
            autopct="%1.1f%%",
            startangle=90,
        )
        axis.axis("equal")
        st.pyplot(fig, width="stretch")
    else:
        st.info("Risk contributions are unavailable for visualization.")


def render_decision_analysis_section(
    *,
    predicted_revenue_in_inr: float,
    success_probability: float,
    competition: str,
    investment: float,
    capacity: int,
    footfall: int,
) -> None:
    st.title("Decision Analysis (AHP + TOPSIS)")
    st.caption("Decision synthesis using normalized criteria, AHP weights, and TOPSIS.")

    simulator = MonteCarloSimulator(random_state=42)
    sim_result = simulator.simulate(predicted_revenue_in_inr, competition=competition)
    expected_profit = float(sim_result["expected_profit"])
    std_dev = float(sim_result["std_dev"])

    financial_agent = FinancialAgent()
    financial_result = financial_agent.evaluate(
        predicted_revenue=predicted_revenue_in_inr,
        expected_profit=expected_profit,
        investment=investment,
    )

    risk_agent = RiskAgent()
    risk_result = risk_agent.assess(
        std_dev=std_dev,
        expected_profit=expected_profit,
        roi=float(financial_result["roi"]),
        competition=competition,
        capacity=capacity,
        footfall=footfall,
    )
    risk_score = float(risk_result["risk_score"])

    st.subheader("1) Inputs Used from Previous Agents")
    st.markdown(
        "\n".join(
            [
                f"Expected Profit = ₹{expected_profit:,.0f}",
                f"Success Probability = {success_probability:.4f}",
                f"Competition = {competition}",
                f"Risk Score = {risk_score:.2f}",
                "These values are obtained from previous agents in the RAMDA pipeline.",
            ]
        )
    )

    st.subheader("2) Decision Criteria")
    st.markdown(
        "\n".join(
            [
                "Profitability → Expected Profit",
                "Demand → Success Probability",
                "Competition → Market condition",
                "Risk → Business uncertainty",
            ]
        )
    )

    st.subheader("3) Normalization of Criteria")
    st.latex(r"Profit_{norm} = \frac{Profit}{MaxProfit}")
    st.latex(r"Demand_{norm} = Success\ Probability")
    st.latex(r"Competition_{norm} = Mapping(Low=1,\ Medium=0.6,\ High=0.3)")
    st.latex(r"Risk_{norm} = 1 - RiskScore")

    decision_agent = DecisionAgent()
    decision_result = decision_agent.evaluate(
        expected_profit=expected_profit,
        success_probability=success_probability,
        competition=competition,
        risk_score=risk_score,
        max_profit=max(expected_profit, 1.0),
    )

    st.markdown(
        "\n".join(
            [
                f"Profit_norm = {decision_result['profit_norm']:.3f}",
                f"Demand_norm = {decision_result['demand_norm']:.3f}",
                f"Competition_norm = {decision_result['competition_norm']:.3f}",
                f"Risk_norm = {decision_result['risk_norm']:.3f}",
            ]
        )
    )

    st.subheader("4) AHP Weight Assignment")
    st.latex(r"W = [w_1, w_2, w_3, w_4]")
    st.latex(r"W = [0.35,\ 0.25,\ 0.20,\ 0.20]")
    st.markdown(
        "\n".join(
            [
                "Profitability → 35%",
                "Demand → 25%",
                "Competition → 20%",
                "Risk → 20%",
            ]
        )
    )

    st.subheader("5) TOPSIS Calculation")
    st.latex(r"A^+ = [1,1,1,1]")
    st.latex(r"A^- = [0,0,0,0]")
    st.markdown(
        "\n".join(
            [
                "A⁺ → Best possible scenario",
                "A⁻ → Worst possible scenario",
            ]
        )
    )
    st.latex(r"D^+ = \sqrt{\sum w_i (V_i - A^+_i)^2}")
    st.latex(r"D^- = \sqrt{\sum w_i (V_i - A^-_i)^2}")
    st.markdown(
        "\n".join(
            [
                f"D⁺ = {decision_result['D_plus']:.3f}",
                f"D⁻ = {decision_result['D_minus']:.3f}",
            ]
        )
    )

    st.subheader("6) Decision Score")
    st.latex(r"C = \frac{D^-}{D^+ + D^-}")
    st.markdown(f"Decision Score = {decision_result['decision_score']:.3f}")

    st.subheader("7) Final Recommendation")
    decision_score = float(decision_result["decision_score"])
    st.markdown(
        "\n".join(
            [
                f"Decision Score = {decision_score:.3f}",
                f"Recommendation = {decision_result['decision']}",
            ]
        )
    )

    if decision_score > 0.7:
        decision_text = "This business has strong potential and is highly recommended."
    elif decision_score > 0.5:
        decision_text = "This business has moderate potential."
    else:
        decision_text = "This business is not recommended due to low performance."
    st.info(decision_text)

    st.subheader("8) Criteria Contribution")
    weights = decision_result["weights"]
    contributions = np.array(
        [
            weights[0] * decision_result["profit_norm"],
            weights[1] * decision_result["demand_norm"],
            weights[2] * decision_result["competition_norm"],
            weights[3] * decision_result["risk_norm"],
        ],
        dtype=float,
    )
    if contributions.sum() > 0:
        contribution_df = pd.DataFrame(
            {
                "Contribution": contributions,
            },
            index=["Profit", "Demand", "Competition", "Risk"],
        )
        st.bar_chart(contribution_df, height=260)
    else:
        st.info("Contribution chart is unavailable for zero-valued criteria.")


def render_ramda_analysis_section(
    *,
    predicted_revenue_in_inr: float,
    success_probability: float,
    competition: str,
    investment: float,
    capacity: int,
    footfall: int,
) -> None:
    st.title("Investment Decision using RAMDA Algorithm")
    st.caption("Final investment decision using normalized profit, risk, and decision score.")

    simulator = MonteCarloSimulator(random_state=42)
    sim_result = simulator.simulate(predicted_revenue_in_inr, competition=competition)
    expected_profit = float(sim_result["expected_profit"])
    variance = float(sim_result["variance"])
    std_dev = float(sim_result["std_dev"])

    financial_agent = FinancialAgent()
    financial_result = financial_agent.evaluate(
        predicted_revenue=predicted_revenue_in_inr,
        expected_profit=expected_profit,
        investment=investment,
    )

    risk_agent = RiskAgent()
    risk_result = risk_agent.assess(
        std_dev=std_dev,
        expected_profit=expected_profit,
        roi=float(financial_result["roi"]),
        competition=competition,
        capacity=capacity,
        footfall=footfall,
    )

    decision_agent = DecisionAgent()
    decision_result = decision_agent.evaluate(
        expected_profit=expected_profit,
        success_probability=success_probability,
        competition=competition,
        risk_score=float(risk_result["risk_score"]),
        max_profit=max(expected_profit, 1.0),
    )

    ramda_agent = RAMDAAgent()
    ramda_result = ramda_agent.evaluate(
        expected_profit=expected_profit,
        success_probability=success_probability,
        decision_score=float(decision_result["decision_score"]),
        variance=variance,
        risk_score=float(risk_result["risk_score"]),
        roi=float(financial_result["roi"]),
    )

    st.subheader("1) Formula Display")
    st.latex(
        r"RAMDA = \frac{E_{norm} \cdot P_{success} \cdot C}{1 + \lambda \cdot Var_{norm}}"
    )
    st.markdown(
        "\n".join(
            [
                "E_norm = normalized expected profit",
                "P_success = success probability",
                "C = TOPSIS decision score",
                "Var_norm = normalized profit variance",
                "lambda = risk sensitivity factor",
            ]
        )
    )

    st.subheader("2) Input Source Table")
    input_table = pd.DataFrame(
        [
            {
                "Parameter": "Expected Profit",
                "Value": f"₹{expected_profit:,.0f}",
                "Source": "Monte Carlo Simulation",
            },
            {
                "Parameter": "Success Probability",
                "Value": f"{success_probability:.4f}",
                "Source": "Classification Model",
            },
            {
                "Parameter": "Decision Score (C)",
                "Value": f"{float(decision_result['decision_score']):.3f}",
                "Source": "TOPSIS",
            },
            {
                "Parameter": "Variance",
                "Value": f"₹{variance:,.0f}",
                "Source": "Monte Carlo Simulation",
            },
            {
                "Parameter": "lambda (Risk Factor)",
                "Value": f"{ramda_agent.risk_lambda:.2f}",
                "Source": "System Parameter",
            },
        ]
    )
    st.table(input_table)

    st.subheader("3) Normalized Values")
    st.markdown(
        "\n".join(
            [
                f"E_norm = {ramda_result['profit_norm']:.3f}",
                f"Var_norm = {ramda_result['normalized_variance']:.3f}",
            ]
        )
    )

    st.subheader("4) Step-by-Step Calculation")
    numerator = (
        float(ramda_result["profit_norm"])
        * float(success_probability)
        * float(decision_result["decision_score"])
    )
    denominator = 1.0 + ramda_agent.risk_lambda * float(ramda_result["normalized_variance"])
    st.markdown(
        "\n".join(
            [
                (
                    f"Numerator = {ramda_result['profit_norm']:.3f} × "
                    f"{success_probability:.4f} × "
                    f"{float(decision_result['decision_score']):.3f} = {numerator:.3f}"
                ),
                (
                    f"Denominator = 1 + {ramda_agent.risk_lambda:.2f} × "
                    f"{ramda_result['normalized_variance']:.3f} = {denominator:.3f}"
                ),
                f"RAMDA = {numerator:.3f} / {denominator:.3f}",
            ]
        )
    )

    st.subheader("5) Final Result")
    ramda_score = float(ramda_result["ramda_score"])
    st.markdown(f"**RAMDA Score:** {ramda_score:.3f}")
    st.markdown(f"**Confidence:** {ramda_result['confidence']}")
    if ramda_result["decision"] == "INVEST":
        st.success("Decision: INVEST")
    else:
        st.error("Decision: DO NOT INVEST")

    st.subheader("6) Interpretation")
    if ramda_score > 0.5:
        st.markdown("High RAMDA score indicates a strong business opportunity.")
    elif ramda_score > 0.25:
        st.markdown("Moderate RAMDA score indicates a mixed opportunity.")
    else:
        st.markdown("Low RAMDA score suggests a risky or weak business case.")

    st.subheader("Debug Outputs")
    st.markdown(
        "\n".join(
            [
                f"expected_profit = ₹{ramda_result['expected_profit']:,.0f}",
                f"profit_norm = {ramda_result['profit_norm']:.3f}",
                f"success_probability = {ramda_result['success_probability']:.4f}",
                f"decision_score = {ramda_result['decision_score']:.3f}",
                f"variance = ₹{ramda_result['variance']:,.0f}",
                f"normalized_variance = {ramda_result['normalized_variance']:.3f}",
                f"ramda_score = {ramda_result['ramda_score']:.3f}",
                f"lambda_used = {ramda_result['lambda_used']:.2f}",
            ]
        )
    )


def render_strategy_section(
    *,
    predicted_revenue_in_inr: float,
    success_probability: float,
    competition: str,
    avg_spend: float,
    investment: float,
    capacity: int,
    footfall: int,
) -> None:
    st.title("Strategic Recommendations")
    st.caption("Rule-based guidance derived from upstream agent outputs.")

    simulator = MonteCarloSimulator(random_state=42)
    sim_result = simulator.simulate(predicted_revenue_in_inr, competition=competition)
    expected_profit = float(sim_result["expected_profit"])
    std_dev = float(sim_result["std_dev"])

    financial_agent = FinancialAgent()
    financial_result = financial_agent.evaluate(
        predicted_revenue=predicted_revenue_in_inr,
        expected_profit=expected_profit,
        investment=investment,
    )

    risk_agent = RiskAgent()
    risk_result = risk_agent.assess(
        std_dev=std_dev,
        expected_profit=expected_profit,
        roi=float(financial_result["roi"]),
        competition=competition,
        capacity=capacity,
        footfall=footfall,
    )

    decision_agent = DecisionAgent()
    decision_result = decision_agent.evaluate(
        expected_profit=expected_profit,
        success_probability=success_probability,
        competition=competition,
        risk_score=float(risk_result["risk_score"]),
        max_profit=max(expected_profit, 1.0),
    )

    ramda_agent = RAMDAAgent()
    ramda_result = ramda_agent.evaluate(
        expected_profit=expected_profit,
        success_probability=success_probability,
        decision_score=float(decision_result["decision_score"]),
        variance=float(sim_result["variance"]),
        risk_score=float(risk_result["risk_score"]),
        roi=float(financial_result["roi"]),
    )

    strategy_agent = StrategyAgent()
    strategy = strategy_agent.generate_strategy(
        expected_profit=expected_profit,
        roi=float(financial_result["roi"]),
        risk_level=str(risk_result["risk_level"]),
        risk_score=float(risk_result["risk_score"]),
        final_decision=str(ramda_result["decision"]),
        competition=competition,
        avg_spend=avg_spend,
        success_probability=success_probability,
        capacity=capacity,
        footfall=footfall,
    )

    st.subheader("Formulas Used")
    st.latex(r"Strategy = g(ROI, Risk, Success, Competition, Decision)")

    st.markdown("These recommendations are derived from previous agents in the RAMDA pipeline.")

    st.subheader("Strategy Confidence")
    st.write(strategy["strategy_confidence"])

    st.subheader("Strategic Summary")
    st.write(strategy["strategic_summary"])

    st.subheader("Action Priority")
    st.write(strategy["action_priority"])

    st.subheader("Pricing Strategy")
    st.write(strategy["pricing_strategy"])
    st.caption(f"Reason: {strategy['pricing_reason']}")

    st.subheader("Branding Strategy")
    st.write(strategy["branding_strategy"])
    st.caption(f"Reason: {strategy['branding_reason']}")

    st.subheader("Promotional Strategy")
    st.write(strategy["promotional_strategy"])
    st.caption(f"Reason: {strategy['promotional_reason']}")

    st.subheader("Differentiation Strategy")
    st.write(strategy["differentiation_strategy"])
    st.caption(f"Reason: {strategy['differentiation_reason']}")

    st.subheader("Expansion Strategy")
    st.write(strategy["expansion_strategy"])
    st.caption(f"Reason: {strategy['expansion_reason']}")

    st.subheader("Operational Insight")
    st.write(strategy["operational_insight"])


def render_model_summary(revenue_artifact: Dict, success_artifact: Dict) -> None:
    reg_model = revenue_artifact["model"]
    cls_model = success_artifact["model"]

    reg_split = get_split_info(PROCESSED_REGRESSION_PATH)
    cls_split = get_split_info(PROCESSED_CLASSIFICATION_PATH)

    raw_feature_count = len(revenue_artifact.get("feature_columns", FEATURE_COLUMNS))
    transformed_feature_count = len(revenue_artifact.get("feature_names", []))

    summary_cols = st.columns(3)
    reg_tree_count = len(getattr(reg_model, "estimators_", []))
    cls_tree_count = len(getattr(cls_model, "estimators_", []))
    with summary_cols[0]:
        render_metric_card("Regressor Trees", str(reg_tree_count))
        render_metric_card("Regressor Max Depth", str(get_forest_max_depth(reg_model)))
    with summary_cols[1]:
        render_metric_card("Classifier Trees", str(cls_tree_count))
        render_metric_card("Classifier Max Depth", str(get_forest_max_depth(cls_model)))
    with summary_cols[2]:
        render_metric_card(
            "Features Used",
            str(raw_feature_count),
            subtitle=f"Transformed feature count: {transformed_feature_count}",
        )
        render_metric_card(
            "Train/Test Split",
            f"{reg_split['train_size']} / {reg_split['test_size']}",
            subtitle=(
                f"Regression test ratio: {reg_split['test_ratio'] * 100:.1f}% | "
                f"Classification: {cls_split['train_size']} / {cls_split['test_size']}"
            ),
        )


def render_dashboard_section(
    input_df: pd.DataFrame,
    user_inputs_df: pd.DataFrame,
    city: str,
    revenue_artifact: Dict,
    success_artifact: Dict,
    predicted_revenue: float,
    success_probability: float,
    raw_predicted_revenue: float,
    raw_success_vote_probability: float,
    model_success_probability: float,
    vote_summary: Dict[str, float],
    sensitivity_df: pd.DataFrame,
    success_order_matches: bool,
    revenue_order_matches: bool,
    success_training_feature_order: List[str],
    success_inference_feature_order: List[str],
    regression_training_feature_order: List[str],
    regression_inference_feature_order: List[str],
    regression_features: np.ndarray,
    classification_features: np.ndarray,
) -> None:
    st.title("Prediction Agent Dashboard")
    st.caption(
        "Best-model predictions with optional tree-level insights when Random Forest is selected."
    )

    top_cols = st.columns(2)
    with top_cols[0]:
        render_metric_card(
            "Predicted Revenue",
            format_revenue_lakh(predicted_revenue),
            subtitle=(
                f"Raw model: {format_revenue_lakh(raw_predicted_revenue)} | "
                f"{format_revenue_rupees_monthly(predicted_revenue)}"
            ),
        )
    with top_cols[1]:
        render_metric_card(
            "Success Probability",
            f"{success_probability * 100:.2f}%",
            subtitle=f"Raw forest vote: {raw_success_vote_probability * 100:.2f}%",
        )

    st.subheader("User Inputs")
    st.dataframe(user_inputs_df, hide_index=True, width="stretch")

    st.subheader("1) Model Summary")
    render_model_summary(revenue_artifact, success_artifact)

    input_snapshot = input_df.iloc[0].copy()
    input_snapshot["City"] = city
    input_summary = build_input_summary(input_snapshot)

    st.subheader("2) Regression Tree Insights")
    reg_tree_count = len(getattr(revenue_artifact["model"], "estimators_", []))
    if reg_tree_count > 0:
        reg_min = 1 if reg_tree_count < 3 else 3
        reg_sample_size = st.slider(
            "Regression sample tree count",
            min_value=reg_min,
            max_value=min(15, reg_tree_count),
            value=min(5, reg_tree_count),
        )
        reg_tree_df, avg_revenue = regression_tree_insights(
            revenue_artifact["model"],
            regression_features,
            input_summary,
            sample_size=reg_sample_size,
        )
        st.dataframe(
            reg_tree_df[["Tree Number", "Input Sample", "Tree Revenue (Formatted)"]],
            hide_index=True,
            width="stretch",
        )
        st.success(
            f"Final Revenue = Average of {len(reg_tree_df)} sample trees = {format_inr_lakh(avg_revenue)}"
        )
    else:
        st.info("Selected regression model does not expose per-tree estimators (non-forest model).")

    st.subheader("3) Classification Tree Insights")
    cls_tree_count = len(getattr(success_artifact["model"], "estimators_", []))
    if cls_tree_count > 0:
        cls_min = 1 if cls_tree_count < 3 else 3
        cls_sample_size = st.slider(
            "Classification sample tree count",
            min_value=cls_min,
            max_value=min(15, cls_tree_count),
            value=min(5, cls_tree_count),
        )
        cls_tree_df, success_votes, sample_success_probability = classification_tree_insights(
            success_artifact["model"],
            classification_features,
            input_summary,
            sample_size=cls_sample_size,
        )
        st.dataframe(
            cls_tree_df[["Tree Number", "Input Sample", "Vote"]],
            hide_index=True,
            width="stretch",
        )
    else:
        cls_tree_df = pd.DataFrame()
        success_votes = int(round(float(vote_summary["success_votes"])))
        sample_success_probability = float(vote_summary["success_probability"])
        st.info("Selected classification model does not expose per-tree estimators (non-forest model).")

    vote_cols = st.columns(4)
    if int(vote_summary["total_trees"]) > 0:
        with vote_cols[0]:
            render_metric_card("Total Trees", str(int(vote_summary["total_trees"])))
        with vote_cols[1]:
            render_metric_card("Success Votes", str(int(vote_summary["success_votes"])))
        with vote_cols[2]:
            render_metric_card("Failure Votes", str(int(vote_summary["failure_votes"])))
        with vote_cols[3]:
            render_metric_card(
                "Vote Probability",
                f"{vote_summary['success_probability'] * 100:.2f}%",
                subtitle="success_votes / total_trees",
            )
    else:
        with vote_cols[0]:
            render_metric_card("Model Type", "Non-forest")
        with vote_cols[1]:
            render_metric_card("Success Prob", f"{vote_summary['success_probability'] * 100:.2f}%")
        with vote_cols[2]:
            render_metric_card("Failure Prob", f"{(1.0 - vote_summary['success_probability']) * 100:.2f}%")
        with vote_cols[3]:
            render_metric_card("Output Basis", "predict_proba")

    if len(cls_tree_df) > 0:
        st.success(
            f"Sample votes: {success_votes}/{len(cls_tree_df)} = {sample_success_probability * 100:.2f}% | "
            f"Forest votes: {int(vote_summary['success_votes'])}/{int(vote_summary['total_trees'])} = "
            f"{vote_summary['success_probability'] * 100:.2f}%"
        )
    else:
        st.success(
            "Classification probability: "
            f"{vote_summary['success_probability'] * 100:.2f}% (model-level output)"
        )

    forest_vote_label = "Success" if vote_summary["success_probability"] >= 0.5 else "Failure"
    model_label = (
        "Success"
        if int(success_artifact["model"].predict(classification_features)[0]) == 1
        else "Failure"
    )
    if forest_vote_label == model_label:
        st.info(
            f"Vote-consistency check passed: forest vote label = {forest_vote_label}, model prediction = {model_label}."
        )
    else:
        st.warning(
            "Vote-consistency check mismatch detected: sampled trees are illustrative, while final model prediction uses full forest probability averaging."
        )

    st.subheader("4) Feature Importance Visualization")
    importance_cols = st.columns(2)

    reg_importance_df = feature_importance_dataframe(
        revenue_artifact.get("feature_names", []),
        revenue_artifact.get("computed_importances", []),
        top_n=15,
    )
    cls_importance_df = feature_importance_dataframe(
        success_artifact.get("feature_names", []),
        success_artifact.get("computed_importances", []),
        top_n=15,
    )

    with importance_cols[0]:
        st.markdown("Regression Feature Importance")
        st.bar_chart(reg_importance_df.set_index("Feature")["Importance"])
        with st.expander("View regression feature table"):
            st.dataframe(reg_importance_df, hide_index=True, width="stretch")

    with importance_cols[1]:
        st.markdown("Classification Feature Importance")
        st.bar_chart(cls_importance_df.set_index("Feature")["Importance"])
        with st.expander("View classification feature table"):
            st.dataframe(cls_importance_df, hide_index=True, width="stretch")

    st.subheader("5) Performance Metrics")
    regression_metrics, classification_metrics = compute_model_metrics(
        revenue_artifact,
        success_artifact,
    )

    if not regression_metrics or not classification_metrics:
        st.warning(
            "Processed train/test arrays are missing in outputs/. Run both training scripts to display metrics."
        )
    else:
        reg_metric_cols = st.columns(3)
        with reg_metric_cols[0]:
            render_metric_card("MAE", f"{regression_metrics['MAE']:.4f}", "Regression")
        with reg_metric_cols[1]:
            render_metric_card("RMSE", f"{regression_metrics['RMSE']:.4f}", "Regression")
        with reg_metric_cols[2]:
            render_metric_card("R2", f"{regression_metrics['R2']:.4f}", "Regression")

        cls_metric_cols = st.columns(4)
        with cls_metric_cols[0]:
            render_metric_card("Accuracy", f"{classification_metrics['Accuracy']:.4f}", "Classification")
        with cls_metric_cols[1]:
            render_metric_card("Precision", f"{classification_metrics['Precision']:.4f}", "Classification")
        with cls_metric_cols[2]:
            render_metric_card("Recall", f"{classification_metrics['Recall']:.4f}", "Classification")
        with cls_metric_cols[3]:
            render_metric_card("F1 Score", f"{classification_metrics['F1']:.4f}", "Classification")

    st.subheader("6) Sensitivity Analysis")
    sensitivity_chart_df = sensitivity_df.set_index("Footfall_per_Day")

    sensitivity_cols = st.columns(2)
    with sensitivity_cols[0]:
        st.markdown("Revenue vs Footfall")
        st.line_chart(
            sensitivity_chart_df[["Revenue (Raw)", "Revenue (Smoothed)"]],
            height=280,
        )
    with sensitivity_cols[1]:
        st.markdown("Success Probability vs Footfall")
        st.line_chart(
            sensitivity_chart_df[["Success Probability (Raw)", "Success Probability (Smoothed)"]],
            height=280,
        )

    with st.expander("View sensitivity table"):
        sensitivity_view = sensitivity_df.copy()
        sensitivity_view["Success Probability (Raw)"] = (
            sensitivity_view["Success Probability (Raw)"] * 100
        ).round(2)
        sensitivity_view["Success Probability (Smoothed)"] = (
            sensitivity_view["Success Probability (Smoothed)"] * 100
        ).round(2)
        sensitivity_view["Revenue (Raw)"] = sensitivity_view["Revenue (Raw)"].round(2)
        sensitivity_view["Revenue (Smoothed)"] = sensitivity_view["Revenue (Smoothed)"].round(2)
        sensitivity_view["Revenue (Raw, Rs)"] = (
            sensitivity_view["Revenue (Raw)"] * 100000
        ).round(0)
        sensitivity_view["Revenue (Smoothed, Rs)"] = (
            sensitivity_view["Revenue (Smoothed)"] * 100000
        ).round(0)
        st.dataframe(sensitivity_view, hide_index=True, width="stretch")

    with st.expander("7) Optional Advanced View"):
        model_choice = st.radio(
            "Select model",
            options=["Regression", "Classification"],
            horizontal=True,
        )

        if model_choice == "Regression":
            selected_artifact = revenue_artifact
            class_names = None
        else:
            selected_artifact = success_artifact
            class_names = ["Failure", "Success"]

        selected_model = selected_artifact["model"]
        feature_names = list(selected_artifact.get("feature_names", []))
        if not feature_names:
            inferred_count = int(getattr(selected_model, "n_features_in_", 0))
            feature_names = [f"Feature {idx + 1}" for idx in range(inferred_count)]
        tree_count = len(getattr(selected_model, "estimators_", []))

        if tree_count == 0:
            st.info("This model does not expose individual trees for visualization.")
            return

        tree_number = st.slider("Tree number", min_value=1, max_value=tree_count, value=1)
        preview_depth = st.slider("Preview depth", min_value=1, max_value=8, value=4)

        selected_tree = selected_model.estimators_[tree_number - 1]
        node_count = int(selected_tree.tree_.node_count)
        leaf_count = int(selected_tree.tree_.n_leaves)
        max_depth = int(selected_tree.tree_.max_depth)

        stat_cols = st.columns(3)
        with stat_cols[0]:
            render_metric_card("Total Nodes", str(node_count))
        with stat_cols[1]:
            render_metric_card("Leaves", str(leaf_count))
        with stat_cols[2]:
            render_metric_card("Max Depth", str(max_depth))

        figure, axis = plt.subplots(figsize=(16, 8))
        plot_tree(
            selected_tree,
            feature_names=feature_names,
            class_names=class_names,
            filled=True,
            rounded=True,
            max_depth=preview_depth,
            impurity=False,
            fontsize=7,
            ax=axis,
        )
        axis.set_title(f"{model_choice} Tree {tree_number} (depth preview: {preview_depth})")
        st.pyplot(figure, width="stretch")
        plt.close(figure)

        rules_text = export_text(selected_tree, feature_names=feature_names, max_depth=8)
        st.code(rules_text, language="text")

    with st.expander("8) Debugging: Encoded Input and Feature Order"):
        st.markdown("Classification Feature Order")
        st.write("Training order:", success_training_feature_order)
        st.write("Inference order:", success_inference_feature_order)
        st.write("Order match:", success_order_matches)

        st.markdown("Regression Feature Order")
        st.write("Training order:", regression_training_feature_order)
        st.write("Inference order:", regression_inference_feature_order)
        st.write("Order match:", revenue_order_matches)

        st.markdown("Probability Audit")
        st.write("Forest vote probability:", round(float(success_probability), 6))
        st.write("Model predict_proba probability:", round(float(model_success_probability), 6))
        st.write("Raw forest vote probability:", round(float(raw_success_vote_probability), 6))
        st.write("Smoothed probability:", round(float(success_probability), 6))
        st.write("Raw predicted revenue (Rs Lakh / month):", round(float(raw_predicted_revenue), 2))
        st.write("Smoothed predicted revenue (Rs Lakh / month):", round(float(predicted_revenue), 2))
        st.write("Smoothed predicted revenue (Rs / month):", round(float(predicted_revenue) * 100000, 0))

        encoded_regression_df = build_encoded_input_debug_df(
            regression_features,
            list(revenue_artifact.get("feature_names", [])),
        )
        encoded_classification_df = build_encoded_input_debug_df(
            classification_features,
            list(success_artifact.get("feature_names", [])),
        )

        reg_contribution_df = feature_contribution_proxy(
            regression_features,
            revenue_artifact.get("feature_names", []),
            revenue_artifact.get("computed_importances", []),
        )
        cls_contribution_df = feature_contribution_proxy(
            classification_features,
            success_artifact.get("feature_names", []),
            success_artifact.get("computed_importances", []),
        )

        debug_tabs = st.tabs(
            [
                "Classification Encoded Vector",
                "Regression Encoded Vector",
                "Contribution Proxy",
            ]
        )
        with debug_tabs[0]:
            st.dataframe(encoded_classification_df, hide_index=True, width="stretch")
        with debug_tabs[1]:
            st.dataframe(encoded_regression_df, hide_index=True, width="stretch")
        with debug_tabs[2]:
            st.markdown("Regression Contribution Proxy")
            st.dataframe(reg_contribution_df, hide_index=True, width="stretch")
            st.markdown("Classification Contribution Proxy")
            st.dataframe(cls_contribution_df, hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Entrepreneurship Prediction Agent",
        page_icon=":bar_chart:",
        layout="wide",
    )
    apply_dashboard_styles()
    active_page = render_top_navbar()

    if not REVENUE_MODEL_PATH.exists() or not SUCCESS_MODEL_PATH.exists():
        st.error(
            "Trained models not found. Run src/train_regression.py and src/train_classification.py first."
        )
        return

    reference_df = load_reference_data()
    city_options = load_city_options()
    cuisine_options = load_cuisine_options()
    init_scenario_state(reference_df, city_options, cuisine_options)
    scenario = build_scenario_from_state()

    input_df, user_inputs_df, mapped_category = build_input_row(
        seating_capacity=scenario["seating_capacity"],
        average_meal_price=scenario["average_meal_price"],
        expected_footfall=scenario["expected_footfall"],
        city=str(scenario["city"]),
        cuisine=str(scenario["cuisine"]),
        competition=str(scenario["competition"]),
    )

    user_inputs_df["Mapped Location"] = mapped_category

    revenue_artifact, success_artifact = load_model_artifacts()

    aligned_revenue_input, revenue_order_matches, regression_training_feature_order, regression_inference_feature_order = (
        align_input_to_artifact_feature_order(
            input_df,
            revenue_artifact,
            model_name="Revenue model",
        )
    )
    aligned_success_input, success_order_matches, success_training_feature_order, success_inference_feature_order = (
        align_input_to_artifact_feature_order(
            input_df,
            success_artifact,
            model_name="Success model",
        )
    )

    print("Inference feature order (classification):", success_inference_feature_order)
    print("Training feature order (classification):", success_training_feature_order)
    print("Inference feature order (regression):", regression_inference_feature_order)
    print("Training feature order (regression):", regression_training_feature_order)

    revenue_features = to_dense_array(
        revenue_artifact["preprocessor"].transform(aligned_revenue_input)
    )
    success_features = to_dense_array(success_artifact["preprocessor"].transform(aligned_success_input))

    validate_transformed_feature_count(revenue_artifact["model"], revenue_features, "Revenue model")
    validate_transformed_feature_count(success_artifact["model"], success_features, "Success model")

    raw_predicted_revenue = float(revenue_artifact["model"].predict(revenue_features)[0])
    model_success_probability = get_success_probability(success_artifact["model"], success_features)
    vote_summary = get_vote_summary(success_artifact["model"], success_features)
    raw_success_vote_probability = float(vote_summary["success_probability"])

    sensitivity_df = generate_footfall_sensitivity_df(
        seating_capacity=scenario["seating_capacity"],
        average_meal_price=scenario["average_meal_price"],
        city=str(scenario["city"]),
        cuisine=str(scenario["cuisine"]),
        competition=str(scenario["competition"]),
        selected_footfall=scenario["expected_footfall"],
        revenue_artifact=revenue_artifact,
        success_artifact=success_artifact,
    )
    save_sensitivity_plot(sensitivity_df, SENSITIVITY_ANALYSIS_PATH)

    predicted_revenue = interpolate_curve_value(
        sensitivity_df["Footfall_per_Day"],
        sensitivity_df["Revenue (Smoothed)"],
        float(scenario["expected_footfall"]),
    )
    success_probability = interpolate_curve_value(
        sensitivity_df["Footfall_per_Day"],
        sensitivity_df["Success Probability (Smoothed)"],
        float(scenario["expected_footfall"]),
    )
    predicted_revenue_in_inr = predicted_revenue * 100000.0

    simulator = MonteCarloSimulator(random_state=42)
    sim_result = simulator.simulate(
        predicted_revenue_in_inr,
        competition=str(scenario["competition"]),
    )
    expected_profit = float(sim_result["expected_profit"])
    variance = float(sim_result["variance"])
    std_dev = float(sim_result["std_dev"])
    profit_probability = float(sim_result["profit_probability"])

    financial_agent = FinancialAgent()
    financial_result = financial_agent.evaluate(
        predicted_revenue=predicted_revenue_in_inr,
        expected_profit=expected_profit,
        investment=float(scenario["investment"]),
    )

    risk_agent = RiskAgent()
    risk_result = risk_agent.assess(
        std_dev=std_dev,
        expected_profit=expected_profit,
        roi=float(financial_result["roi"]),
        competition=str(scenario["competition"]),
        capacity=int(scenario["seating_capacity"]),
        footfall=int(scenario["expected_footfall"]),
    )

    decision_agent = DecisionAgent()
    decision_result = decision_agent.evaluate(
        expected_profit=expected_profit,
        success_probability=success_probability,
        competition=str(scenario["competition"]),
        risk_score=float(risk_result["risk_score"]),
        max_profit=max(expected_profit, 1.0),
    )

    ramda_agent = RAMDAAgent()
    ramda_result = ramda_agent.evaluate(
        expected_profit=expected_profit,
        success_probability=success_probability,
        decision_score=float(decision_result["decision_score"]),
        variance=variance,
        risk_score=float(risk_result["risk_score"]),
        roi=float(financial_result["roi"]),
    )

    strategy_agent = StrategyAgent()
    strategy_result = strategy_agent.generate_strategy(
        expected_profit=expected_profit,
        roi=float(financial_result["roi"]),
        risk_level=str(risk_result["risk_level"]),
        risk_score=float(risk_result["risk_score"]),
        final_decision=str(ramda_result["decision"]),
        competition=str(scenario["competition"]),
        avg_spend=float(scenario["average_meal_price"]),
        success_probability=success_probability,
        capacity=int(scenario["seating_capacity"]),
        footfall=int(scenario["expected_footfall"]),
    )

    if active_page == "Analytics":
        render_analytics_page(
            user_inputs_df=user_inputs_df,
            predicted_revenue=predicted_revenue,
            success_probability=success_probability,
            predicted_revenue_in_inr=predicted_revenue_in_inr,
            investment=float(scenario["investment"]),
            competition=str(scenario["competition"]),
            capacity=int(scenario["seating_capacity"]),
            footfall=int(scenario["expected_footfall"]),
            avg_spend=float(scenario["average_meal_price"]),
            revenue_artifact=revenue_artifact,
            success_artifact=success_artifact,
        )
        return

    render_executive_dashboard(
        scenario=scenario,
        reference_df=reference_df,
        city_options=city_options,
        cuisine_options=cuisine_options,
        predicted_revenue_in_inr=predicted_revenue_in_inr,
        expected_profit=expected_profit,
        total_cost=float(financial_result["total_cost"]),
        roi_value=float(financial_result["roi"]),
        success_probability=success_probability,
        profit_probability=profit_probability,
        risk_result=risk_result,
        decision_score=float(decision_result["decision_score"]),
        ramda_result=ramda_result,
        strategy_result=strategy_result,
    )


if __name__ == "__main__":
    main()
