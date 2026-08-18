"""Centralized configuration for the multi-agent decision support system.

All paths, constants, thresholds, weights, and default parameters are defined here
to avoid duplication across modules. Values are preserved exactly from the baseline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

# =============================================================================
# Project Root & Directory Paths
# =============================================================================

ROOT_DIR: Path = Path(__file__).resolve().parents[1]

DATASETS_DIR: Path = ROOT_DIR / "datasets"
MODELS_DIR: Path = ROOT_DIR / "models"
OUTPUTS_DIR: Path = ROOT_DIR / "outputs"

# =============================================================================
# Dataset Paths
# =============================================================================

DATA_PATH: Path = DATASETS_DIR / "final_business_dataset.csv"
INDIAN_DATA_PATH: Path = DATASETS_DIR / "indian_restaurants.csv"
ENHANCED_DATA_PATH: Path = DATASETS_DIR / "enhanced_zomato_dataset_clean.csv"
RESTAURANT_DATA_PATH: Path = DATASETS_DIR / "restaurant_data.csv"

# =============================================================================
# Model Paths
# =============================================================================

REVENUE_MODEL_PATH: Path = MODELS_DIR / "revenue_model.pkl"
SUCCESS_MODEL_PATH: Path = MODELS_DIR / "success_model.pkl"

# =============================================================================
# Output Paths
# =============================================================================

PROCESSED_REGRESSION_PATH: Path = OUTPUTS_DIR / "processed_regression.npz"
PROCESSED_CLASSIFICATION_PATH: Path = OUTPUTS_DIR / "processed_classification.npz"
SENSITIVITY_ANALYSIS_PATH: Path = OUTPUTS_DIR / "sensitivity_analysis.png"
METRICS_PATH: Path = OUTPUTS_DIR / "metrics.txt"
FEATURE_IMPORTANCE_PATH: Path = OUTPUTS_DIR / "feature_importance.png"
FEATURE_ORDER_REGRESSION_PATH: Path = OUTPUTS_DIR / "feature_order_regression.txt"
FEATURE_ORDER_CLASSIFICATION_PATH: Path = OUTPUTS_DIR / "feature_order_classification.txt"
FOOTFALL_IMPORTANCE_LOG_PATH: Path = OUTPUTS_DIR / "footfall_importance.txt"
MODEL_COMPARISON_PATH: Path = OUTPUTS_DIR / "model_comparison.txt"
CLASSIFICATION_SPLIT_AUDIT_PATH: Path = OUTPUTS_DIR / "classification_split_audit.txt"
FINAL_DATASET_SUMMARY_PATH: Path = OUTPUTS_DIR / "final_dataset_summary.txt"
SANITY_TEST_RESULTS_PATH: Path = OUTPUTS_DIR / "sanity_test_results.csv"
SANITY_TEST_CHART_PATH: Path = OUTPUTS_DIR / "sanity_test_chart.png"

# =============================================================================
# Feature Engineering Constants
# =============================================================================

FEATURE_COLUMNS: List[str] = [
    "Capacity",
    "Avg_Spend",
    "Footfall_per_Day",
    "Competition",
    "Location",
    "Cuisine",
]

NUMERIC_COLUMNS: List[str] = [
    "Capacity",
    "Avg_Spend",
    "Footfall_per_Day",
]

CATEGORICAL_COLUMNS: List[str] = ["Competition", "Location", "Cuisine"]

TARGET_COLUMN: str = "Monthly_Revenue_L"
SUCCESS_COLUMN: str = "Success"

# =============================================================================
# Training Constants
# =============================================================================

RANDOM_STATE: int = 42
DEFAULT_TEST_SIZE: float = 0.2

# =============================================================================
# Simulation Agent Defaults
# =============================================================================

SIMULATION_COST_RATIO: float = 0.7
SIMULATION_NUM_SIMULATIONS: int = 1000
SIMULATION_REVENUE_UNCERTAINTY: float = 0.1
SIMULATION_COST_UNCERTAINTY: float = 0.1
SIMULATION_CLIP_NEGATIVE: bool = True

# Competition → uncertainty mapping
# (revenue_uncertainty, cost_uncertainty, cost_ratio)
COMPETITION_UNCERTAINTY_MAP: Dict[str, tuple[float, float, float]] = {
    "high": (0.20, 0.25, 0.80),
    "medium": (0.12, 0.17, 0.70),
    "low": (0.08, 0.13, 0.65),
}

# =============================================================================
# Financial Agent Defaults
# =============================================================================

FINANCIAL_FIXED_COST_RATIO: float = 0.4
FINANCIAL_VARIABLE_COST_RATIO: float = 0.6

# =============================================================================
# Risk Agent Defaults
# =============================================================================

RISK_FINANCIAL_WEIGHT: float = 0.4
RISK_MARKET_WEIGHT: float = 0.35
RISK_OPERATIONAL_WEIGHT: float = 0.25

# Competition → market risk mapping
COMPETITION_RISK_MAP: Dict[str, float] = {
    "high": 1.0,
    "medium": 0.6,
    "low": 0.3,
}

# Utilization thresholds for operational risk
OPERATIONAL_RISK_MAP: Dict[str, tuple[float, float]] = {
    "low": (0.0, 0.5),      # [0, 0.5) → 0.8
    "medium": (0.5, 0.8),   # [0.5, 0.8) → 0.5
    "high": (0.8, float("inf")),  # [0.8, ∞) → 0.3
}

OPERATIONAL_RISK_VALUES: List[float] = [0.8, 0.5, 0.3]

# Risk score thresholds
RISK_LOW_THRESHOLD: float = 0.4
RISK_HIGH_THRESHOLD: float = 0.7

# =============================================================================
# Decision Agent (AHP + TOPSIS) Defaults
# =============================================================================

DECISION_AHP_WEIGHTS: List[float] = [0.35, 0.25, 0.20, 0.20]
DECISION_DEFAULT_MAX_PROFIT: float = 1.0

# Competition → competition_norm mapping
COMPETITION_NORM_MAP: Dict[str, float] = {
    "high": 0.3,
    "medium": 0.6,
    "low": 1.0,
}

# Decision score thresholds
DECISION_STRONG_THRESHOLD: float = 0.7
DECISION_MODERATE_THRESHOLD: float = 0.5

# =============================================================================
# RAMDA Agent Defaults
# =============================================================================

RAMDA_RISK_LAMBDA: float = 0.08
RAMDA_MAX_PROFIT: float = 1_000_000
RAMDA_MAX_VARIANCE: float = 1_000_000_000

# Quality fail thresholds
RAMDA_PROFIT_MIN: float = 150_000
RAMDA_ROI_MIN: float = 15.0
RAMDA_SUCCESS_MIN: float = 0.6
RAMDA_DECISION_MIN: float = 0.55
RAMDA_RISK_MAX: float = 0.75

# Decision score penalty threshold
RAMDA_DECISION_PENALTY_THRESHOLD: float = 0.5
RAMDA_DECISION_PENALTY_FACTOR: float = 0.8

# RAMDA score → decision thresholds
RAMDA_INVEST_THRESHOLD: float = 0.25
RAMDA_HIGH_CONFIDENCE_THRESHOLD: float = 0.5

# Special override
RAMDA_OVERRIDE_PROFIT_MIN: float = 300_000
RAMDA_OVERRIDE_DECISION_MAX: float = 0.4
RAMDA_OVERRIDE_RAMDA_MAX: float = 0.1
RAMDA_OVERRIDE_SCORE: float = 0.1

# =============================================================================
# Dashboard Sensitivity Constants
# =============================================================================

SENSITIVITY_FOOTFALL_MIN: int = 20
SENSITIVITY_FOOTFALL_MAX: int = 200
SENSITIVITY_FOOTFALL_STEP: int = 10
SENSITIVITY_ANCHOR_FOOTFALL: float = 100.0

# Revenue sensitivity
SENSITIVITY_REVENUE_ELASTICITY: float = 0.9
SENSITIVITY_REVENUE_TREND_WEIGHT: float = 0.75

# Success probability sensitivity
SENSITIVITY_SUCCESS_ELASTICITY: float = 1.0
SENSITIVITY_SUCCESS_TREND_WEIGHT: float = 0.05

# =============================================================================
# Dashboard UI Constants
# =============================================================================

NAV_ITEMS: List[str] = ["Dashboard", "Analytics", "Explainability"]

# INR conversion
INR_PER_LAKH: float = 100_000.0

# Default investment
DEFAULT_INVESTMENT: float = 1_000_000.0

# =============================================================================
# Sanity Test Defaults
# =============================================================================

SANITY_DEFAULT_NUM_SCENARIOS: int = 20
SANITY_DEFAULT_SEED: int = 42
SANITY_DEFAULT_PROBABILITY_TOLERANCE: float = 0.03
SANITY_DEFAULT_REVENUE_TOLERANCE: float = 0.05

# =============================================================================
# Full System Test Defaults
# =============================================================================

SYSTEM_TEST_SAMPLE_SIZE: int = 30
SYSTEM_TEST_RANDOM_SEED: int = 42

# =============================================================================
# Strategy Agent Defaults
# =============================================================================

STRATEGY_AVG_SPEND_LOW: float = 150
STRATEGY_AVG_SPEND_HIGH: float = 400

STRATEGY_SUCCESS_LOW: float = 0.6
STRATEGY_SUCCESS_HIGH: float = 0.7
STRATEGY_SUCCESS_VERY_HIGH: float = 0.9

STRATEGY_ROI_LOW: float = 15
STRATEGY_ROI_HIGH: float = 20
STRATEGY_ROI_VERY_HIGH: float = 25

STRATEGY_RISK_HIGH: float = 0.6
STRATEGY_RISK_VERY_HIGH: float = 0.7

STRATEGY_HIGH_RISK_THRESHOLD: float = 0.7
STRATEGY_HIGH_ROI_LOW_RISK_THRESHOLD_ROI: float = 25
STRATEGY_HIGH_ROI_LOW_RISK_THRESHOLD_RISK: float = 0.4