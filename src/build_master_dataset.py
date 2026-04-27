from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT_DIR / "datasets"
OUTPUTS_DIR = ROOT_DIR / "outputs"

ENHANCED_ZOMATO_PATH = DATASETS_DIR / "enhanced_zomato_dataset_clean.csv"
INDIAN_RESTAURANTS_PATH = DATASETS_DIR / "indian_restaurants.csv"
RESTAURANT_DATA_PATH = DATASETS_DIR / "restaurant_data.csv"

FINAL_DATASET_PATH = DATASETS_DIR / "final_business_dataset.csv"
SUMMARY_PATH = OUTPUTS_DIR / "final_dataset_summary.txt"

FINAL_COLUMNS = [
    "Capacity",
    "Avg_Spend",
    "Footfall_per_Day",
    "Competition",
    "Monthly_Revenue_L",
    "Success",
    "Location",
    "Cuisine",
]

LOCATION_MAP_DATASET3 = {
    "rural": "rural",
    "downtown": "urban",
    "suburban": "suburban",
}


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = " ".join(text.split())
    return text


def normalize_location(value: object) -> str:
    text = normalize_text(value)
    if not text:
        return "Unknown"

    lowered = text.lower()
    if lowered in LOCATION_MAP_DATASET3:
        return LOCATION_MAP_DATASET3[lowered]

    return text.title()


def normalize_cuisine(value: object) -> str:
    text = normalize_text(value)
    if not text:
        return "General"

    lowered = text.lower().replace("_", " ")
    lowered = lowered.replace("/", " ")
    lowered = lowered.replace("-", " ")
    lowered = " ".join(lowered.split())

    cuisine_map = {
        "north indian": "North Indian",
        "south indian": "South Indian",
        "fast food": "Fast Food",
        "street food": "Street Food",
        "biryani": "Biryani",
        "bakery": "Bakery",
        "american": "American",
        "french": "French",
        "indian": "Indian",
        "italian": "Italian",
        "japanese": "Japanese",
        "mexican": "Mexican",
        "chinese": "Chinese",
    }

    if lowered in cuisine_map:
        return cuisine_map[lowered]

    return lowered.title()


def minmax_scale(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return pd.Series(np.zeros(len(series)), index=series.index, dtype=float)

    min_val = float(valid.min())
    max_val = float(valid.max())

    if np.isclose(min_val, max_val):
        return pd.Series(np.full(len(series), 0.5), index=series.index, dtype=float)

    scaled = (numeric - min_val) / (max_val - min_val)
    return scaled.fillna(scaled.median()).clip(0, 1)


def scale_to_range(series: pd.Series, low: float, high: float) -> pd.Series:
    scaled = minmax_scale(series)
    return low + (high - low) * scaled


def infer_cuisine_from_flags(df: pd.DataFrame) -> pd.Series:
    flag_to_cuisine = [
        ("south_indian_or_not", "South Indian"),
        ("north_indian_or_not", "North Indian"),
        ("fast_food_or_not", "Fast Food"),
        ("street_food", "Street Food"),
        ("biryani_or_not", "Biryani"),
        ("bakery_or_not", "Bakery"),
    ]

    cuisine_labels = []
    for _, row in df.iterrows():
        selected = [
            cuisine
            for column, cuisine in flag_to_cuisine
            if column in row.index and pd.to_numeric(row[column], errors="coerce") == 1
        ]
        cuisine_labels.append(" / ".join(selected) if selected else "General")

    return pd.Series(cuisine_labels, index=df.index)


def load_dataset_1() -> pd.DataFrame:
    df = pd.read_csv(ENHANCED_ZOMATO_PATH)

    group_cols = ["Restaurant_Name", "City", "Cuisine"]
    agg_df = (
        df.groupby(group_cols, dropna=False)
        .agg(
            rating_raw=("Avg_Rating_Restaurant", "mean"),
            avg_spend_d1=("Avg_Price_Restaurant", "mean"),
            popularity_raw=("Restaurant_Popularity", "max"),
            total_votes=("Total_Votes", "max"),
        )
        .reset_index()
    )

    agg_df["source"] = "dataset_1"
    agg_df["restaurant_name"] = agg_df["Restaurant_Name"].map(normalize_text)
    agg_df["Location"] = agg_df["City"].map(normalize_location)
    agg_df["Cuisine"] = agg_df["Cuisine"].map(normalize_cuisine)
    agg_df["Avg_Spend_d3"] = np.nan
    agg_df["Avg_Spend_d2"] = np.nan
    agg_df["Capacity_raw"] = np.nan
    agg_df["Revenue_raw"] = np.nan
    agg_df["reservation_based_raw"] = np.nan

    # If Restaurant_Popularity is missing, use Total_Votes as popularity signal.
    agg_df["popularity_raw"] = agg_df["popularity_raw"].fillna(agg_df["total_votes"])

    return agg_df[
        [
            "source",
            "restaurant_name",
            "Location",
            "Cuisine",
            "rating_raw",
            "Avg_Spend_d3",
            "avg_spend_d1",
            "Avg_Spend_d2",
            "Capacity_raw",
            "Revenue_raw",
            "reservation_based_raw",
            "popularity_raw",
        ]
    ]


def load_dataset_2() -> pd.DataFrame:
    df = pd.read_csv(INDIAN_RESTAURANTS_PATH)
    df.columns = [column.strip().replace(" ", "_") for column in df.columns]

    df["source"] = "dataset_2"
    df["restaurant_name"] = df["restaurant_name"].map(normalize_text)
    df["Location"] = df["location"].map(normalize_location)
    df["Cuisine"] = infer_cuisine_from_flags(df).map(normalize_cuisine)

    df["rating_raw"] = pd.to_numeric(df.get("rating"), errors="coerce")
    df["Avg_Spend_d3"] = np.nan
    df["avg_spend_d1"] = np.nan
    df["Avg_Spend_d2"] = pd.to_numeric(df.get("average_price"), errors="coerce")
    df["Capacity_raw"] = np.nan
    df["Revenue_raw"] = np.nan
    df["reservation_based_raw"] = np.nan
    df["popularity_raw"] = np.nan

    return df[
        [
            "source",
            "restaurant_name",
            "Location",
            "Cuisine",
            "rating_raw",
            "Avg_Spend_d3",
            "avg_spend_d1",
            "Avg_Spend_d2",
            "Capacity_raw",
            "Revenue_raw",
            "reservation_based_raw",
            "popularity_raw",
        ]
    ]


def load_dataset_3() -> pd.DataFrame:
    df = pd.read_csv(RESTAURANT_DATA_PATH)

    df["source"] = "dataset_3"
    df["restaurant_name"] = df["Name"].map(normalize_text)
    df["Location"] = df["Location"].map(normalize_location)
    df["Cuisine"] = df["Cuisine"].map(normalize_cuisine)

    df["rating_raw"] = pd.to_numeric(df.get("Rating"), errors="coerce")
    df["Avg_Spend_d3"] = pd.to_numeric(df.get("Average Meal Price"), errors="coerce")
    df["avg_spend_d1"] = np.nan
    df["Avg_Spend_d2"] = np.nan
    df["Capacity_raw"] = pd.to_numeric(df.get("Seating Capacity"), errors="coerce")
    df["Revenue_raw"] = pd.to_numeric(df.get("Revenue"), errors="coerce")

    weekend = pd.to_numeric(df.get("Weekend Reservations"), errors="coerce")
    weekday = pd.to_numeric(df.get("Weekday Reservations"), errors="coerce")
    df["reservation_based_raw"] = ((weekend * 8) + (weekday * 22)) / 30

    reviews = pd.to_numeric(df.get("Number of Reviews"), errors="coerce")
    followers = pd.to_numeric(df.get("Social Media Followers"), errors="coerce")
    # Demand-style popularity proxy for dataset 3.
    df["popularity_raw"] = (reviews.fillna(0) * 0.6) + (np.log1p(followers.fillna(0)) * 15)

    return df[
        [
            "source",
            "restaurant_name",
            "Location",
            "Cuisine",
            "rating_raw",
            "Avg_Spend_d3",
            "avg_spend_d1",
            "Avg_Spend_d2",
            "Capacity_raw",
            "Revenue_raw",
            "reservation_based_raw",
            "popularity_raw",
        ]
    ]


def build_master_dataframe() -> pd.DataFrame:
    df1 = load_dataset_1()
    df2 = load_dataset_2()
    df3 = load_dataset_3()

    combined = pd.concat([df1, df2, df3], axis=0, ignore_index=True)

    combined["Avg_Spend"] = (
        combined[["Avg_Spend_d3", "avg_spend_d1", "Avg_Spend_d2"]]
        .bfill(axis=1)
        .iloc[:, 0]
    )
    combined["Avg_Spend"] = pd.to_numeric(combined["Avg_Spend"], errors="coerce")
    combined["Avg_Spend"] = combined["Avg_Spend"].fillna(combined["Avg_Spend"].median())

    combined["Rating"] = pd.to_numeric(combined["rating_raw"], errors="coerce")
    source_rating_mean = combined.groupby("source")["Rating"].transform("mean")
    combined["rating_ratio"] = (combined["Rating"] / source_rating_mean).replace([np.inf, -np.inf], np.nan)
    combined["rating_ratio"] = combined["rating_ratio"].fillna(combined["rating_ratio"].median())

    # ===== FIX #3: Don't compress Footfall to narrow quantile range =====
    # Use raw reservation-based values and realistic scaling
    reservation_series = pd.to_numeric(combined["reservation_based_raw"], errors="coerce")
    reservation_valid = reservation_series.dropna()
    
    # For datasets without reservation data, estimate from popularity
    reservation_fallback_raw = combined["popularity_raw"].fillna(50)
    reservation_based = reservation_series.fillna(reservation_fallback_raw)
    
    # Scale popularity and rating to realistic ranges (not to quantile)
    popularity_scaled = minmax_scale(combined["popularity_raw"])
    popularity_based = 10 + (200 - 10) * popularity_scaled  # Range: 10-200
    
    rating_scaled = minmax_scale(combined["rating_ratio"])
    rating_multiplier = 0.8 + (1.2 - 0.8) * rating_scaled  # Range: 0.8-1.2 (multiplier)
    
    # Footfall: raw reservation + scaled popularity, modified by rating
    combined["Footfall_per_Day"] = (
        (0.6 * reservation_based) +
        (0.4 * popularity_based)
    ) * rating_multiplier
    
    # Ensure realistic range: 10-300
    combined["Footfall_per_Day"] = combined["Footfall_per_Day"].clip(lower=10, upper=300)

    # ===== FIX #1: Capacity uses actual values or realistic estimation =====
    combined["Capacity"] = pd.to_numeric(combined["Capacity_raw"], errors="coerce")
    
    # Where capacity is missing, estimate from footfall and variable occupancy factor
    np.random.seed(42)
    occupancy_factors = np.random.uniform(1.5, 3.0, len(combined))
    capacity_estimated = combined["Footfall_per_Day"] / occupancy_factors
    capacity_estimated = capacity_estimated.clip(lower=20, upper=300)
    
    combined["Capacity"] = combined["Capacity"].fillna(capacity_estimated)
    combined["Capacity"] = combined["Capacity"].fillna(combined["Capacity"].median())

    combined["Monthly_Revenue_L"] = pd.to_numeric(combined["Revenue_raw"], errors="coerce") / 100000.0
    revenue_estimate = (combined["Footfall_per_Day"] * combined["Avg_Spend"] * 30) / 100000.0
    combined["Monthly_Revenue_L"] = combined["Monthly_Revenue_L"].fillna(revenue_estimate)

    combined["Location"] = combined["Location"].fillna("Unknown")
    combined["Cuisine"] = combined["Cuisine"].fillna("General")

    competition_count = (
        combined.groupby(["Location", "Cuisine"]) ["restaurant_name"].transform("count")
    )

    combined["Competition"] = pd.cut(
        competition_count,
        bins=[-np.inf, 20, 50, np.inf],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    # ===== FIX #2: Use median threshold for Success (balanced dataset) =====
    revenue_norm = minmax_scale(combined["Monthly_Revenue_L"])
    footfall_norm = minmax_scale(combined["Footfall_per_Day"])
    rating_norm = minmax_scale(combined["Rating"])

    combined["Success_Score"] = (0.5 * revenue_norm) + (0.3 * footfall_norm) + (0.2 * rating_norm)
    
    # Use median threshold instead of fixed 0.6
    success_median = combined["Success_Score"].median()
    combined["Success"] = (combined["Success_Score"] > success_median).astype(int)

    final_df = combined[FINAL_COLUMNS].copy()

    final_df["Capacity"] = final_df["Capacity"].round(0).astype(int)
    final_df["Avg_Spend"] = final_df["Avg_Spend"].round(2)
    final_df["Footfall_per_Day"] = final_df["Footfall_per_Day"].round(2)
    final_df["Monthly_Revenue_L"] = final_df["Monthly_Revenue_L"].round(4)

    # Final pass for missing values.
    final_df["Location"] = final_df["Location"].replace("", "Unknown").fillna("Unknown")
    final_df["Cuisine"] = final_df["Cuisine"].replace("", "General").fillna("General")
    final_df["Competition"] = final_df["Competition"].replace("nan", "Low").fillna("Low")

    # ===== FIX #4: Print distribution summaries =====
    print("\n" + "=" * 60)
    print("DISTRIBUTION CHECKS (PRE-SAVE)")
    print("=" * 60)
    
    print("\nCapacity Distribution:")
    print(f"  Min: {final_df['Capacity'].min()}, Max: {final_df['Capacity'].max()}")
    print(f"  Mean: {final_df['Capacity'].mean():.1f}, Median: {final_df['Capacity'].median():.1f}")
    print(f"  Std Dev: {final_df['Capacity'].std():.1f}")
    
    print("\nFootfall_per_Day Distribution:")
    print(f"  Min: {final_df['Footfall_per_Day'].min():.1f}, Max: {final_df['Footfall_per_Day'].max():.1f}")
    print(f"  Mean: {final_df['Footfall_per_Day'].mean():.1f}, Median: {final_df['Footfall_per_Day'].median():.1f}")
    print(f"  Std Dev: {final_df['Footfall_per_Day'].std():.1f}")
    
    print("\nMonthly_Revenue_L Distribution:")
    print(f"  Min: {final_df['Monthly_Revenue_L'].min():.4f}, Max: {final_df['Monthly_Revenue_L'].max():.4f}")
    print(f"  Mean: {final_df['Monthly_Revenue_L'].mean():.4f}, Median: {final_df['Monthly_Revenue_L'].median():.4f}")
    print(f"  Std Dev: {final_df['Monthly_Revenue_L'].std():.4f}")
    
    print("\nSuccess Class Distribution:")
    success_counts = final_df["Success"].value_counts().sort_index()
    for label, count in success_counts.items():
        pct = 100.0 * count / len(final_df)
        print(f"  Success={label}: {count:6d} ({pct:5.1f}%)")
    
    print("=" * 60 + "\n")

    return final_df


def write_summary(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("Final Business Dataset Summary")
    lines.append("=" * 40)
    lines.append(f"Rows: {len(df)}")
    lines.append(f"Columns: {len(df.columns)}")
    lines.append("")

    lines.append("Missing Values")
    lines.append("-" * 40)
    missing = df.isna().sum()
    for column in df.columns:
        lines.append(f"{column}: {int(missing[column])}")
    lines.append("")

    lines.append("Numeric Feature Distribution")
    lines.append("-" * 40)
    numeric_desc = df[["Capacity", "Avg_Spend", "Footfall_per_Day", "Monthly_Revenue_L"]].describe()
    lines.append(numeric_desc.to_string())
    lines.append("")

    lines.append("Categorical Distribution")
    lines.append("-" * 40)
    lines.append("Competition:")
    lines.append(df["Competition"].value_counts(dropna=False).to_string())
    lines.append("")
    lines.append("Success:")
    lines.append(df["Success"].value_counts(dropna=False).to_string())
    lines.append("")
    lines.append("Top Locations (20):")
    lines.append(df["Location"].value_counts(dropna=False).head(20).to_string())
    lines.append("")
    lines.append("Top Cuisines (20):")
    lines.append(df["Cuisine"].value_counts(dropna=False).head(20).to_string())
    lines.append("")

    lines.append("Sample Rows")
    lines.append("-" * 40)
    lines.append(df.head(12).to_string(index=False))
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    final_df = build_master_dataframe()

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    final_df.to_csv(FINAL_DATASET_PATH, index=False)
    write_summary(final_df, SUMMARY_PATH)

    print(f"Saved final dataset: {FINAL_DATASET_PATH}")
    print(f"Saved summary: {SUMMARY_PATH}")
    print(f"Rows: {len(final_df)}")


if __name__ == "__main__":
    main()
