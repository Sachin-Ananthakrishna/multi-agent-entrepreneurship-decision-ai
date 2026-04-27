from __future__ import annotations

import numpy as np
import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add optional derived features that can be used in later model iterations."""
    engineered_df = df.copy()

    engineered_df["Total Reservations"] = (
        engineered_df["Weekend Reservations"].fillna(0)
        + engineered_df["Weekday Reservations"].fillna(0)
    )

    seating_capacity = engineered_df["Seating Capacity"].replace(0, np.nan)
    engineered_df["Reservations per Seat"] = (
        engineered_df["Total Reservations"] / seating_capacity
    )
    engineered_df["Reservations per Seat"] = engineered_df[
        "Reservations per Seat"
    ].fillna(engineered_df["Reservations per Seat"].median())

    engineered_df["Digital Reach Score"] = (
        engineered_df["Social Media Followers"]
        / engineered_df["Marketing Budget"].replace(0, np.nan)
    )
    engineered_df["Digital Reach Score"] = engineered_df["Digital Reach Score"].fillna(0)

    return engineered_df
