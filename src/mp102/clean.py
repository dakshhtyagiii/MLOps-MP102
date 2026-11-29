"""Data cleaning utilities for MP102."""

import numpy as np
import pandas as pd


SUPPLY_SOURCE_MAP = {
    "tanker": "tanker",
    "tan.": "tanker",
    "municipal": "municipal",
    "mun.": "municipal",
    "borewell": "borewell",
    "bor.": "borewell",
}


def clean_supply_source(series: pd.Series) -> pd.Series:
    """Normalize spelling variants in supply_source."""
    cleaned = series.astype(str).str.strip().str.lower()
    return cleaned.map(lambda x: SUPPLY_SOURCE_MAP.get(x, x))


def clean_dataframe(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """Clean raw MP102 dataframe."""
    out = df.copy()
    out = out.drop_duplicates().reset_index(drop=True)

    if "meter_litres_next_morning" in out.columns:
        out = out.drop(columns=["meter_litres_next_morning"])

    if "flats_occupied" in out.columns:
        out["flats_occupied"] = out["flats_occupied"].replace(-999, np.nan)
        median_flats = out["flats_occupied"].median()
        out["flats_occupied"] = out["flats_occupied"].fillna(median_flats)

    if "supply_source" in out.columns:
        out["supply_source"] = clean_supply_source(out["supply_source"])

    if is_train and "litres_per_day" in out.columns:
        # Fix 10x target typos (values > 80,000 have an extra trailing zero)
        mask = out["litres_per_day"] > 80000
        out.loc[mask, "litres_per_day"] = out.loc[mask, "litres_per_day"] / 10.0

    return out
