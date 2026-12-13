"""Cleaning utilities for the NBA college-stats dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd


def parse_height(ht: str | float) -> float:
    """Convert a height string like '6-8' (feet-inches) to total inches.

    Returns np.nan for missing / unparsable values.
    """
    if pd.isna(ht):
        return np.nan
    try:
        feet, inches = str(ht).split("-")
        return int(feet) * 12 + int(inches)
    except (ValueError, AttributeError):
        return np.nan


def compute_age(dob: str | float, season_year: int | float) -> float:
    """Approximate a player's age at the start of a given college season.

    Season year is the year the season *ended* in this dataset (e.g. 2020
    for the 2019-20 season), so we assume the season started the previous
    autumn (October) for the age calculation.
    """
    if pd.isna(dob) or pd.isna(season_year):
        return np.nan
    try:
        birth = pd.to_datetime(dob)
    except (ValueError, TypeError):
        return np.nan
    season_start = pd.Timestamp(year=int(season_year) - 1, month=10, day=1)
    return (season_start - birth).days / 365.25


def clean_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the project's agreed missing-value strategy.

    - Shot-detail columns (rim/mid/dunk makes & attempts) are 0 when a
      player attempted none of that shot type, so NaNs there become 0.
    - Ratio columns derived from those (e.g. rim make %) become 0 as well,
      since a 0/0 ratio carries no signal but should not be dropped.
    - 'Rec Rank' (recruit ranking) is missing for unranked recruits; a
      large sentinel value is used to indicate "outside the rankings"
      rather than imputing a rank.
    - 'yr', 'ht', 'num', 'role', 'type' are categorical and get an
      explicit 'Unknown' bucket.
    """
    df = df.copy()

    shot_detail_cols = [
        c
        for c in df.columns
        if any(
            key in c
            for key in ["rimmade", "midmade", "dunksmade", "dunksmiss", "rimmiss", "midmiss"]
        )
    ]
    for col in shot_detail_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    if "Rec Rank" in df.columns:
        df["Rec Rank"] = df["Rec Rank"].fillna(999)

    categorical_unknown = ["yr", "ht", "num", "role", "type"]
    for col in categorical_unknown:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    return df
