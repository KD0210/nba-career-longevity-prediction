"""Feature engineering: efficiency and experience-based features.

These are the features that produced the best-performing experiment
(XGBoost + efficiency features + hyperparameter tuning) on the Kaggle
leaderboard for this competition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_YR_ORDER = {"Fr": 1, "So": 2, "Jr": 3, "Sr": 4, "Unknown": np.nan}


def add_efficiency_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-minute and composite efficiency features.

    Assumes columns: mp, pts, ast, treb, stl, blk, TO_per, usg, bpm,
    obpm, dbpm are present (as in train.csv / test.csv).
    """
    df = df.copy()
    mp_safe = df["mp"].replace(0, np.nan)

    df["pts_per_min"] = df["pts"] / mp_safe
    df["ast_per_min"] = df["ast"] / mp_safe
    df["reb_per_min"] = df["treb"] / mp_safe
    df["stocks_per_min"] = (df["stl"] + df["blk"]) / mp_safe

    # "Stock" rate: steals + blocks per 100 possessions proxy
    df["stocks"] = df["stl"] + df["blk"]

    # Usage-weighted efficiency: how much value per possession used
    df["usg_efficiency"] = df["bpm"] / df["usg"].replace(0, np.nan)

    # Offense/defense balance
    df["obpm_dbpm_ratio"] = df["obpm"] / df["dbpm"].replace(0, np.nan)

    # Versatility index: how balanced scoring/rebounding/assists are
    stat_cols = ["pts_per_min", "ast_per_min", "reb_per_min"]
    df["versatility_std"] = df[stat_cols].std(axis=1)

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def add_experience_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features related to a player's college experience/trajectory."""
    df = df.copy()

    if "yr" in df.columns:
        df["yr_ordinal"] = df["yr"].map(_YR_ORDER)

    if "GP" in df.columns and "mp" in df.columns:
        gp_safe = df["GP"].replace(0, np.nan)
        df["min_per_game"] = df["mp"] / gp_safe

    return df
