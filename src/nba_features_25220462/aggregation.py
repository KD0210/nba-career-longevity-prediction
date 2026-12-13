"""Player-level aggregation utilities.

train.csv / test.csv contain one row per player-season, but the
competition label (and Kaggle submission) is keyed on player id (pid),
with the pid repeated once per season row in test/sample_submission.
To avoid inconsistent per-row predictions for the same player, we
aggregate to one row per player for modelling, then broadcast the
resulting prediction back onto every row for that player at submission
time.
"""

from __future__ import annotations

import pandas as pd


def aggregate_by_player(
    df: pd.DataFrame,
    id_col: str = "pid",
    numeric_agg: str = "mean",
    max_agg_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Collapse multi-season rows into one row per player.

    Numeric columns are aggregated with `numeric_agg` (default: mean
    across seasons). Non-numeric columns take the most recent
    (last, by `year` if present, else last occurrence) value.
    Also adds a `n_seasons` count column.

    `max_agg_cols` lists columns that must NOT be mean-averaged even
    though they are numeric - typically binary flags such as the
    competition's 'label' column. A handful of players have an
    inconsistent per-season label in the raw data (e.g. a data
    provider correction mid-career); mean-averaging 'label' for these
    players would produce a fractional value (e.g. 0.667) instead of a
    clean 0/1, which breaks stratified splitting and misrepresents the
    target. These columns are aggregated with `max` instead: if the
    player is marked as achieving a sustained career in ANY recorded
    season, they are treated as a positive example, since career
    sustainability is a player-level fact, not a per-season one.
    Defaults to ['label'] if that column is present in `df`.
    """
    df = df.copy()

    if max_agg_cols is None:
        max_agg_cols = ["label"] if "label" in df.columns else []
    max_agg_cols = [c for c in max_agg_cols if c in df.columns]

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if id_col in numeric_cols:
        numeric_cols.remove(id_col)
    for c in max_agg_cols:
        if c in numeric_cols:
            numeric_cols.remove(c)
    non_numeric_cols = [
        c for c in df.columns if c not in numeric_cols and c != id_col and c not in max_agg_cols
    ]

    if "year" in df.columns:
        df = df.sort_values("year")

    numeric_part = df.groupby(id_col)[numeric_cols].agg(numeric_agg)
    non_numeric_part = df.groupby(id_col)[non_numeric_cols].last()
    n_seasons = df.groupby(id_col).size().rename("n_seasons")

    result = numeric_part.join(non_numeric_part).join(n_seasons)
    if max_agg_cols:
        max_part = df.groupby(id_col)[max_agg_cols].max()
        result = result.join(max_part)
    result = result.reset_index()
    return result


def broadcast_predictions(
    predictions: pd.DataFrame,
    submission_template: pd.DataFrame,
    id_col: str = "pid",
    pred_col: str = "label",
) -> pd.DataFrame:
    """Map one prediction per player back onto every row of the
    (possibly duplicated by pid) submission template.

    `predictions` must have columns [id_col, pred_col] with one row
    per unique player. `submission_template` is the sample_submission
    format (one row per test.csv row, pid repeated per season).
    """
    lookup = predictions.set_index(id_col)[pred_col]
    out = submission_template.copy()
    out[pred_col] = out[id_col].map(lookup)
    return out
