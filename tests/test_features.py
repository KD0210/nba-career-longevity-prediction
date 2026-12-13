import numpy as np
import pandas as pd

from nba_features_25220462.features import add_efficiency_features, add_experience_features


def _sample_df():
    return pd.DataFrame(
        {
            "mp": [20.0, 0.0],
            "pts": [10.0, 5.0],
            "ast": [4.0, 1.0],
            "treb": [6.0, 2.0],
            "stl": [1.0, 0.0],
            "blk": [1.0, 0.0],
            "usg": [20.0, 0.0],
            "bpm": [5.0, -2.0],
            "obpm": [3.0, -1.0],
            "dbpm": [2.0, -1.0],
            "GP": [10, 5],
            "yr": ["Fr", "Sr"],
        }
    )


def test_add_efficiency_features_basic():
    df = add_efficiency_features(_sample_df())
    assert df.loc[0, "pts_per_min"] == 0.5
    assert df.loc[0, "stocks"] == 2.0


def test_add_efficiency_features_handles_zero_minutes():
    df = add_efficiency_features(_sample_df())
    # mp=0 -> per-minute stats should be NaN, not inf/divide-by-zero error
    assert np.isnan(df.loc[1, "pts_per_min"])


def test_add_experience_features_yr_ordinal():
    df = add_experience_features(_sample_df())
    assert df.loc[0, "yr_ordinal"] == 1
    assert df.loc[1, "yr_ordinal"] == 4


def test_add_experience_features_min_per_game():
    df = add_experience_features(_sample_df())
    assert df.loc[0, "min_per_game"] == 2.0
