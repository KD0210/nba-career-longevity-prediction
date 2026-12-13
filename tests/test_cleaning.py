import numpy as np
import pandas as pd

from nba_features_25220462.cleaning import parse_height, compute_age, clean_missing


def test_parse_height_valid():
    assert parse_height("6-8") == 80
    assert parse_height("5-11") == 71


def test_parse_height_missing():
    assert np.isnan(parse_height(np.nan))
    assert np.isnan(parse_height(None))


def test_compute_age_valid():
    age = compute_age("1997-10-15", 2020)
    assert 21 < age < 23


def test_compute_age_missing():
    assert np.isnan(compute_age(np.nan, 2020))
    assert np.isnan(compute_age("1997-10-15", np.nan))


def test_clean_missing_shot_detail_filled_with_zero():
    df = pd.DataFrame({"rimmade": [1.0, np.nan], "pts": [10, 20]})
    cleaned = clean_missing(df)
    assert cleaned["rimmade"].tolist() == [1.0, 0.0]


def test_clean_missing_rec_rank_sentinel():
    df = pd.DataFrame({"Rec Rank": [50.0, np.nan]})
    cleaned = clean_missing(df)
    assert cleaned["Rec Rank"].tolist() == [50.0, 999]


def test_clean_missing_categorical_unknown():
    df = pd.DataFrame({"yr": ["Fr", np.nan]})
    cleaned = clean_missing(df)
    assert cleaned["yr"].tolist() == ["Fr", "Unknown"]
