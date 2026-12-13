import pandas as pd

from nba_features_25220462.aggregation import aggregate_by_player, broadcast_predictions


def test_aggregate_by_player_collapses_seasons():
    df = pd.DataFrame(
        {
            "pid": [1, 1, 2],
            "year": [2018, 2019, 2019],
            "pts": [10.0, 20.0, 5.0],
            "team": ["A", "A", "B"],
        }
    )
    agg = aggregate_by_player(df)
    assert len(agg) == 2
    row1 = agg[agg.pid == 1].iloc[0]
    assert row1["pts"] == 15.0
    assert row1["n_seasons"] == 2


def test_aggregate_by_player_label_uses_max_not_mean():
    # A player with an inconsistent per-season label (data quality artefact)
    # must end up with a clean binary label (via max), not a fractional mean.
    df = pd.DataFrame(
        {
            "pid": [1, 1, 1, 2],
            "year": [2017, 2018, 2019, 2019],
            "pts": [5.0, 6.0, 7.0, 3.0],
            "label": [0, 1, 1, 0],
        }
    )
    agg = aggregate_by_player(df)
    row1 = agg[agg.pid == 1].iloc[0]
    assert row1["label"] == 1  # max(0,1,1) = 1, not mean = 0.667
    assert row1["label"] in (0, 1)
    row2 = agg[agg.pid == 2].iloc[0]
    assert row2["label"] == 0


def test_broadcast_predictions_maps_by_pid():
    predictions = pd.DataFrame({"pid": [1, 2], "label": [0.9, 0.1]})
    submission_template = pd.DataFrame({"pid": [1, 1, 2]})
    out = broadcast_predictions(predictions, submission_template)
    assert out["label"].tolist() == [0.9, 0.9, 0.1]
