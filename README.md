# NBA Career Longevity Prediction (Imbalanced Classification)

Predicts whether a US college basketball player will have a **sustained NBA career (3+ seasons)** using only college statistics. It's built as a reusable, tested **Python package** plus four controlled modelling experiments.

> Individual Kaggle competition project, UTS 36120 Advanced Machine Learning Application (Spring 2026), graded High Distinction.

![AUPRC by experiment](images/auprc_by_experiment.png)

---

## Problem

NBA teams spend high draft picks and guaranteed contracts on college players, yet most never last in the league.
A model that **ranks prospects by their likelihood of a lasting career** helps scouts focus limited evaluation time on the most promising players.

The hard part is that **only 3.4% of players are positive**, so accuracy is meaningless: predicting "no" for everyone is 97% accurate and useless.
Every model is therefore judged on **AUPRC** (area under the precision-recall curve), plus **precision at 50% recall**, a practical scouting operating point.

## Approach

| Step | What I did |
|---|---|
| **Data** | 41,195 player-season rows covering 17,938 players and 60+ stats (efficiency ratings, shooting splits, recruiting rank, physical attributes). |
| **Player-level modelling** | The target is per *player*, but the data is per *season*. I aggregated seasons to one row per player (`aggregate_by_player`) and mapped predictions back onto every season row for submission (`broadcast_predictions`). |
| **Data-quality fix** | Some players had inconsistent labels across seasons. Averaging would create invalid labels such as 0.667, so the label is aggregated with `max`. This is covered by a unit test. |
| **Cleaning** | Height parsing (`6-8` → 80 inches), age at season start, structural zeros for shot types never attempted, and a sentinel value for unranked recruits instead of fake imputation. |
| **Feature engineering** | Per-minute production, usage-weighted efficiency, offence/defence balance, versatility, year-of-study and minutes per game. |
| **Validation** | Identical stratified 70/15/15 split for every experiment, so comparisons are fair. Class imbalance is handled with `scale_pos_weight`. |
| **Tuning** | `RandomizedSearchCV` scored directly on average precision (AUPRC). |

## Results

| # | Model | Val AUPRC | Test AUPRC | Precision @ 50% recall |
|---|---|---|---|---|
| 1 | Logistic Regression, mean aggregation | 0.412 | 0.474 | 0.317 |
| 2 | Logistic Regression, last-season aggregation | 0.392 | 0.498 | 0.287 |
| 3 | XGBoost + engineered features | **0.438** | 0.496 | 0.324 |
| 4 | XGBoost + engineered features, tuned | 0.437 | 0.495 | **0.346** |

*No-skill baseline: 0.034.*

**Key findings**
- The best models reach about **13× the no-skill baseline** on a heavily imbalanced target.
- **Tuning left overall AUPRC unchanged** (the difference is within noise, since there are only ~420 positive training players) but **lifted precision at 50% recall by 6.8%**, from 0.324 to 0.346. A single summary metric can hide a gain at the operating point the business actually uses.
- **Feature importance challenged my hypothesis.** Raw impact stats (`bpm`, `dporpag`), shot volume and recruiting rank mattered more than my engineered ratios. XGBoost's ability to use raw and partly-missing columns natively drove most of the improvement.
- **Ethics note:** recruiting rank is a strong predictor but can reflect socioeconomic access to exposure. Any real use should audit and test a variant that excludes it.

![Precision-recall curve](images/precision_recall_tuned_xgboost.png)

## The package: `nba-features-25220462`

The reusable cleaning, feature and aggregation logic is packaged, tested and [published on TestPyPI](https://test.pypi.org/project/nba-features-25220462/):

```bash
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ nba-features-25220462
```

```python
from nba_features_25220462 import (
    clean_missing, add_efficiency_features, add_experience_features,
    aggregate_by_player, broadcast_predictions,
)

train = clean_missing(train)
player_level = aggregate_by_player(train)          # one row per player
player_level = add_efficiency_features(player_level)
player_level = add_experience_features(player_level)
# ... fit model ...
submission = broadcast_predictions(preds, sample_submission)   # back to season rows
```

Run the tests (14 tests):

```bash
pip install -e ".[dev]"
pytest
```

## Repository structure

```
src/nba_features_25220462/   cleaning.py · features.py · aggregation.py
tests/                       unit tests for every module
notebooks/                   01 logistic baseline · 03 XGBoost + features · 04 tuned XGBoost
images/                      charts used in this README
```

The Experiment 2 notebook isn't included. Its results above come from my project report.

## Reproduce

The Kaggle competition data isn't redistributed. Place `train.csv`, `test.csv` and `sample_submission.csv` in `data/raw/`, then:

```bash
pip install -e .
pip install -r notebooks/requirements.txt
jupyter notebook notebooks/
```

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · seaborn · pytest · setuptools packaging · TestPyPI
