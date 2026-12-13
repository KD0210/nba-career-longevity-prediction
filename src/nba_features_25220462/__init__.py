"""
nba-features-25220462
Feature engineering package for the AT1 NBA Career Longevity Kaggle competition
(36120 Advanced Machine Learning Application).

Author: Kanishk Duggal 
"""

from .cleaning import parse_height, compute_age, clean_missing
from .features import add_efficiency_features, add_experience_features
from .aggregation import aggregate_by_player, broadcast_predictions

__version__ = "0.1.1"

__all__ = [
    "parse_height",
    "compute_age",
    "clean_missing",
    "add_efficiency_features",
    "add_experience_features",
    "aggregate_by_player",
    "broadcast_predictions",
]
