"""Season- and game-based splits.  (Both)  See docs/EVALUATION.md.

API (tests in tests/test_leakage.py expect split_by_season):

    check_splits_config(splits) -> None                    # raises ValueError if config is bad
    split_by_season(df, cfg) -> dict[str, pd.DataFrame]    # keys: train, val, holdout, test
    assert_games_whole(parts) -> None                      # raises if a game is in 2 splits
    split_summary(parts) -> pd.DataFrame                   # one row per split, for the paper

Uses cfg["splits"]. Split by game and season, never by event.
Every game_id must land in exactly one split.
Test split = test seasons AND game_date strictly after cfg["splits"]["freeze_date"].
"""

from __future__ import annotations

import pandas as pd

SPLIT_NAMES = ["train", "val", "holdout", "test"]

def check_splits_config(splits: dict) -> None:
    """Fail fast if cfg["splits"] is invalid, before touching any data
    
    - each of SPLIT_NAMES must be present
    - no season appears in two splits
    - seasons are in time order: train < val < holdout < test
    """
    # TODO: loop over pairs of splits, check set intersections are empty
    # TODO: check max(train) < min(val), etc. (season strings sort correctly, e.g., "2020-21" < "2021-22")
    # TODO: raise ValueError with a clear message
    raise NotImplementedError

def split_by_season(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Split the event table into {"train", "val", "holdout", "test"} by season.
    
    df needs columns: game_id, season, game_date
    Test split = test seasons AND game_date strictly after cfg["splits"]["freeze_date"]
    Rows from seasons in no split are dropped (with a warning, not silently)
    """
    # TODO: check_splits_config(cfg["splits"])
    # TODO: for each split name, keep rows whose season is in that split's list (df["season"].isin(...))
    # TODO: for "test", also filter game_date > pd.Timestamp(freeze_date)
    # TODO: warn if any seasons in df aren't in any split
    # TODO: assert_games_whole(parts)
    raise NotImplementedError

def assert_games_whole(parts: dict[str, pd.DataFrame]) -> None:
    """Every game_id appears in exactly one split, and each game has a single season.
    
    Catches a broken game_id (e.g., leading zeros lost) or a game tagged with two seasons
    """
    # TODO: collect the set of game_ids per split, check pairwise intersections are empty
    # TODO: within each split, groupby game_id -> season.nunique() should be 1
    raise NotImplementedError

def split_summary(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per split: n_games, n_events, first/last game_date, home win rate
    
    Goes into reports/tables/ for paper's data section
    """
    # TODO: per split -> game_id.nunique(), len(df), game_date.min()/max(), mean home_win per game
    raise NotImplementedError
