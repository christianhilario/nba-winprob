# AI attribution: module outline (function signatures and docstrings) from the AI-generated repo template (Claude); implementation by us.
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

import warnings
import pandas as pd

SPLIT_NAMES = ["train", "val", "holdout", "test"]

def check_splits_config(splits: dict) -> None:
    """Fail fast if cfg["splits"] is invalid, before touching any data
    
    - each of SPLIT_NAMES must be present
    - no season appears in two splits
    - seasons are in time order: train < val < holdout < test
    """
    # check that all required splits exist
    for name in SPLIT_NAMES:
        if name not in splits:
            raise ValueError(f"Missing split: {name}")
        
        if not splits[name]:
            raise ValueError(f"Empty split: {name}")
    
    # check for overlapping seasons
    for i, name_a in enumerate(SPLIT_NAMES):
        for name_b in SPLIT_NAMES[i + 1:]:
            overlap = set(splits[name_a]) & set(splits[name_b])

            if overlap:
                raise ValueError(
                    f"{name_a} and {name_b} overlap: {overlap}"
                )
    
    # check chronological order
    for i in range(len(SPLIT_NAMES) - 1):
        current = SPLIT_NAMES[i]
        following = SPLIT_NAMES[i + 1]

        if max(splits[current]) >= min(splits[following]):
            raise ValueError(
                f"{current} must occur before {following}"
            )

def split_by_season(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Split the event table into {"train", "val", "holdout", "test"} by season.
    
    df needs columns: game_id, season, game_date
    Test split = test seasons AND game_date strictly after cfg["splits"]["freeze_date"]
    Rows from seasons in no split are dropped (with a warning, not silently)
    """
    splits = cfg["splits"]

    check_splits_config(splits)

    parts = {}

    # collect all configured seasons
    configured_seasons = set()

    for name in SPLIT_NAMES:
        configured_seasons.update(splits[name])

    # warn if any seasons in df are not in the config
    unknown_seasons = set(df["season"].unique()) - configured_seasons

    if unknown_seasons:
        warnings.warn(
            f"Dropping unconfigured seasons: {unknown_seasons}",
            stacklevel=2
        )

    # split event table by season
    for name in SPLIT_NAMES:
        mask = df["season"].isin(splits[name])

        # apply freeze date to test set
        if name == "test":
            freeze_date = pd.Timestamp(splits["freeze_date"])

            mask = mask & (
                pd.to_datetime(df["game_date"]) > freeze_date
            )
        
        parts[name] = df.loc[mask].copy()

    # ensure no game appears in multiple splits
    assert_games_whole(parts)

    return parts

def assert_games_whole(parts: dict[str, pd.DataFrame]) -> None:
    """Every game_id appears in exactly one split, and each game has a single season.
    
    Catches a broken game_id (e.g., leading zeros lost) or a game tagged with two seasons
    """
    game_sets = {}

    for name, df in parts.items():
        game_sets[name] = set(df["game_id"])

        # check that each game belongs to one season
        season_counts = df.groupby("game_id")["season"].nunique()

        invalid_games = season_counts[season_counts != 1]

        if not invalid_games.empty:
            raise ValueError(
                f"Games in {name} have inconsistent seasons: "
                f"{invalid_games.index.tolist()}"
            )
        
    # check for overlapping games between splits
    names = list(parts.keys())

    for i, name_a in enumerate(names):
        for name_b in names[i + 1:]:
            overlap = game_sets[name_a] & game_sets[name_b]

            if overlap:
                raise ValueError(
                    f"Games overlap between {name_a} and "
                    f"{name_b}: {overlap}"
                )

def split_summary(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per split: n_games, n_events, first/last game_date, home win rate
    
    Goes into reports/tables/ for paper's data section
    """
    rows = []

    for name, df in parts.items():
        dates = pd.to_datetime(df["game_date"])

        # get one outcome per game
        game_outcomes = df.groupby("game_id")["home_win"].first()

        rows.append({
            "split": name,
            "n_games": df["game_id"].nunique(),
            "n_events": len(df),
            "first_game_date": dates.min(),
            "last_game_date": dates.max(),
            "home_win_rate": game_outcomes.mean()
        })

    return pd.DataFrame(rows)
    
