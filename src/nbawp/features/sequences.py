# AI attribution: module outline (function signatures and docstrings) from the AI-generated repo template (Claude); implementation by us.
"""Event table -> fixed-length sequences for the LSTM/transformer.  (David)

For each event t in a game, the input is the last `models.lstm.seq_len` events up to and
including t (left-padded + mask at game start); target is home_win.

Rules:
- Windows NEVER cross game boundaries.
- Categorical encoders (event_type, team_side) and numeric scalers fit on TRAIN seasons only.
- Keep feature groups addressable (score, time, event, possession, fouls/timeouts, elo)
  so eval/interpretability.py can permute one group at a time.

Batch format (must match models/lstm.py):
  x_num    float32 (L, F_num)   scaled numeric features
  x_event  int64   (L,)         event_type ids (0 = padding, 1 = unknown)
  mask     bool    (L,)         True = real event, False = padding
  y        float32 ()           home_win
  game_id  str
(DataLoader's default collate stacks these into (B, L, ...) batches.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Dataset
from nbawp.eval.splits import split_by_season
from pathlib import Path

PAD_ID = 0
UNK_ID = 1

# numeric feature groups --> columns; event type is its own group (goes to x_event, not x_num)
# column names follow clean.py docstring
FEATURE_GROUPS = {
    "score": ["score_diff", "points"],
    "time": ["seconds_remaining", "period"],
    "possession": ["possession_home", "team_side_num"],
    "fouls_timeouts": ["home_fouls", "away_fouls", "home_timeouts", "away_timeouts"],
    "elo": ["elo_diff_pre"]  
}

# this is the minimum set of columns needed to run the LSTM pipeline, in any order
REQUIRED_COLUMNS = [
    "game_id", "season", "game_date", "event_idx", "period", "seconds_remaining",
    "home_score", "away_score", "score_diff", "event_type", "team_side", "points",
    "possession_home", "home_fouls", "away_fouls", "home_timeouts", "away_timeouts",
    "home_win", "elo_diff_pre"
]

def attach_elo(events: pd.DataFrame, elo_path: str | Path) -> pd.DataFrame:
    """Add elo_diff_pre (pregame Elo, home - away) to every event from elo.parquet (elo.py)
    
    One rating per game, joined on game_id. Fails loudly if any game has no rating,
    so missing Elo can never silently become 0 after scaling
    """

    elo = pd.read_parquet(elo_path, columns=["game_id", "elo_diff_pre"])
    elo["game_id"] = elo["game_id"].astype(str).str.zfill(10)

    if elo["game_id"].duplicated().any():
        raise ValueError(f"{elo_path} has more than one row for some game_id")
    
    out = events.drop(columns=["elo_diff_pre"], errors="ignore").copy()
    out["game_id"] = out["game_id"].astype(str).str.zfill(10)
    out = out.merge(elo, on="game_id", how="left", validate="many_to_one")

    missing = out.loc[out["elo_diff_pre"].isna(), "game_id"].unique()
    if len(missing):
        raise ValueError(
            f"No elo rating for {len(missing)} games (e.g. {list(missing[:5])}; "
            "rerun features/elo.py on the same games"
        )
    
    return out

def find_elo_path(events_path: str | Path, elo_arg: str | None) -> Path | None:
    """--elo if given, else elo.parquet next to the events file (if it exists)."""
    if elo_arg:
        return Path(elo_arg)
    sibling = Path(events_path).parent / "elo.parquet"
    return sibling if sibling.exists() else None

def validate_events(events: pd.DataFrame, max_missing_frac: float = 0.0) -> None:
    """Check the event table matches the clean.py docstring before anything uses it
    
    Raises ValueError naming the problem and a few example game_ids.
    Call this first in make_loaders, before split_by_season
    
    max_missing_frac: allowed share of NaN per numeric feature column
    (e.g., 0.05 if possession_home is best-effort). 0 = none allowed
    """

    # 1. check required columns
    missing = [
        c for c in REQUIRED_COLUMNS
        if c not in events.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # check that event table is not empty
    if events.empty:
        raise ValueError(f"Event table is empty")
    
    if not 0 <= max_missing_frac <= 1:
        raise ValueError("max_missing_frac must be between 0 and 1")
    
    # 2. check that game_id is a string
    if (
        not pd.api.types.is_string_dtype(events["game_id"])
        or events["game_id"].isna().any()
        or not events["game_id"].map(
            lambda x: isinstance(x, str)
        ).all()
    ):
        raise ValueError(
        "game_id must contain non-missing strings"
      )
    
    # 3. check for duplicate events
    duplicates = events.duplicated(
        ["game_id", "event_idx"],
        keep=False
    )

    if duplicates.any():
        bad_games = (
            events.loc[duplicates, "game_id"]
            .unique()[:5]
        )

        raise ValueError(
            f"Duplicate event indices in games: {bad_games}"
        )
    
    # 4. check that home_win is binary
    invalid_labels = ~events["home_win"].isin([0, 1])

    if invalid_labels.any():
        bad_games = (
            events.loc[invalid_labels, "game_id"]
            .unique()[:5]
        )

        raise ValueError(
            f"Invalid home_win labels in games: {bad_games}"
        )
    
    # check that each game has one consistent outcome
    label_counts = (
        events.groupby("game_id")["home_win"].nunique()
    )

    invalid_games = label_counts[label_counts != 1]

    if not invalid_games.empty:
        raise ValueError(
            "Inconsistent home_win labels in games: "
            f"{invalid_games.index.tolist()[:5]}"
        )
    
    # 5. check that each game belongs to one season
    season_counts = (
        events.groupby("game_id")["season"]
        .nunique(dropna=False)
    )

    invalid_seasons = (
        events["season"].isna()
        | events["game_id"].isin(
            season_counts[season_counts != 1].index
        )
    )

    if invalid_seasons.any():
        bad_games = (
            events.loc[invalid_seasons, "game_id"]
            .unique()[:5]
        )

        raise ValueError(
            f"Missing or inconsistent seasons in games: {bad_games}"
        )
    
    # 6. check that game dates are valid
    dates = pd.to_datetime(
        events["game_date"],
        errors="coerce"
    )

    invalid_dates = dates.isna()

    if invalid_dates.any():
        bad_games = (
            events.loc[invalid_dates, "game_id"]
            .unique()[:5]
        )

        raise ValueError(
            f"Invalid game dates in games: {bad_games}"
        )
    
    # 7. check categorical values
    valid_team_sides = {"home", "away", "none"}

    invalid_sides = ~events["team_side"].isin(
        valid_team_sides
    )

    if invalid_sides.any():
        bad_games = (
            events.loc[invalid_sides, "game_id"]
            .unique()[:5]
        )

        raise ValueError(
            f"Invalid team_side values in games: {bad_games}"
        )
    
    missing_events = events["event_type"].isna()

    if missing_events.any():
        bad_games = (
            events.loc[missing_events, "game_id"]
            .unique()[:5]
        )

        raise ValueError(
            f"Missing event_type values in games: {bad_games}"
        )
    
    # 8. check missing numeric features
    for cols in FEATURE_GROUPS.values():
        for col in cols:
            
            # skip derived columns
            if col == "team_side_num":
                continue
            
            missing_mask = events[col].isna()
            frac = missing_mask.mean()

            if frac > max_missing_frac:
                bad_games = (
                    events.loc[missing_mask, "game_id"]
                    .unique()[:5]
                )
                
                raise ValueError(
                    f"Column '{col}' has {frac:.2%} missing values "
                    f"(max allowed: {max_missing_frac:.2%}). "
                    f"Example games: {bad_games}"
                )

# Derived Columns
# --> converts text columns like "team_side" into numbers the model can use
# --> sorts events into game order, using only each event's own row

def add_derived_columns(events: pd.DataFrame) -> pd.DataFrame:
    """Add numeric versions of categorical columns needed by FEATURE_GROUPS.
    
    team_side ("home" / "away" / "none") --> team_side_num (+1 / -1 / 0).
    Must use ONLY the event's own row (no future info, no final score)
    """
    
    events = events.copy()

    # convert team side into numeric values
    events["team_side_num"] = (
        events["team_side"]
        .map({"home": 1, "away": -1, "none": 0})
        .fillna(0)
    )

    # sort events into chronological order
    events = events.sort_values(
        ["game_id", "event_idx"]
    ).reset_index(drop=True)

    return events

# Preprocessor
# --> learns the event-type vocabulary and how to scale each numeric feature from training seasons only
# --> applies the same transformation to every other split afterwards

class SequencePreprocessor:
    """Event-type vocabulary + numeric means/stds, learned from training seasons only
    
    Keep attributes plain (dicts, lists, numpy arrays) so it pickles cleanly
    """

    def __init__(self, feature_groups: dict[str, list[str]] = FEATURE_GROUPS):
        self.feature_groups = {k: list(v) for k, v in feature_groups.items()}  # copy, so the global stays untouched
        self.num_cols: list[str] = []             # flattened in group order
        self.group_slices: dict[str, slice] = {}  # group -> columns in x_num
        self.event_vocab: dict[str, int] = {}     # event_type -> id (>= 2)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
      
    def fit(self, train_events: pd.DataFrame) -> "SequencePreprocessor":
        """Learn vocab + scaling from TRAIN events only"""
        
        # reset attributes in case fit is called again
        self.num_cols = []
        self.group_slices = {}

        # build numeric column list and group slices
        start = 0

        for group, cols in self.feature_groups.items():
            
            self.num_cols.extend(cols)

            stop = start + len(cols)

            self.group_slices[group] = slice(start, stop)

            start = stop

        # build event-type vocabulary
        event_types = sorted(
              train_events["event_type"].dropna().unique()
          )
        
        self.event_vocab = {
            event: i + 2
            for i, event in enumerate(event_types)
        }

        # extract numeric features
        x_num = train_events[self.num_cols].to_numpy(
            dtype=np.float64
        )

        # calculate training means and standard deviations
        self.mean = np.nanmean(x_num, axis=0)
        self.std = np.nanstd(x_num, axis=0)

        # handle columns containing only missing values
        self.mean = np.where(
            np.isfinite(self.mean),
            self.mean,
            0.00
        )

        # prevent division by zero or invalid scaling
        self.std = np.where(
            np.isfinite(self.std) & (self.std > 0),
            self.std,
            1.0
        )

        return self
    
    @property
    def n_event_types(self) -> int:
        """Size for nn.Embedding: vocab + PAD + UNK"""
        
        return len(self.event_vocab) + 2  # PAD_ID + UNK_ID
    
    def transform(self, events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (x_num float32 (N, F), x_event int64 (N,)) for every event row
        
        Unseen event types -> UNK_ID; missing numeric values -> decide + document (e.g., 0 after scaling)
        """
        
        # ensure preprocessor has been fitted
        if self.mean is None or self.std is None:
            raise ValueError("Preprocessor must be fitted first")
        
        # extract numeric features
        x_num = events[self.num_cols].to_numpy(
            dtype=np.float64
        )

        # standardize using training statistics
        x_num = (x_num - self.mean) / self.std

        # replace missing or invalid values with zero
        x_num = np.nan_to_num(
            x_num,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        ).astype(np.float32)

        # encode event types
        x_event = (
            events["event_type"]
            .map(self.event_vocab)
            .fillna(UNK_ID)
            .to_numpy(dtype=np.int64)
        )

        return x_num, x_event

# Dataset
# --> turn each event into one training example
# --> the last seq_len events of the same game, padded at the start, with a mask marking which rows are real

class GameSequenceDataset(Dataset):
    """One item per event; window = last seq_len events of the SAME game, left-padded"""

    def __init__(self, events: pd.DataFrame, pre: SequencePreprocessor, seq_len: int):
        
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        
        self.seq_len = seq_len

        # derive columns and sort events
        events = add_derived_columns(events)

        # transform numeric and categorical features
        x_num, x_event = pre.transform(events)

        self.games = []
        self.index = []

        # separate events by game
        for game_id, game in events.groupby(
            "game_id", 
            sort=False
        ):
            
            rows = game.index.to_numpy()

            # extract arrays for this game
            num_arr = x_num[rows]
            event_arr = x_event[rows]

            # ensure all events have the same game outcome
            if (
                game["home_win"].isna().any()
                or game["home_win"].nunique() != 1
            ):
                raise ValueError(
                    f"Inconsistent outcome for {game_id}"
                )
            
            home_win = float(game["home_win"].iloc[0])

            game_idx = len(self.games)

            self.games.append((
                str(game_id),
                num_arr,
                event_arr,
                home_win
            ))

            # one training example per event
            for t in range(len(game)):
                self.index.append((game_idx, t))
    
    def __len__(self) -> int:
        return len(self.index)
    
    def __getitem__(self, i: int) -> dict:
        """Window ending at event t of one game
        
        start = max(0, t- seq_len + 1)
        real = events[start : t + 1]
        
        Left-pad so the LAST row is event t
        """
        
        # identify the game and event position
        game_idx, t = self.index[i]

        game_id, num_arr, event_arr, home_win = (
            self.games[game_idx]
        )

        # determine window's starting position
        start = max(0, t - self.seq_len + 1)

        # extract events up to and including event t
        real_num = num_arr[start:t + 1]
        real_event = event_arr[start:t + 1]

        n = len(real_event)

        # number of numeric features
        n_features = num_arr.shape[1]

        # initialize padded arrays
        x_num = np.zeros(
            (self.seq_len, n_features),
            dtype=np.float32
        )

        x_event = np.full(
            self.seq_len,
            PAD_ID,
            dtype=np.int64
        )

        mask = np.zeros(
            self.seq_len,
            dtype=bool
        )

        # fill the last n positions with real events
        x_num[-n:] = real_num
        x_event[-n:] = real_event
        mask[-n:] = True

        return {
            "x_num": torch.from_numpy(x_num),
            "x_event": torch.from_numpy(x_event),
            "mask": torch.from_numpy(mask),
            "y": torch.tensor(
                home_win,
                dtype=torch.float32
            ),
            "game_id": game_id
        }
    
# Loaders
# --> splits data by season
# --> fits preprocessor on training data
# --> wraps each split in a pytorch DataLoader that feeds batches to the LSTM

def make_loaders(events: pd.DataFrame, cfg: dict):
    """Split by season, fit preprocessor on TRAIN only, return:
    (train_loader, val_loader, holdout_loader, preprocessor)
    """
   
    # validate data before processing
    validate_events(events)
    
    # split event data by season
    parts = split_by_season(events, cfg)
    
    # fit preprocessing on training data only
    train_events = add_derived_columns(parts["train"])

    if train_events.empty:
        raise ValueError("Training split is empty")
    
    pre = SequencePreprocessor().fit(train_events)

    # obtain LSTM config
    lstm_cfg = cfg["models"]["lstm"]

    seq_len = lstm_cfg["seq_len"]
    batch_size = lstm_cfg["batch_size"]

    # construct datasets
    train_dataset = GameSequenceDataset(
        parts["train"],
        pre,
        seq_len
    )

    val_dataset = GameSequenceDataset(
        parts["val"],
        pre,
        seq_len
    )

    holdout_dataset = GameSequenceDataset(
        parts["holdout"],
        pre,
        seq_len
    )

    # create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    holdout_loader = DataLoader(
        holdout_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return (
        train_loader,
        val_loader,
        holdout_loader,
        pre
    )

# Fake Data
# --> for testing the Dataset / DataLoader without real data
# --> contains same columns as the expected real table

def make_fake_events(n_games_per_season: int = 50, seasons=("2023-24", "2024-25", "2025-26"),
                     events_per_game: int = 120, seed: int = 340) -> pd.DataFrame:
    """Random-walk games with every column from the clean.py docstring + elo_diff_pre
    
    home_win should depend on the final score_diff so a model can learn something"""
    
    if events_per_game <= 0:
        raise ValueError("events_per_game must be positive")
    
    rng = np.random.default_rng(seed)

    rows = []

    event_types = [
        "shot",
        "rebound",
        "turnover",
        "foul",
        "timeout"
    ]

    for season in seasons:
        
        start_year = int(season[:4])

        season_start = pd.Timestamp(
            year=start_year,
            month=10,
            day=1
        )

        for g in range(n_games_per_season):
            
            game_id = f"{season}_{g:04d}"

            game_date = season_start + pd.Timedelta(
                days=int(rng.integers(0, 180))
            )

            # initialize game state
            home_score = 0
            away_score = 0

            home_fouls = 0
            away_fouls = 0

            home_timeouts = 7
            away_timeouts = 7

            # fixed pre-game Elo difference
            elo_diff_pre = float(rng.normal(0, 100))

            game_rows = []

            for t in range(events_per_game):
                
                # simulate event type and team
                event_type = rng.choice(event_types)

                team_side = rng.choice(
                    ["home", "away"]
                )

                points = 0

                # determine points scored
                if event_type == "shot":
                    
                    points = int(rng.choice(
                        [0, 1, 2, 3],
                        p=[0.45, 0.05, 0.35, 0.15]
                    ))

                    if team_side == "home":
                      home_score += points
                    else:
                      away_score += points

                # update fouls
                elif event_type == "foul":
                    
                    if team_side == "home":
                        home_fouls += 1
                    else:
                        away_fouls += 1

                # update timeouts
                elif event_type == "timeout":
                    
                    if team_side == "home":
                        home_timeouts = max(
                            0, home_timeouts - 1
                        )
                    else:
                        away_timeouts = max(
                            0, away_timeouts - 1
                        )

                # simulate game clock
                progress = t / max(events_per_game - 1, 1)

                seconds_remaining = 2880 * (1 - progress)

                period = min(
                    4,
                    int(progress * 4) + 1
                )

                # store event state
                game_rows.append({
                    "game_id": game_id,
                    "season": season,
                    "game_date": game_date,
                    "event_idx": t,
                    "event_type": str(event_type),
                    "team_side": str(team_side),
                    "points": points,
                    "home_score": home_score,
                    "away_score": away_score,
                    "score_diff": home_score - away_score,
                    "seconds_remaining": seconds_remaining,
                    "period": period,
                    "possession_home": int(
                        team_side == "home"
                    ),
                    "home_fouls": home_fouls,
                    "away_fouls": away_fouls,
                    "home_timeouts": home_timeouts,
                    "away_timeouts": away_timeouts,
                    "elo_diff_pre": elo_diff_pre,
                })

            # determine final winner
            if home_score == away_score:
                home_win = int(rng.integers(0, 2))
            else:
                home_win = int(home_score > away_score)

            # assign the same outcome to every game event
            for row in game_rows:
                row["home_win"] = home_win

            rows.extend(game_rows)
        
    return pd.DataFrame(rows)
