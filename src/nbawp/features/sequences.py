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

# Derived Columns
# --> converts text columns like "team_side" into numbers the model can use
# --> sorts events into game order, using only each event's own row

def add_derived_columns(events: pd.DataFrame) -> pd.DataFrame:
    """Add numeric versions of categorical columns needed by FEATURE_GROUPS.
    
    team_side ("home" / "away" / "none") --> team_side_num (+1 / -1 / 0).
    Must use ONLY the event's own row (no future info, no final score)
    """
    # TODO: copy events, map team_side -> team_side_num
    # TODO: sort by (game_id, event_idx) so windows are in game order
    raise NotImplementedError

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
        # TODO: build num_cols by concatenating feature_groups' column lists
        # TODO: build group_slices (start/stop index of each group inside num_cols)
        # TODO: event_vocab: sorted unique train event_types -> ids starting with 2
        # TODO: mean/std per num_col from train; replace std == 0 with 1
        raise NotImplementedError
    
    @property
    def n_event_types(self) -> int:
        """Size for nn.Embedding: vocab + PAD + UNK"""
        # TODO
        raise NotImplementedError
    
    def transform(self, events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (x_num float32 (N, F), x_event int64 (N,)) for every event row
        
        Unseen event types -> UNK_ID; missing numeric values -> decide + document (e.g., 0 after scaling)
        """
        # TODO: assert self.mean is not None (fit first)
        # TODO: scale num_cols with train mean/std
        # TODO: map event_type to ids using event_vocab, default UNK_ID
        raise NotImplementedError

# Dataset
# --> turn each event into one training example
# --> the last seq_len events of the same game, padded at the start, with a mask marking which rows are real

class GameSequenceDataset(Dataset):
    """One item per event; window = last seq_len events of the SAME game, left-padded"""

    def __init__(self, events: pd.DataFrame, pre: SequencePreprocessor, seq_len: int):
        # TODO: events = add_derived_columns(events) if needed
        # TODO: x_num, x_event = pre.transform(events)
        # TODO: split arrays per game (use game boundaries from the sorted game_id column):
        #           self.games = list of (game_id, num_arr, event_arr, home_win)
        # TODO: self.index = list of (game_idx, t) for every event t in every game
        self.seq_len = seq_len
        raise NotImplementedError
    
    def __len__(self) -> int:
        # TODO
        raise NotImplementedError
    
    def __getitem__(self, i: int) -> dict:
        """Window ending at event t of one game
        
        start = max(0, t- seq_len + 1)
        real = events[start : t + 1]
        
        Left-pad so the LAST row is event t
        """
        # TODO: look up (game_idx, t) in self.index
        # TODO: x_num zeros (seq_len, F), fill last n rows with real numeric rows
        # TODO: x_event zeros (seq_len,) as PAD_ID, fill last n
        # TODO: mask zeros bool (seq_len,), last n = True
        # TODO: return dict(x_num=..., x_event=..., mask=..., y=..., game_id=...) as torch tensors
        raise NotImplementedError
    
# Loaders
# --> splits data by season
# --> fits preprocessor on training data
# --> wraps each split in a pytorch DataLoader that feeds batches to the LSTM

def make_loaders(events: pd.DataFrame, cfg: dict):
    """Split by season, fit preprocessor on TRAIN only, return:
    (train_loader, val_loader, holdout_loader, preprocessor)
    """
    # TODO: parts = split_by_season(events, cfg)    (from nbawp.eval.splits)
    # TODO: pre = SequencePreprocessor().fit(add_derived_columns(parts["train"]))
    # TODO: build GameSequenceDataset for train / val / holdout with cfg["models"]["lstm"]["seq_len"]
    # TODO: DataLoader(train, batch_size, shuffle=True); val/holdout shuffle=False
    # TODO: do NOT build the test loader here -- test is touched once, after freezing
    raise NotImplementedError

# Fake Data
# --> for testing the Dataset / DataLoader without real data
# --> contains same columns as the expected real table

def make_fake_events(n_games_per_season: int = 50, seasons=("2023-24", "2024-25", "2025-26"),
                     events_per_game: int = 120, seed: int = 340) -> pd.DataFrame:
    """Random-walk games with every column from the clean.py docstring + elo_diff_pre
    
    home_win should depend on the final score_diff so a model can learn something"""
    # TODO: per game: random event_type, team_side, points; cumulative home/away scores
    # TODO: seconds_remaining counting down, period from time, running fouls/timeouts
    # TODO: home_win = final score_diff > 0 (break ties randomly); same value on every row
    raise NotImplementedError
