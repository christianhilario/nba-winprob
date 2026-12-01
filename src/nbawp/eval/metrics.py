"""Metrics + subsets.  (Both)  See docs/EVALUATION.md.

API (tests in tests/test_metrics.py expect the first four names):

    log_loss(y, p, weights=None) -> float
    brier(y, p, weights=None) -> float
    game_weights(game_ids) -> np.ndarray                 # each game sums to 1
    skill_vs_baseline(ll_model, ll_baseline) -> float    # 1 - ll_model / ll_baseline

    contested_mask(p_baseline, band) -> bool array       # band from score+time LR ONLY
    close_late_mask(df, margin) -> bool array
    early_game_mask(df) -> bool array
    not_garbage_mask(df, seconds=120, margin=10) -> bool array

    calibration_table(y, p, bins, weights=None) -> DataFrame
    ece(table) -> float

    per_game_means(values, game_ids) -> np.ndarray       # one value per game
    bootstrap_ci(game_values, reps, seed, alpha=0.05) -> (lo, hi)
    paired_bootstrap_diff(game_values_a, game_values_b, reps, seed, alpha=0.05) -> (diff, lo, hi)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-15 # to avoid log(0) in log_loss and brier

# Core Scores 
# --> measures how good each model's win probabilities are overall
# --> skill score shows how much better a model does than the simple score+time baseline

def log_loss(y, p, weights=None) -> float:
    """Binary cross-entropy, optionally weighted
    
    y: 0/1 labels (home_win)
    p: predicted P(home win)
    weights: per-event weights or None
    
    Returns sum(w * loss) / sum(w); plain mean when weights is None
    Must match sklearn.metrics.log_loss when unweighted
    """
    # TODO: convert y, p to float arrays
    # TODO: clip p to [EPS, 1-EPS] so log(0) can't happen
    # TODO: per-event loss = -(y*log p + (1-y)*log(1-p))
    # TODO: (weighted) mean
    raise NotImplementedError

def brier(y, p, weights=None) -> float:
    """Mean squared error between p and y, optionally weighted
    0 = perfect
    0.25 = coin flip
    """
    # TODO: same structure as log_loss, with (p - y)**2 (no clipping needed)
    raise NotImplementedError

def game_weights(game_ids) -> np.ndarray:
    """Per-event weights such that every game's events sum to 1"""
    # TODO: np.unique(..., return_inverse=True, return_counts=True)
    # TODO: weight for an event = 1 / (number of events in its game)
    raise NotImplementedError

def skill_vs_baseline(ll_model: float, ll_baseline: float) -> float:
    """1 - ll_model / ll_baseline
    > 0 means model beats the score + time LR baseline
    """
    # TODO
    raise NotImplementedError

# Subsets (each returns a bool array aligned with the event rows)
# --> re-scores the models only on the uncertain moments (close games, early games, contested states)

def contested_mask(p_baseline, band=(0.25, 0.75)) -> np.ndarray:
    """Events where the score + time LR baseline predicts inside 'band' (inclusive),
    p_baseline must come from the score + time baseline, not from the model being scored
    """
    # TODO: lo <= p_baseline <= hi
    raise NotImplementedError

def close_late_mask(df: pd.DataFrame, margin: int = 5) -> np.ndarray:
    """Q4 or OT (period >= 4) with |score_diff| <= margin"""
    # TODO: use df['period'], df['score_diff']
    raise NotImplementedError

def early_game_mask(df: pd.DataFrame) -> np.ndarray:
    """Q1-Q2 only (period <= 2)"""
    # TODO
    raise NotImplementedError

def not_garbage_mask(df: pd.DataFrame, seconds: float = 120, margin: int = 10) -> np.ndarray:
    """True for events to KEEP: drop events with < 'seconds' left  and |score_diff| >= margin,
    Depends on how clean.py defines seconds_remaining in OT 
    """
    # TODO: garbage = late (period >= 4 and seconds_remaining < seconds) & blowout (|diff| >= margin)
    # TODO: return ~garbage
    raise NotImplementedError

# Calibration
# --> checks whether probabilities can be taken literally
# --> e.g., when model says 70%, home team should win about 70% of the time

def calibration_table(y, p, bins: int = 10, weights=None) -> pd.DataFrame:
    """One row per probability bin:
    columns bin, mean_p, mean_y, n (or weight sum)
    """
    # TODO: edges = np.linspace(0, 1, bins + 1)
    # TODO: pd.cut(p, edges, include_lowest=True)
    # TODO: groupby bin -> (weighted) mean p, mean y, count; decide: keep or drop empty bins
    raise NotImplementedError

def ece(table: pd.DataFrame) -> float:
    """Expected calibration error: sum over bins of (n_bin / N) * |mean_p - mean_y|"""
    # TODO
    raise NotImplementedError

# Bootstrap over GAMES (not events)
# --> resamples whole games over and over to put CIs on each score
# --> tells whether a gap between two models is real or just luck if games are in the test set

def per_game_means(values, game_ids) -> np.ndarray:
    """Collapse per-event values (e.g. per-event log loss) to one mean per game,
    bootstrap this vector, not the event table: fast, and a game drawn twice counts twice
    """
    # TODO: np.unique(..., return_inverse=True, return_counts=True)
    # TODO: np.bincount(inverse, weights=values) / counts
    raise NotImplementedError

def bootstrap_ci(game_values, reps: int = 1000, seed: int = 340, alpha: float = 0.05):
    """Percentile CI for the mean of per-game values. Returns (lo, hi)"""
    # TODO: rng = np.random.default_rng(seed)
    # TODO: each rep: draw len(game_values) indices WITH replacement, take the mean
    # TODO: percentiles at 100*alpha/2 and 100*(1 - alpha/2)
    raise NotImplementedError

def paired_bootstrap_diff(game_values_a, game_values_b, reps: int = 1000, seed: int = 340,
                          alpha: float = 0.05):
    """CI for mean(a) - mean(b)
    e.g., LSTM log loss - LR log loss, per game.
    Same game, same order; each rep uses the SAME resampled indices for a and b,
    returns (observed_diff, lo, hi); CI excluding 0 --> significant difference
    """
    # TODO: assert same length
    # TODO: same loop as bootstrap_ci, but on (a - b)
    raise NotImplementedError
