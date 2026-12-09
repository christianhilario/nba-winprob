# AI attribution: module outline (function signatures and docstrings) from the AI-generated repo template (Claude); implementation by us.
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
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)

    p = np.clip(p, EPS, 1 - EPS) # avoid log(0)

    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))

    return float(np.average(loss, weights=weights))

def brier(y, p, weights=None) -> float:
    """Mean squared error between p and y, optionally weighted
    0 = perfect
    0.25 = coin flip
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)

    loss = (p - y) ** 2

    return float(np.average(loss, weights=weights))

def game_weights(game_ids) -> np.ndarray:
    """Per-event weights such that every game's events sum to 1"""
    _, inverse, counts = np.unique(
        game_ids,
        return_inverse=True,
        return_counts=True
    )

    return 1.0 / counts[inverse]

def skill_vs_baseline(ll_model: float, ll_baseline: float) -> float:
    """1 - ll_model / ll_baseline
    > 0 means model beats the score + time LR baseline
    """
    return 1 - ll_model / ll_baseline

# Subsets (each returns a bool array aligned with the event rows)
# --> re-scores the models only on the uncertain moments (close games, early games, contested states)

def contested_mask(p_baseline, band=(0.25, 0.75)) -> np.ndarray:
    """Events where the score + time LR baseline predicts inside 'band' (inclusive),
    p_baseline must come from the score + time baseline, not from the model being scored
    """
    p_baseline = np.asarray(p_baseline, dtype=float)
    lo, hi = band

    return (p_baseline >= lo) & (p_baseline <= hi)

def close_late_mask(df: pd.DataFrame, margin: int = 5) -> np.ndarray:
    """Q4 or OT (period >= 4) with |score_diff| <= margin"""
    return(
        (df["period"] >= 4) &
        (df["score_diff"].abs() <= margin)
    ).to_numpy()

def early_game_mask(df: pd.DataFrame) -> np.ndarray:
    """Q1-Q2 only (period <= 2)"""
    return (df["period"] <= 2).to_numpy()

def not_garbage_mask(df: pd.DataFrame, seconds: float = 120, margin: int = 10) -> np.ndarray:
    """True for events to KEEP: drop events with < 'seconds' left  and |score_diff| >= margin,
    Depends on how clean.py defines seconds_remaining in OT 
    """
    late = (
        (df["period"] >= 4) &
        (df["seconds_remaining"] < seconds)
    )

    blowout = df["score_diff"].abs() >= margin

    garbage = late & blowout

    return (~garbage).to_numpy()

# Calibration
# --> checks whether probabilities can be taken literally
# --> e.g., when model says 70%, home team should win about 70% of the time

def calibration_table(y, p, bins: int = 10, weights=None) -> pd.DataFrame:
    """One row per probability bin:
    columns bin, mean_p, mean_y, n (or weight sum)
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)

    if weights is None:
        weights = np.ones(len(y))
    else:
        weights = np.asarray(weights, dtype=float)

    edges = np.linspace(0, 1, bins + 1)

    df = pd.DataFrame({
        "bin": pd.cut(p, edges, include_lowest=True),
        "weighted_p": p * weights,
        "weighted_y": y * weights,
        "weight": weights
    })

    table = df.groupby("bin", observed=True).agg(
        sum_p=("weighted_p", "sum"),
        sum_y=("weighted_y", "sum"),
        n=("weight", "sum")
    ).reset_index()

    table = table[table["n"] > 0].copy()  # drop empty bins

    table["mean_p"] = table["sum_p"] / table["n"]
    table["mean_y"] = table["sum_y"] / table["n"]

    return table[["bin", "mean_p", "mean_y", "n"]]

def ece(table: pd.DataFrame) -> float:
    """Expected calibration error: sum over bins of (n_bin / N) * |mean_p - mean_y|"""
    n = table["n"]

    error = (
        table["mean_p"] - table["mean_y"]
    ).abs()

    return float(np.average(error, weights=n))

# Bootstrap over GAMES (not events)
# --> resamples whole games over and over to put CIs on each score
# --> tells whether a gap between two models is real or just luck if games are in the test set

def per_game_means(values, game_ids) -> np.ndarray:
    """Collapse per-event values (e.g. per-event log loss) to one mean per game,
    bootstrap this vector, not the event table: fast, and a game drawn twice counts twice
    """
    values = np.asarray(values, dtype=float)

    _, inverse, counts = np.unique(
        game_ids,
        return_inverse=True,
        return_counts=True
    )

    sums = np.bincount(inverse, weights=values)

    return sums / counts

def bootstrap_ci(game_values, reps: int = 1000, seed: int = 340, alpha: float = 0.05):
    """Percentile CI for the mean of per-game values. Returns (lo, hi)"""
    game_values = np.asarray(game_values, dtype=float)
    
    rng = np.random.default_rng(seed)
    n = len(game_values)

    means = np.empty(reps)

    for i in range(reps):
        sample = rng.choice(
            game_values,
            size=n,
            replace=True
        )

        means[i] = np.mean(sample)

    lo, hi = np.percentile(
        means,
        [100 * alpha / 2, 100 * (1 - alpha / 2)]
    )

    return float(lo), float(hi)

def paired_bootstrap_diff(game_values_a, game_values_b, reps: int = 1000, seed: int = 340,
                          alpha: float = 0.05):
    """CI for mean(a) - mean(b)
    e.g., LSTM log loss - LR log loss, per game.
    Same game, same order; each rep uses the SAME resampled indices for a and b,
    returns (observed_diff, lo, hi); CI excluding 0 --> significant difference
    """
    a = np.asarray(game_values_a, dtype=float)
    b = np.asarray(game_values_b, dtype=float)

    assert len(a) == len(b), "Games must match"

    differences = a - b

    observed_diff = float(np.mean(differences))

    lo, hi = bootstrap_ci(
        differences,
        reps=reps,
        seed=seed,
        alpha=alpha
    )

    return observed_diff, lo, hi
