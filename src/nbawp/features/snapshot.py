"""Per-event snapshot features for LR + GBM.  (Chris)

Input: events.parquet + elo.parquet. Output: feature matrix X + label y + game_id + season.

Ideas:
- config features.snapshot columns
- recent-trend features over last `features.trend_window_events` events
  (e.g. points run, change in score_diff) — rolling must be grouped by game_id!
- interaction: score_diff / sqrt(seconds_remaining + 1)  (makes LR less handicapped)

Keep a flag to DROP score_diff-derived features for the ablation the prof asked about.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# The score+time baseline (the reference model every "skill vs baseline" number uses).
# Includes score_diff / sqrt(seconds_remaining + 1): the standard Brownian-motion
# win-probability model (Stern 1994), so a lead counts for more as time runs out.
# Still uses ONLY score and time; without it a plain LR baseline is too easy to beat.
BASELINE_FEATURES = ["score_diff", "seconds_remaining", "score_diff_per_sqrt_time"]

# Engineered columns this module adds (names are yours to change; keep FEATURE_GROUPS in sync).
INTERACTION_FEATURES = ["score_diff_per_sqrt_time"]
TREND_FEATURES = ["diff_change_last_n", "home_points_last_n", "away_points_last_n"]

# Same group names as David's sequences.FEATURE_GROUPS, so the feature-importance figure
# compares LR / GBM / LSTM group by group. Trend + interaction features go in the group
# they describe (all score-based ones -> "score").
FEATURE_GROUPS = {
    "score": ["score_diff", *INTERACTION_FEATURES, *TREND_FEATURES],
    "time": ["seconds_remaining", "period"],
    "possession": ["possession_home"],
    "fouls_timeouts": ["home_fouls", "away_fouls", "home_timeouts", "away_timeouts"],
    "elo": ["elo_diff_pre"],
}

# Outcome info: must never appear in X (Rule 1).
LEAKY_COLUMNS = {"home_win", "home_pts", "away_pts"}


def _get_cfg_section(cfg, key: str, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def load_events(processed_dir: Path) -> pd.DataFrame:
    """events.parquet merged with elo.parquet on game_id (validate many_to_one).
    Fail loudly if any event is missing elo_diff_pre."""
    base_dir = Path(processed_dir)
    events = pd.read_parquet(base_dir / "events.parquet").copy()
    elo = pd.read_parquet(base_dir / "elo.parquet").copy()

    events["game_id"] = events["game_id"].astype(str).str.zfill(10)
    elo["game_id"] = elo["game_id"].astype(str).str.zfill(10)

    merged = events.merge(elo, on="game_id", how="left", validate="many_to_one")
    if "elo_diff_pre" not in merged.columns or merged["elo_diff_pre"].isna().any():
        missing_count = (
            int(merged["elo_diff_pre"].isna().sum())
            if "elo_diff_pre" in merged.columns
            else len(merged)
        )
        missing_games = (
            merged.loc[merged["elo_diff_pre"].isna(), "game_id"].unique().tolist()
            if "elo_diff_pre" in merged.columns
            else []
        )
        raise ValueError(
            f"Missing elo_diff_pre for {missing_count} events across games: {missing_games[:10]}"
        )

    return merged


def add_interactions(events: pd.DataFrame) -> pd.DataFrame:
    """score_diff / sqrt(seconds_remaining + 1): a lead matters more as time runs out,
    which LR can't learn from the two raw columns alone."""
    df = events.copy()
    denom = np.sqrt(np.maximum(df["seconds_remaining"].astype(float) + 1.0, 1e-12))
    df["score_diff_per_sqrt_time"] = df["score_diff"].astype(float) / denom
    return df


def add_trend_features(events: pd.DataFrame, window: int) -> pd.DataFrame:
    """Recent-trend features over the last `window` events of the SAME game.
- diff_change_last_n: score_diff now minus score_diff `window` events ago; before
  tip-off score_diff counts as 0, so early rows compare against 0-0
- home_points_last_n / away_points_last_n: points each team scored in that window
    Rules: groupby("game_id") so windows never cross games; only current + past rows
    (rolling / shift look backward, never forward). Events must be sorted by
    (game_id, event_idx) first."""
    df = events.copy()
    if df.empty:
        for col in TREND_FEATURES:
            df[col] = pd.Series(dtype=float)
        return df

    df = df.sort_values(["game_id", "event_idx"], kind="mergesort").reset_index(drop=True)
    w = max(1, int(window))

    grouped_diff = df.groupby("game_id", sort=False)["score_diff"]
    prior_diff = grouped_diff.shift(w)
    df["diff_change_last_n"] = (
        df["score_diff"].astype(float) - prior_diff.fillna(0).astype(float)
    )

    home_pts_step = (
        df.groupby("game_id", sort=False)["home_score"]
        .diff()
        .fillna(df["home_score"])
        .clip(lower=0)
        .astype(float)
    )
    away_pts_step = (
        df.groupby("game_id", sort=False)["away_score"]
        .diff()
        .fillna(df["away_score"])
        .clip(lower=0)
        .astype(float)
    )

    df["_home_pts_step"] = home_pts_step
    df["_away_pts_step"] = away_pts_step

    df["home_points_last_n"] = (
        df.groupby("game_id", sort=False)["_home_pts_step"]
        .rolling(window=w, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
        .astype(float)
    )
    df["away_points_last_n"] = (
        df.groupby("game_id", sort=False)["_away_pts_step"]
        .rolling(window=w, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
        .astype(float)
    )

    return df.drop(columns=["_home_pts_step", "_away_pts_step"])


def feature_columns(cfg, drop_score: bool = False, drop_elo: bool = False) -> list[str]:
    """The X columns: config features.snapshot + INTERACTION_FEATURES + TREND_FEATURES.
    drop_score=True removes every column in FEATURE_GROUPS["score"] (prof's ablation);
    drop_elo=True removes elo_diff_pre (the +/- Elo ablation in Table 3)."""
    feat_cfg = _get_cfg_section(cfg, "features", {})
    snapshot_cols = list(_get_cfg_section(feat_cfg, "snapshot", []) or [])

    cols: list[str] = []
    for c in [*snapshot_cols, *INTERACTION_FEATURES, *TREND_FEATURES]:
        if c not in cols and c not in LEAKY_COLUMNS:
            cols.append(c)

    if drop_score:
        score_cols = set(FEATURE_GROUPS.get("score", []))
        cols = [c for c in cols if c not in score_cols]

    if drop_elo:
        elo_cols = set(FEATURE_GROUPS.get("elo", ["elo_diff_pre"]))
        cols = [c for c in cols if c not in elo_cols]

    return cols


def build_snapshot(
    events: pd.DataFrame,
    cfg,
    drop_score: bool = False,
    drop_elo: bool = False,
    baseline: bool = False,
):
    """-> (X, y, game_ids, seasons). baseline=True -> X = BASELINE_FEATURES only.
    Assert no LEAKY_COLUMNS in X and no NaN."""
    feat_cfg = _get_cfg_section(cfg, "features", {})
    window = int(_get_cfg_section(feat_cfg, "trend_window_events", 10))

    df = add_interactions(events)
    df = add_trend_features(df, window=window)

    if baseline:
        cols = list(BASELINE_FEATURES)
        if drop_score:
            score_cols = set(FEATURE_GROUPS.get("score", []))
            cols = [c for c in cols if c not in score_cols]
        if drop_elo:
            elo_cols = set(FEATURE_GROUPS.get("elo", ["elo_diff_pre"]))
            cols = [c for c in cols if c not in elo_cols]
    else:
        cols = feature_columns(cfg, drop_score=drop_score, drop_elo=drop_elo)

    assert not (set(cols) & LEAKY_COLUMNS), f"Leaky columns found in feature list: {set(cols) & LEAKY_COLUMNS}"

    X = df[cols].copy()
    if "possession_home" in X.columns:
        X["possession_home"] = X["possession_home"].fillna(0).astype(float)

    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(float)

    assert not (set(X.columns) & LEAKY_COLUMNS), f"Leaky columns found in X: {set(X.columns) & LEAKY_COLUMNS}"
    assert not X.isna().any().any(), f"NaN values found in X columns: {X.columns[X.isna().any()].tolist()}"

    y = df["home_win"].astype(int).reset_index(drop=True)
    game_ids = df["game_id"].astype(str).reset_index(drop=True)
    seasons = df["season"].astype(str).reset_index(drop=True)
    X = X.reset_index(drop=True)

    return X, y, game_ids, seasons


def groups_for(columns: list[str]) -> dict[str, list[str]]:
    """FEATURE_GROUPS limited to the columns actually in X (after any ablation),
    in the shape interpretability.snapshot_group_importance expects."""
    col_set = set(columns)
    filtered: dict[str, list[str]] = {}
    for group_name, group_cols in FEATURE_GROUPS.items():
        present = [c for c in group_cols if c in col_set]
        if present:
            filtered[group_name] = present
    return filtered


def main(cfg) -> None:
    data_cfg = _get_cfg_section(cfg, "data", {})
    processed_dir = Path(_get_cfg_section(data_cfg, "processed_dir", "data/processed"))

    events = load_events(processed_dir)
    X, y, game_ids, seasons = build_snapshot(events, cfg)

    print(f"X shape: {X.shape}, y shape: {y.shape}, games: {game_ids.nunique()}, seasons: {seasons.unique().tolist()}")
    print("Columns:", list(X.columns))
    print(X.describe().T[["count", "mean", "std", "min", "max"]])


if __name__ == "__main__":
    from nbawp.config import cli_config

    main(cli_config())