# AI attribution: these spec tests were written with AI assistance (Claude).
"""Spec for Chris's nbawp.features.snapshot (no data files needed)."""
import numpy as np
import pandas as pd
import pytest

snap = pytest.importorskip("nbawp.features.snapshot")

CFG = {"features": {
    "snapshot": ["score_diff", "seconds_remaining", "period", "possession_home", "home_fouls",
                 "away_fouls", "home_timeouts", "away_timeouts", "elo_diff_pre"],
    "trend_window_events": 2,
}}


def _game(gid, home, away, home_win, elo):
    n = len(home)
    return pd.DataFrame({
        "game_id": gid, "season": "2023-24", "event_idx": range(n), "period": 1,
        "seconds_remaining": np.linspace(2880, 2800, n), "home_score": home, "away_score": away,
        "score_diff": np.array(home) - np.array(away), "possession_home": 1,
        "home_fouls": 0, "away_fouls": 0, "home_timeouts": 0, "away_timeouts": 0,
        "home_win": home_win, "elo_diff_pre": elo,
    })


@pytest.fixture
def events():
    # game A: diff 0, 2, -1, 2 ; game B starts fresh (trends must not carry over from A)
    a = _game("A", [0, 2, 2, 5], [0, 0, 3, 3], 1, 50.0)
    b = _game("B", [0, 0, 2], [0, 3, 3], 0, -20.0)
    return pd.concat([a, b], ignore_index=True)


def test_trend_features_within_game(events):
    out = snap.add_trend_features(events, window=2).reset_index(drop=True)
    a, b = out[out.game_id == "A"], out[out.game_id == "B"]
    assert a["home_points_last_n"].tolist() == [0, 2, 2, 3]
    assert a["away_points_last_n"].tolist() == [0, 0, 3, 3]
    assert a["diff_change_last_n"].tolist() == [0, 2, -1, 0]
    # first rows of game B must not see game A's last events
    assert b["home_points_last_n"].tolist() == [0, 0, 2]
    assert b["away_points_last_n"].tolist() == [0, 3, 3]
    assert b["diff_change_last_n"].tolist() == [0, -3, -1]


def test_no_lookahead(events):
    base = snap.add_trend_features(events, window=2)
    changed = events.copy()
    changed.loc[(changed.game_id == "A") & (changed.event_idx == 3), ["home_score", "score_diff"]] = [40, 37]
    after = snap.add_trend_features(changed, window=2)
    early = (events.game_id == "A") & (events.event_idx < 3)
    cols = ["home_points_last_n", "away_points_last_n", "diff_change_last_n"]
    assert np.allclose(base.loc[early, cols].to_numpy(float), after.loc[early, cols].to_numpy(float))


def test_interaction(events):
    out = snap.add_interactions(events)
    expected = events["score_diff"] / np.sqrt(events["seconds_remaining"] + 1)
    assert np.allclose(out["score_diff_per_sqrt_time"], expected)


def test_build_snapshot_shapes_and_no_leakage(events):
    X, y, g, s = snap.build_snapshot(events, CFG)
    assert len(X) == len(y) == len(g) == len(s) == len(events)
    assert not snap.LEAKY_COLUMNS & set(X.columns)
    assert not X.isna().any().any()
    assert list(y) == events["home_win"].tolist()


def test_baseline_is_score_and_time_only(events):
    X, *_ = snap.build_snapshot(events, CFG, baseline=True)
    assert list(X.columns) == snap.BASELINE_FEATURES


def test_drop_score_ablation_removes_every_score_feature(events):
    X, *_ = snap.build_snapshot(events, CFG, drop_score=True)
    assert not set(snap.FEATURE_GROUPS["score"]) & set(X.columns)
    assert "seconds_remaining" in X.columns


def test_drop_elo_ablation(events):
    X, *_ = snap.build_snapshot(events, CFG, drop_elo=True)
    assert "elo_diff_pre" not in X.columns


def test_groups_cover_exactly_the_columns(events):
    X, *_ = snap.build_snapshot(events, CFG, drop_elo=True)
    groups = snap.groups_for(list(X.columns))
    flat = [c for cols in groups.values() for c in cols]
    assert sorted(flat) == sorted(X.columns)       # every column in exactly one group
    assert "elo" not in groups or not groups["elo"]
