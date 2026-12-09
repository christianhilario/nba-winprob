# AI attribution: these spec tests were written with AI assistance (Claude).
"""Spec for Chris's nbawp.features.elo. Skips until compute_elo exists.

Expected API (matches tests/test_leakage.py::test_elo_uses_only_past_games):
    compute_elo(games, k=20, home_adv=100, season_carryover=0.75) -> DataFrame
        games: one row per game with game_id, game_date, season, home_team, away_team, home_win
        returns one row per game: game_id, home_elo_pre, away_elo_pre, elo_diff_pre
        elo_diff_pre = home_elo_pre - away_elo_pre   (home_adv is NOT added in; the models
        learn home advantage themselves, and the column stays a pure strength gap)
Every team starts at 1500. Standard Elo:
    expected_home = 1 / (1 + 10 ** (-(home_elo - away_elo + home_adv) / 400))
    home_elo += k * (home_win - expected_home);  away_elo -= the same amount
New season: every rating -> 1500 + season_carryover * (rating - 1500) before its first game.
"""
import numpy as np
import pandas as pd
import pytest

elo = pytest.importorskip("nbawp.features.elo")
compute_elo = getattr(elo, "compute_elo", None)
pytestmark = pytest.mark.skipif(compute_elo is None, reason="compute_elo not written yet")

COLS = ["game_id", "game_date", "season", "home_team", "away_team", "home_win"]


def _games(rows):
    df = pd.DataFrame(rows, columns=COLS)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def _expected_home(diff, home_adv=100):
    return 1 / (1 + 10 ** (-(diff + home_adv) / 400))


def test_output_shape_and_columns():
    g = _games([
        ("g1", "2023-10-24", "2023-24", "BOS", "NYK", 1),
        ("g2", "2023-10-25", "2023-24", "LAL", "DEN", 0),
    ])
    out = compute_elo(g)
    assert len(out) == 2 and set(out["game_id"]) == {"g1", "g2"}
    assert {"game_id", "home_elo_pre", "away_elo_pre", "elo_diff_pre"} <= set(out.columns)


def test_first_game_everyone_starts_at_1500():
    out = compute_elo(_games([("g1", "2023-10-24", "2023-24", "BOS", "NYK", 1)])).iloc[0]
    assert out["home_elo_pre"] == pytest.approx(1500)
    assert out["away_elo_pre"] == pytest.approx(1500)
    assert out["elo_diff_pre"] == pytest.approx(0)


def test_one_update_matches_formula():
    g = _games([
        ("g1", "2023-10-24", "2023-24", "BOS", "NYK", 1),   # BOS (home) wins
        ("g2", "2023-10-26", "2023-24", "BOS", "NYK", 0),
    ])
    out = compute_elo(g, k=20, home_adv=100).set_index("game_id")
    gain = 20 * (1 - _expected_home(0))                    # ~7.2 points
    assert out.loc["g2", "home_elo_pre"] == pytest.approx(1500 + gain)
    assert out.loc["g2", "away_elo_pre"] == pytest.approx(1500 - gain)
    assert out.loc["g2", "elo_diff_pre"] == pytest.approx(2 * gain)


def test_season_carryover_regresses_to_mean():
    g = _games([
        ("g1", "2023-04-01", "2022-23", "BOS", "NYK", 1),
        ("g2", "2023-10-24", "2023-24", "BOS", "NYK", 1),
    ])
    out = compute_elo(g, k=20, home_adv=100, season_carryover=0.75).set_index("game_id")
    gain = 20 * (1 - _expected_home(0))
    assert out.loc["g2", "home_elo_pre"] == pytest.approx(1500 + 0.75 * gain)
    assert out.loc["g2", "away_elo_pre"] == pytest.approx(1500 - 0.75 * gain)


def test_same_day_games_do_not_see_each_other():
    # BOS plays twice on one date (impossible in reality, but it pins down the rule):
    # both games must use BOS's rating from BEFORE that date.
    g = _games([
        ("g1", "2023-10-24", "2023-24", "BOS", "NYK", 1),
        ("g2", "2023-10-24", "2023-24", "BOS", "LAL", 1),
    ])
    out = compute_elo(g).set_index("game_id")
    assert out.loc["g2", "home_elo_pre"] == pytest.approx(1500)


def test_input_order_does_not_matter():
    rows = [
        ("g1", "2023-10-24", "2023-24", "BOS", "NYK", 1),
        ("g2", "2023-10-26", "2023-24", "NYK", "LAL", 0),
        ("g3", "2023-10-28", "2023-24", "LAL", "BOS", 1),
    ]
    a = compute_elo(_games(rows)).set_index("game_id").sort_index()
    b = compute_elo(_games(rows[::-1])).set_index("game_id").sort_index()
    assert np.allclose(a["elo_diff_pre"], b["elo_diff_pre"])
