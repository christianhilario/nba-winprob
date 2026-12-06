# AI attribution: these spec tests were written with AI assistance (Claude).
"""Spec for Chris's nbawp.data.clean. Tests skip until each function exists.

Expected API (rename freely; just update the getattr names below):
    parse_clock(clock: str, period: int) -> float
        seconds left in REGULATION. "PT11M38.00S" in period 1 -> 11*60+38 + 3*720 = 2858.
        OT convention is yours to pick + document; tests only require OT values >= 0.
    clean_game(actions: pd.DataFrame) -> pd.DataFrame
        actions = raw PlayByPlayV3 rows for ONE game, as strings (CSV read with dtype=str,
        or the JSON "actions" list -> DataFrame). Returns the event table columns from the
        clean.py docstring, except the label (home_win) and season, which are joined later.

Real-data checks at the bottom run only if data/processed + data/raw/shufinskiy exist.
"""
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

clean = pytest.importorskip("nbawp.data.clean")
parse_clock = getattr(clean, "parse_clock", None)
clean_game = getattr(clean, "clean_game", None)

needs_parse_clock = pytest.mark.skipif(parse_clock is None, reason="parse_clock not written yet")
needs_clean_game = pytest.mark.skipif(clean_game is None, reason="clean_game not written yet")


# ---------- parse_clock ----------

@needs_parse_clock
@pytest.mark.parametrize(
    "clock,period,expected",
    [
        ("PT12M00.00S", 1, 2880.0),   # tip-off
        ("PT11M38.00S", 1, 2858.0),
        ("PT05M30.50S", 2, 1770.5),   # fractional seconds kept
        ("PT00M00.00S", 4, 0.0),      # end of regulation
        ("PT00M03.70S", 4, 3.7),
    ],
)
def test_parse_clock_regulation(clock, period, expected):
    assert parse_clock(clock, period) == pytest.approx(expected)


@needs_parse_clock
@pytest.mark.parametrize("clock,period", [("PT05M00.00S", 5), ("PT00M00.00S", 6)])
def test_parse_clock_overtime_is_nonnegative(clock, period):
    v = parse_clock(clock, period)
    assert np.isfinite(v) and v >= 0


# ---------- clean_game on a tiny synthetic game ----------

COLS = ["gameId", "actionNumber", "clock", "period", "location",
        "scoreHome", "scoreAway", "actionType", "subType", "description"]

# Mirrors real quirks: blank scores as "" AND NaN, duplicate actionNumber,
# trailing-space actionType variants, unattributed rows (location NaN).
TOY = [
    ("22400001", "1", "PT12M00.00S", "1", np.nan, np.nan, np.nan, "period", "start", "Start of 1st Period"),
    ("22400001", "2", "PT11M50.00S", "1", "h", "2", "0", "Made Shot", "Layup", "Brown 2' Layup (2 PTS)"),
    ("22400001", "3", "PT11M40.00S", "1", "v", "", "", "Missed Shot", "Jump Shot", "MISS Young 3PT"),
    ("22400001", "3", "PT11M39.00S", "1", "h", np.nan, np.nan, "Rebound", "Unknown", "Tatum REBOUND"),  # dup actionNumber
    ("22400001", "4", "PT11M30.00S", "1", "h", np.nan, np.nan, "Foul", "Personal", "Tatum P.FOUL"),
    ("22400001", "5", "PT11M30.00S", "1", "v", "2", "1", "Free Throw", "1 of 2", "Young Free Throw 1 of 2 (1 PTS)"),
    ("22400001", "6", "PT11M20.00S", "1", np.nan, np.nan, np.nan, "Instant Replay ", "Challenge", "Replay"),
    ("22400001", "7", "PT11M10.00S", "1", np.nan, np.nan, np.nan, "Instant Replay", "Challenge", "Replay"),
    ("22400001", "8", "PT11M00.00S", "1", "v", "2", "4", "Made Shot", "Jump Shot", "Young 3PT (3 PTS)"),
    ("22400001", "9", "PT10M50.00S", "1", "v", np.nan, np.nan, "Timeout", "Regular", "HAWKS Timeout"),
]


@pytest.fixture
def toy_events():
    raw = pd.DataFrame(TOY, columns=COLS)
    return clean_game(raw).reset_index(drop=True)


@needs_clean_game
def test_one_row_per_action_in_order(toy_events):
    # Duplicate actionNumber must NOT drop or merge rows; order = source order.
    assert len(toy_events) == len(TOY)
    assert toy_events["event_idx"].tolist() == list(range(len(TOY)))


@needs_clean_game
def test_game_id_zero_padded(toy_events):
    assert (toy_events["game_id"] == "0022400001").all()


@needs_clean_game
def test_scores_forward_filled_from_zero(toy_events):
    assert toy_events["home_score"].tolist() == [0, 2, 2, 2, 2, 2, 2, 2, 2, 2]
    assert toy_events["away_score"].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 4, 4]
    assert (toy_events["score_diff"] == toy_events["home_score"] - toy_events["away_score"]).all()


@needs_clean_game
def test_points_per_event(toy_events):
    assert toy_events["points"].tolist() == [0, 2, 0, 0, 0, 1, 0, 0, 3, 0]


@needs_clean_game
def test_team_side_mapping(toy_events):
    assert toy_events["team_side"].tolist() == [
        "none", "home", "away", "home", "home", "away", "none", "none", "away", "away"]


@needs_clean_game
def test_event_type_normalized(toy_events):
    et = toy_events["event_type"]
    assert et.iloc[1] == "shot_made" and et.iloc[2] == "shot_missed"
    assert et.iloc[3] == "rebound" and et.iloc[4] == "foul" and et.iloc[9] == "timeout"
    # "Instant Replay " and "Instant Replay" must become the SAME category
    assert et.iloc[6] == et.iloc[7]
    assert not et.isna().any()


@needs_clean_game
def test_running_foul_and_timeout_counts(toy_events):
    assert toy_events["home_fouls"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    assert toy_events["away_fouls"].iloc[-1] == 0
    assert toy_events["away_timeouts"].iloc[-1] == 1
    assert toy_events["home_timeouts"].iloc[-1] == 0


@needs_clean_game
def test_possession_after_each_event(toy_events):
    # +1 home / -1 away / 0 unknown, meaning who has the ball AFTER the event:
    # period start -> 0; home make -> away ball; away miss -> unchanged; home rebound -> home;
    # home personal foul (defensive) -> unchanged; away FT 1 of 2 -> unchanged; away make -> home.
    assert toy_events["possession_home"].tolist() == [0, -1, -1, 1, 1, 1, 1, 1, 1, 1]
    assert pd.api.types.is_integer_dtype(toy_events["possession_home"])


@needs_clean_game
def test_possession_free_throw_and_offensive_foul():
    rows = [
        ("22400002", "1", "PT10M00.00S", "1", "h", "", "", "Rebound", "Unknown", "Brown REBOUND"),
        ("22400002", "2", "PT09M50.00S", "1", "v", "", "", "Foul", "Personal", "Young P.FOUL"),
        ("22400002", "3", "PT09M50.00S", "1", "h", "1", "0", "Free Throw", "Free Throw 1 of 2", "Brown Free Throw 1 of 2 (1 PTS)"),
        ("22400002", "4", "PT09M50.00S", "1", "h", "2", "0", "Free Throw", "Free Throw 2 of 2", "Brown Free Throw 2 of 2 (2 PTS)"),
        ("22400002", "5", "PT09M40.00S", "1", "v", "", "", "Foul", "Offensive", "Young OFF.FOUL"),
        ("22400002", "6", "PT09M30.00S", "1", "v", "", "", "Free Throw", "Free Throw 1 of 1", "MISS Young Free Throw 1 of 1"),
    ]
    ev = clean_game(pd.DataFrame(rows, columns=COLS))
    # rebound -> home; away defensive foul -> unchanged; FT 1 of 2 -> unchanged;
    # made FT 2 of 2 -> away; away offensive foul -> home; missed last FT -> unchanged
    assert ev["possession_home"].tolist() == [1, 1, 1, -1, 1, 1]


@needs_clean_game
def test_out_of_order_stale_score_never_lowers_score():
    # Real case 0022100298: end-of-period row placed after the last FTs, with an old score.
    # Scores only go up, so the running max keeps 114-120.
    rows = [
        ("22100298", "629", "PT00M00.70S", "4", "v", "114", "119", "Free Throw", "Free Throw 1 of 2", "FT"),
        ("22100298", "630", "PT00M00.70S", "4", "v", "114", "120", "Free Throw", "Free Throw 2 of 2", "FT"),
        ("22100298", "626", "PT00M00.00S", "4", np.nan, "114", "118", "period", "end", "End of 4th Period"),
    ]
    ev = clean_game(pd.DataFrame(rows, columns=COLS))
    assert (ev["home_score"].iloc[-1], ev["away_score"].iloc[-1]) == (114, 120)
    assert ev["points"].iloc[-1] == 0


@needs_clean_game
def test_fouls_reset_each_period():
    rows = [
        ("22400003", "1", "PT01M00.00S", "1", "h", "", "", "Foul", "Personal", "foul"),
        ("22400003", "2", "PT00M00.00S", "1", np.nan, "", "", "period", "end", "End of 1st"),
        ("22400003", "3", "PT12M00.00S", "2", np.nan, "", "", "period", "start", "Start of 2nd"),
        ("22400003", "4", "PT11M00.00S", "2", "h", "", "", "Foul", "Personal", "foul"),
    ]
    ev = clean_game(pd.DataFrame(rows, columns=COLS))
    assert ev["home_fouls"].tolist() == [1, 1, 0, 1]


@needs_clean_game
def test_seconds_remaining_regulation(toy_events):
    assert toy_events["seconds_remaining"].iloc[0] == pytest.approx(2880.0)
    assert toy_events["seconds_remaining"].is_monotonic_decreasing


@needs_clean_game
def test_no_label_or_final_score_columns(toy_events):
    # Leakage guard (Rule 1): clean_game must not attach outcome info.
    leaky = {"home_win", "home_pts", "away_pts", "final_home_score", "final_away_score"}
    assert not leaky & set(toy_events.columns)


# ---------- real data (skipped if not downloaded) ----------

SHUF = Path("data/raw/shufinskiy/nbastatsv3_2024.tar.xz")
GAMES = Path("data/processed/games_2024-25.parquet")


@needs_clean_game
@pytest.mark.skipif(not (SHUF.exists() and GAMES.exists()), reason="2024-25 data not downloaded")
def test_real_games_final_score_matches_game_list():
    with tarfile.open(SHUF, "r:xz") as t:
        raw = pd.read_csv(t.extractfile(t.getmembers()[0]), dtype=str)
    games = pd.read_parquet(GAMES).set_index("game_id")
    first_ids = raw["gameId"].drop_duplicates().head(25)
    for gid in first_ids:
        ev = clean_game(raw[raw["gameId"] == gid])
        g = games.loc[str(gid).zfill(10)]
        assert (ev["home_score"].iloc[-1], ev["away_score"].iloc[-1]) == (g["home_pts"], g["away_pts"]), gid
        assert ev["home_score"].is_monotonic_increasing and ev["away_score"].is_monotonic_increasing, gid


def test_find_corrupt_games_flags_big_score_drops_only():
    raw = pd.DataFrame({
        "gameId": ["1"] * 4 + ["2"] * 4,
        "actionType": ["2pt", "2pt", "period", "2pt"] * 2,
        # game 1: 2 -> 4 -> (stale period row 0) -> 3: drop of 1 is noise, period row ignored
        # game 2: 2 -> 40 -> 4 -> 6: drop of 36 means a corrupted row
        "scoreHome": ["2", "4", "0", "3", "2", "40", "", "4"],
        "scoreAway": ["0"] * 8,
    })
    assert clean.find_corrupt_games(raw, max_drop=4) == {"0000000002"}
