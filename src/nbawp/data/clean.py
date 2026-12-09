"""Raw PBP -> cleaned game-level event table.  (Chris)

AI attribution: possession inference (_infer_possession_home), the running-max score
cleaning (_clean_score_series), per-period foul counts, find_corrupt_games and the
file-vs-API season handling in main() were written or fixed with AI assistance (Claude),
then reviewed and tested by us.

THIS DOCSTRING IS THE SOURCE OF TRUTH FOR THE EVENT TABLE SCHEMA. Update it when columns change.

Output: data/processed/events.parquet, one row per event, sorted by (game_id, event_idx).

Columns:
    game_id            str    NBA.com game id (10 chars, leading zeros)
    season             str    e.g. "2023-24"
    game_date          date
    event_idx          int    0..n-1 order within game (source row order; actionNumber has dups)
    period             int    1-4, 5+ = OT
    seconds_remaining  float  seconds until the game's SCHEDULED end. Regulation: time left in
                              the current quarter + 720 per later quarter (2880 at tip, 0 at end
                              of Q4). OT: time left in the current OT period (300 -> 0), because
                              a tied game now ends when that period ends. Use with `period`.
    home_score         int    AFTER this event
    away_score         int    AFTER this event
    score_diff         int    home_score - away_score
    event_type         str    shot_made, shot_missed, free_throw, rebound, turnover, foul, timeout,
                              substitution, jump_ball, violation, instant_replay, ejection,
                              period, other
    team_side          str    "home" / "away" / "none" (team credited with the event)
    points             int    points scored on this event
    possession_home    int    who has the ball AFTER this event: +1 home, -1 away, 0 unknown
                              (start of each period until the first possession-deciding event).
                              Best effort, built only from this and earlier events (no lookahead).
    home_fouls, away_fouls        int  team fouls so far IN THIS PERIOD (reset each period: bonus)
    home_timeouts, away_timeouts  int  timeouts used so far in the game
    home_win           int    LABEL: 1 if home won the game (same for every event in a game)

Excluded: play-in games (no PBP in the shufinskiy files). 2019-20 bubble games are kept unless
data.drop_bubble_games is true (no real home court; label is still valid). Games whose source
score ever falls by more than data.max_score_drop points (corrupted rows; 20 games, ~0.2%, in
2018-19..2025-26) are excluded by find_corrupt_games.

Leakage notes: home_win and final scores must NEVER be used as features.

Run: python -m nbawp.data.clean --config configs/default.yaml
"""
import json
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

# Raw actionType (after .str.strip()) -> event_type.
EVENT_TYPES = {
    "Made Shot": "shot_made",
    "Missed Shot": "shot_missed",
    "Free Throw": "free_throw",
    "Rebound": "rebound",
    "Turnover": "turnover",
    "Foul": "foul",
    "Timeout": "timeout",
    "Substitution": "substitution",
    "Jump Ball": "jump_ball",
    "Violation": "violation",
    "Instant Replay": "instant_replay",
    "Ejection": "ejection",
    "period": "period",
    "": "other",
}

_CLOCK_RE = re.compile(r"^PT(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?$")

OUTPUT_COLUMNS = [
    "game_id",
    "event_idx",
    "period",
    "seconds_remaining",
    "home_score",
    "away_score",
    "score_diff",
    "points",
    "team_side",
    "event_type",
    "home_fouls",
    "away_fouls",
    "home_timeouts",
    "away_timeouts",
    "possession_home",
]


def parse_clock(clock: str, period: int) -> float:
    """'PT11M38.00S', period 1 -> 2858.0 (seconds left in regulation).
    OT rule: periods > 4 are 5-minute (300s) overtime periods with 0.0
    regulation seconds remaining (returns remaining seconds in the current OT period).
    """
    period_int = int(period)
    if clock is None or pd.isna(clock) or str(clock).strip() == "":
        rem_in_period = 0.0
    else:
        match = _CLOCK_RE.match(str(clock).strip())
        if not match:
            raise ValueError(f"Unrecognized clock format: {clock!r}")
        mins = float(match.group(1)) if match.group(1) is not None else 0.0
        secs = float(match.group(2)) if match.group(2) is not None else 0.0
        rem_in_period = mins * 60.0 + secs

    if period_int <= 4:
        full_quarters_after = max(0, 4 - period_int)
        return float(rem_in_period + full_quarters_after * 720.0)
    return float(rem_in_period)


def read_file_season(raw_dir: Path, start_year: int) -> pd.DataFrame:
    """Regular season + playoff CSVs from data/raw/shufinskiy, stacked. All columns as str."""
    shuf_dir = Path(raw_dir) / "shufinskiy"
    stems = [f"nbastatsv3_{start_year}", f"nbastatsv3_po_{start_year}"]
    frames: list[pd.DataFrame] = []

    for stem in stems:
        archive_path = shuf_dir / f"{stem}.tar.xz"
        if not archive_path.exists():
            raise FileNotFoundError(f"Missing archive: {archive_path}")

        with tarfile.open(archive_path, "r:xz") as tf:
            csv_members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".csv")]
            if not csv_members:
                raise ValueError(f"No CSV file found inside {archive_path}")
            for member in csv_members:
                extracted = tf.extractfile(member)
                if extracted is None:
                    raise ValueError(f"Could not extract {member.name} from {archive_path}")
                frames.append(pd.read_csv(extracted, dtype=str, keep_default_na=False))

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def read_api_season(raw_dir: Path, season: str) -> pd.DataFrame:
    """API seasons (always the test season): data/raw/<season>/<game_id>.json from download.py.
    Returns the same string columns as read_file_season, so clean_game works unchanged."""
    frames = []
    for path in sorted((Path(raw_dir) / season).glob("*.json")):
        game = json.loads(path.read_text(encoding="utf-8"))["game"]
        actions = pd.DataFrame(game["actions"]).astype(str).replace({"None": "", "nan": ""})
        actions["gameId"] = str(game["gameId"])
        frames.append(actions)
    if not frames:
        raise FileNotFoundError(f"No PBP JSON files in {Path(raw_dir) / season}")
    return pd.concat(frames, ignore_index=True)


def _clean_score_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
    numeric = pd.to_numeric(cleaned, errors="coerce")
    return numeric.ffill().fillna(0).astype(int)


_LAST_FT_RE = re.compile(r"(\d+) of (\d+)")


def _infer_possession_home(
    event_types: pd.Series,
    team_sides: pd.Series,
    sub_types: pd.Series,
    descriptions: pd.Series,
) -> pd.Series:
    """Who has the ball AFTER each event: +1 home, -1 away, 0 unknown.
    Only looks at the current and earlier events (no lookahead).

      shot_made              -> other team inbounds
      turnover               -> other team
      rebound (off or def)   -> rebounding team
      free_throw, last of a trip, made   -> other team
      free_throw, not last / technical   -> unchanged (shooting team keeps it / no change)
      free_throw, last, missed           -> unchanged until the rebound
      foul, offensive        -> other team (fouler was on offense)
      foul, other            -> unchanged (defense fouled; offense keeps the ball)
      period (start/end)     -> unknown
      everything else        -> unchanged
    """
    et = event_types.to_numpy()
    side = team_sides.to_numpy()
    sub = sub_types.fillna("").astype(str).str.lower().to_numpy()
    desc = descriptions.fillna("").astype(str).str.upper().to_numpy()

    out = np.zeros(len(et), dtype=int)
    current = 0
    for i in range(len(et)):
        s = 1 if side[i] == "home" else -1 if side[i] == "away" else 0
        e = et[i]
        if e == "period":
            current = 0
        elif s == 0:
            pass  # unattributed event: no information
        elif e in ("shot_made", "turnover"):
            current = -s
        elif e == "rebound":
            current = s
        elif e == "free_throw":
            m = _LAST_FT_RE.search(sub[i])
            is_last = bool(m) and m.group(1) == m.group(2)
            if is_last and "technical" not in sub[i] and not desc[i].startswith("MISS"):
                current = -s
        elif e == "foul" and "offensive" in sub[i]:
            current = -s
        out[i] = current
    return pd.Series(out, index=event_types.index, dtype=int)


def clean_game(actions: pd.DataFrame) -> pd.DataFrame:
    """One game's raw rows -> event table (no label, no season). Spec: tests/test_clean.py"""
    df = actions.reset_index(drop=True).copy()
    n = len(df)

    game_id_raw = df["gameId"].iloc[0] if "gameId" in df.columns and n > 0 else ""
    game_id = str(game_id_raw).strip().zfill(10)

    period_series = pd.to_numeric(df["period"], errors="raise").astype(int)
    clock_series = df["clock"] if "clock" in df.columns else pd.Series([""] * n)
    seconds_remaining = pd.Series(
        [parse_clock(clk, per) for clk, per in zip(clock_series, period_series)],
        index=df.index,
        dtype=float,
    )

    home_col = "scoreHome" if "scoreHome" in df.columns else "homeScore"
    away_col = "scoreAway" if "scoreAway" in df.columns else "awayScore"
    # Rows are occasionally out of order in the source, so a later row can carry an older,
    # lower score (e.g. 0022100298's end-of-period row says 114-118 after FTs made it
    # 114-120). A team's score never goes down, so take the running max: uses only rows
    # up to this one (no lookahead). Checked: final running max == official score for
    # every game 2018-19 to 2025-26.
    home_score = _clean_score_series(df[home_col]).cummax()
    away_score = _clean_score_series(df[away_col]).cummax()

    score_diff = home_score - away_score
    total_score = home_score + away_score
    points = total_score.diff().fillna(total_score).astype(int)

    loc_col = "location" if "location" in df.columns else "loc"
    raw_loc = df[loc_col].astype(str).str.strip().str.lower() if loc_col in df.columns else pd.Series([""] * n)
    team_side = np.select(
        [raw_loc == "h", raw_loc == "v"],
        ["home", "away"],
        default="none",
    )
    team_side_series = pd.Series(team_side, index=df.index, dtype=str)

    raw_action = df["actionType"].astype(str).str.strip() if "actionType" in df.columns else pd.Series([""] * n)
    event_type = raw_action.map(EVENT_TYPES).fillna("other")

    # Team fouls reset each period (that's what drives the bonus); timeouts are per game.
    is_foul = event_type == "foul"
    home_fouls = (is_foul & (team_side_series == "home")).groupby(period_series).cumsum().astype(int)
    away_fouls = (is_foul & (team_side_series == "away")).groupby(period_series).cumsum().astype(int)
    home_timeouts = ((event_type == "timeout") & (team_side_series == "home")).cumsum().astype(int)
    away_timeouts = ((event_type == "timeout") & (team_side_series == "away")).cumsum().astype(int)

    empty = pd.Series([""] * n, index=df.index)
    possession_home = _infer_possession_home(
        event_type,
        team_side_series,
        df["subType"] if "subType" in df.columns else empty,
        df["description"] if "description" in df.columns else empty,
    )

    out = pd.DataFrame(
        {
            "game_id": game_id,
            "event_idx": np.arange(n, dtype=int),
            "period": period_series,
            "seconds_remaining": seconds_remaining,
            "home_score": home_score,
            "away_score": away_score,
            "score_diff": score_diff,
            "points": points,
            "team_side": team_side_series,
            "event_type": event_type,
            "home_fouls": home_fouls,
            "away_fouls": away_fouls,
            "home_timeouts": home_timeouts,
            "away_timeouts": away_timeouts,
            "possession_home": possession_home,
        }
    )
    return out[OUTPUT_COLUMNS]


def add_labels(events: pd.DataFrame, games: pd.DataFrame, season: str) -> pd.DataFrame:
    """Join home_win (+ game_date) from games_<season>.parquet and set season.
    Drop play-in games (game_id[2] == '5'); there's no PBP for them."""
    df = events.copy()
    df["game_id"] = df["game_id"].astype(str).str.zfill(10)
    df = df[df["game_id"].str[2] != "5"].copy()

    game_cols = ["game_id", "home_win"] + (["game_date"] if "game_date" in games.columns else [])
    games_sub = games[game_cols].drop_duplicates(subset=["game_id"]).copy()
    games_sub["game_id"] = games_sub["game_id"].astype(str).str.zfill(10)

    merged = df.merge(games_sub, on="game_id", how="left", validate="many_to_one")
    if merged["home_win"].isna().any():
        missing_ids = merged.loc[merged["home_win"].isna(), "game_id"].unique().tolist()
        raise ValueError(f"Missing home_win label for game_ids: {missing_ids}")

    merged["home_win"] = merged["home_win"].astype(int)
    merged["season"] = season
    return merged


def check_season(events: pd.DataFrame, games: pd.DataFrame) -> None:
    """Fail loudly: every non-play-in game in the list has events, and the
    final score in events matches home_pts / away_pts."""
    g = games.copy()
    g["game_id"] = g["game_id"].astype(str).str.zfill(10)
    expected_games = g[g["game_id"].str[2] != "5"].copy()

    ev = events.copy()
    ev["game_id"] = ev["game_id"].astype(str).str.zfill(10)

    event_counts = ev.groupby("game_id").size()
    missing_games = [gid for gid in expected_games["game_id"] if event_counts.get(gid, 0) == 0]
    if missing_games:
        raise AssertionError(f"Games missing PBP events: {missing_games}")

    final_scores = (
        ev.sort_values(["game_id", "event_idx"])
        .groupby("game_id", as_index=False)
        .last()[["game_id", "home_score", "away_score"]]
    )
    check_df = expected_games.merge(final_scores, on="game_id", how="left")

    mismatches = check_df[
        (check_df["home_score"] != check_df["home_pts"])
        | (check_df["away_score"] != check_df["away_pts"])
    ]
    if not mismatches.empty:
        sample = mismatches[["game_id", "home_pts", "home_score", "away_pts", "away_score"]].to_dict("records")
        raise AssertionError(f"Final score mismatch for games: {sample[:5]}")


def find_corrupt_games(raw: pd.DataFrame, max_drop: int = 4) -> set[str]:
    """Game ids (10-char) whose recorded score ever FALLS by more than `max_drop` points.
    Real scores never fall. Drops of 1-4 come from rows listed slightly out of order (the
    running max in clean_game fixes those); bigger drops mean a corrupted row (e.g.
    0022200107 shows 105-100 at 9:38 of Q3) that the running max would carry forward,
    so those games are excluded rather than guessed at. Period rows are ignored (their
    scores are known to be stale). This is a data-quality filter on the score sequence
    only; it never looks at who won."""
    game_col = "gameId" if "gameId" in raw.columns else "GAME_ID"
    score_cols = [c for c in ("scoreHome", "scoreAway", "homeScore", "awayScore") if c in raw.columns]
    if raw.empty or not score_cols:
        return set()
    df = raw
    if "actionType" in raw.columns:
        df = raw[raw["actionType"].astype(str).str.strip() != "period"]
    gid = df[game_col].astype(str).str.zfill(10)
    worst = pd.Series(0.0, index=gid.unique())
    for col in score_cols:
        s = pd.to_numeric(df[col].replace({"": None, "None": None}), errors="coerce")
        keep = s.notna()
        s, g = s[keep], gid[keep]
        drop = (s.groupby(g, sort=False).cummax() - s).groupby(g).max()
        worst = worst.combine(drop.reindex(worst.index, fill_value=0), max)
    return set(worst[worst > max_drop].index)


def _season_to_start_year(season: str) -> int:
    # Handles formats like "2023-24" or "2023"
    return int(str(season).split("-")[0])


def main(cfg) -> None:
    data_cfg = cfg["data"] if isinstance(cfg, dict) else cfg.data
    raw_dir = Path(data_cfg["raw_dir"] if isinstance(data_cfg, dict) else getattr(data_cfg, "raw_dir", "data/raw"))
    processed_dir = Path(
        data_cfg["processed_dir"] if isinstance(data_cfg, dict) else getattr(data_cfg, "processed_dir", "data/processed")
    )
    seasons = list(data_cfg["seasons"] if isinstance(data_cfg, dict) else data_cfg.seasons)
    file_seasons = set(data_cfg.get("file_source_seasons", []))
    # The test season is only cleaned once its post-freeze games have been downloaded.
    test_season = data_cfg.get("test_season")
    if test_season and (raw_dir / test_season).is_dir():
        seasons.append(test_season)

    processed_dir.mkdir(parents=True, exist_ok=True)
    all_events: list[pd.DataFrame] = []

    for season in seasons:
        print(f"cleaning {season} ...", flush=True)
        if season in file_seasons:
            raw = read_file_season(raw_dir, _season_to_start_year(season))
        else:
            raw = read_api_season(raw_dir, season)

        game_col = "gameId" if "gameId" in raw.columns else "GAME_ID"
        bad_ids = find_corrupt_games(raw, int(data_cfg.get("max_score_drop", 4)))
        if bad_ids:
            print(f"  excluding {len(bad_ids)} games with corrupted score sequences: {sorted(bad_ids)}", flush=True)
            raw = raw[~raw[game_col].astype(str).str.zfill(10).isin(bad_ids)]
        game_frames = [clean_game(g) for _, g in raw.groupby(game_col, sort=False)]
        events = pd.concat(game_frames, ignore_index=True) if game_frames else pd.DataFrame(columns=OUTPUT_COLUMNS)

        games_path = processed_dir / f"games_{season}.parquet"
        games = pd.read_parquet(games_path)
        games = games[~games["game_id"].isin(bad_ids)]

        if season == "2019-20" and data_cfg.get("drop_bubble_games", False):
            # Orlando bubble: every game from the July 30, 2020 restart on (no home court).
            games = games[pd.to_datetime(games["game_date"]) < "2020-07-30"]
            events = events[events["game_id"].isin(games["game_id"])]

        events = add_labels(events, games, season)
        check_season(events, games)
        all_events.append(events)

    combined = (
        pd.concat(all_events, ignore_index=True)
        .sort_values(["game_id", "event_idx"])
        .reset_index(drop=True)
    )
    combined.to_parquet(processed_dir / "events.parquet", index=False)


if __name__ == "__main__":
    from nbawp.config import cli_config

    main(cli_config())

