"""Download raw play-by-play + game results from NBA.com via nba_api.  (Chris)

AI attribution: the retry/backoff logic in _fetch_pbp, the atomic .tmp write in
download_pbp, the per-season game-list loop in main() and the CLI flags were written with
AI assistance (Claude), then reviewed and tested by us.

Writes one cached file per game to data/raw/<season>/<game_id>.json so reruns skip
what's already downloaded. Sleep `data.request_sleep_sec` between calls.

Useful nba_api endpoints to look at:
- nba_api.stats.endpoints.leaguegamefinder  -> list of games + results per season
- nba_api.stats.endpoints.playbyplayv3      -> event log for one game_id

Run: python -m nbawp.data.download --config configs/default.yaml
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from nba_api.stats.endpoints import leaguegamefinder, playbyplayv3

# Seconds to wait before each retry when NBA.com drops/throttles a request.
RETRY_WAITS = (5, 30, 120)
REQUEST_TIMEOUT = 30


def _fetch_pbp(game_id: str) -> dict:
    """One PlayByPlayV3 request, retried with growing waits on network errors.
    Raises after the last retry so the run stops (rerun resumes from the cache)."""
    for attempt, wait in enumerate((0, *RETRY_WAITS)):
        if wait:
            print(f"  retry {attempt}/{len(RETRY_WAITS)} for {game_id} in {wait}s", flush=True)
            time.sleep(wait)
        try:
            return playbyplayv3.PlayByPlayV3(game_id=game_id, timeout=REQUEST_TIMEOUT).get_dict()
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            last_err = e
    raise last_err


def build_game_list(raw: pd.DataFrame) -> pd.DataFrame:
    """2 rows per game (LeagueGameFinder) -> 1 row per game. Spec: tests/test_game_list.py"""
    if raw.empty:
        return pd.DataFrame(
            columns=[
                "game_id",
                "game_date",
                "season_id",
                "home_team_id",
                "home_team",
                "home_pts",
                "away_team_id",
                "away_team",
                "away_pts",
                "neutral_site",
                "home_win",
            ]
        )

    df = raw.copy()
    df["GAME_ID"] = df["GAME_ID"].astype(str).str.zfill(10)
    df["TEAM_ABBREVIATION"] = df["TEAM_ABBREVIATION"].astype(str).str.strip()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    # Keep completed games with a recorded outcome ("W" / "L")
    completed_mask = df["WL"].isin(["W", "L"])
    df = df[completed_mask].copy()

    parts = df["MATCHUP"].astype(str).str.split(r" vs\. | @ ", regex=True, expand=True)
    is_vs = df["MATCHUP"].astype(str).str.contains(" vs. ", regex=False)
    home_abbr = np.where(is_vs, df["TEAM_ABBREVIATION"], parts[1].astype(str).str.strip())
    is_home = df["TEAM_ABBREVIATION"] == home_abbr
    df["_is_home"] = is_home
    df["_is_win"] = df["WL"] == "W"

    # Validate per game: 2 rows, 1 home team, 1 winner
    for game_id, grp in df.groupby("GAME_ID", sort=False):
        if len(grp) != 2:
            raise ValueError(f"Expected 2 rows for game_id={game_id}, got {len(grp)}")
        if grp["_is_home"].sum() != 1:
            raise ValueError(f"Expected exactly 1 home row for game_id={game_id}")
        if grp["_is_win"].sum() != 1:
            raise ValueError(f"Expected exactly 1 winning row for game_id={game_id}")

    home_df = (
        df[df["_is_home"]]
        .rename(
            columns={
                "GAME_ID": "game_id",
                "GAME_DATE": "game_date",
                "SEASON_ID": "season_id",
                "TEAM_ID": "home_team_id",
                "TEAM_ABBREVIATION": "home_team",
                "PTS": "home_pts",
                "_is_win": "home_win",
            }
        )[["game_id", "game_date", "season_id", "home_team_id", "home_team", "home_pts", "home_win"]]
    )

    away_df = (
        df[~df["_is_home"]]
        .rename(
            columns={
                "GAME_ID": "game_id",
                "TEAM_ID": "away_team_id",
                "TEAM_ABBREVIATION": "away_team",
                "PTS": "away_pts",
            }
        )[["game_id", "away_team_id", "away_team", "away_pts"]]
    )

    games = home_df.merge(away_df, on="game_id", how="inner")

    # Neutral-site heuristic: neither team's matchup string shows a true home/away split
    # (in standard NBA matchups, one row uses " vs. " and the opponent uses " @ ").
    matchup_modes = df.groupby("GAME_ID")["MATCHUP"].apply(
        lambda s: s.str.contains(" vs. ", regex=False).sum() == 0
        or s.str.contains(" @ ", regex=False).sum() == 0
    )
    games["neutral_site"] = games["game_id"].map(matchup_modes).fillna(False).astype(bool)
    games["home_win"] = games["home_win"].astype(bool)

    return games.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def fetch_games(season: str, season_types: list[str], sleep_sec: float) -> pd.DataFrame:
    """Call LeagueGameFinder once per season type, return all rows stacked."""
    frames = []
    for season_type in season_types:
        resp = leaguegamefinder.LeagueGameFinder(
            season_nullable=season,
            season_type_nullable=season_type,
            league_id_nullable="00",
            player_or_team_abbreviation="T",
        )
        frames.extend(f for f in resp.get_data_frames()[:1] if not f.empty)
        time.sleep(sleep_sec)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def download_pbp(game_ids, season: str, raw_dir: Path, sleep_sec: float) -> None:
    """Save each game's PlayByPlayV3 JSON to raw_dir/season/game_id.json, skipping cached games."""
    season_dir = Path(raw_dir) / season
    season_dir.mkdir(parents=True, exist_ok=True)

    for raw_gid in game_ids:
        game_id = str(raw_gid).zfill(10)
        out_path = season_dir / f"{game_id}.json"
        if out_path.exists():
            continue

        payload = _fetch_pbp(game_id)
        if sleep_sec > 0:
            time.sleep(sleep_sec)  # sleep right after every request, even ones we skip

        # Don't cache an empty response, or later runs would skip this game forever.
        if not payload.get("game", {}).get("actions"):
            print(f"WARNING: no actions for {game_id}, not saved (rerun to retry)")
            continue

        # Write to .tmp then rename: the rename only happens after a complete write,
        # so an interrupted run never leaves a truncated .json that looks cached.
        tmp_path = out_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        tmp_path.replace(out_path)


def main(cfg, only_seasons: list[str] | None = None, max_games: int | None = None) -> None:
    """only_seasons: download just these (skips the automatic test_season add).
    max_games: cap PBP downloads per season, for quick smoke tests (None = all)."""
    data_cfg = _extract_cfg_section(cfg, "data", {})
    raw_dir = Path(_extract_cfg_section(data_cfg, "raw_dir", "data/raw"))
    processed_dir = Path(_extract_cfg_section(data_cfg, "processed_dir", "data/processed"))
    sleep_sec = float(_extract_cfg_section(data_cfg, "request_sleep_sec", 0.6))

    seasons = list(_extract_cfg_section(data_cfg, "seasons", []) or [])
    file_source_seasons = set(_extract_cfg_section(data_cfg, "file_source_seasons", []) or [])
    test_season = _extract_cfg_section(data_cfg, "test_season", None)
    freeze_date = cfg["splits"]["freeze_date"]  # KeyError if missing, on purpose
    season_types = cfg["data"]["season_types"]

    # Every season gets a game list (Elo needs all results); PBP only for API seasons.
    target_seasons = list(seasons)
    if test_season and test_season not in target_seasons:
        target_seasons.append(test_season)
    if only_seasons:
        target_seasons = list(only_seasons)

    processed_dir.mkdir(parents=True, exist_ok=True)

    for season in target_seasons:
        raw_games = fetch_games(season, season_types, sleep_sec)
        games = build_game_list(raw_games)

        if test_season is not None and season == test_season and freeze_date is not None:
            cutoff = pd.to_datetime(freeze_date)
            games = games[games["game_date"] > cutoff].reset_index(drop=True)

        games_out = processed_dir / f"games_{season}.parquet"
        games.to_parquet(games_out, index=False)
        print(f"{season}: {len(games)} games -> {games_out}", flush=True)

        if season in file_source_seasons:
            continue  # PBP for this season comes from shufinskiy files, not the API
        download_pbp(
            game_ids=games["game_id"].tolist()[:max_games],  # [:None] = all
            season=season,
            raw_dir=raw_dir,
            sleep_sec=sleep_sec,
        )

def _extract_cfg_section(cfg, key: str, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)

if __name__ == "__main__":
    import argparse

    from nbawp.config import load_config

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--seasons", nargs="+", help='e.g. --seasons 2024-25 (default: all API seasons + test)')
    p.add_argument("--max-games", type=int, help="cap PBP downloads per season (smoke test)")
    args = p.parse_args()
    main(load_config(args.config), only_seasons=args.seasons, max_games=args.max_games)
