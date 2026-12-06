"""Pregame Elo-style team ratings.  (Chris)

AI attribution: function outline from an AI-generated skeleton (Claude); two bug fixes
by Claude (helper column names that itertuples() drops, and removing a game_id zfill).

Output: data/processed/elo.parquet with columns
    game_id, home_elo_pre, away_elo_pre, elo_diff_pre

Rules:
- Process games in date order. A game's pregame rating uses ONLY games completed
  before that game's date (same-day games must not see each other's results).
- Between seasons, regress toward the mean (config: elo.season_carryover).
- Params in config: elo.k, elo.home_adv.

There's a test for this in tests/test_leakage.py (test_elo_uses_only_past_games).

Run: python -m nbawp.features.elo --config configs/default.yaml
"""
from pathlib import Path

import pandas as pd

START_RATING = 1500.0


def expected_home_win(home_elo: float, away_elo: float, home_adv: float) -> float:
    """Probability the home team wins under Elo (home_adv added to the home side)."""
    return float(1.0 / (1.0 + 10.0 ** (-(float(home_elo) - float(away_elo) + float(home_adv)) / 400.0)))


def regress_to_mean(ratings: dict, carryover: float) -> dict:
    """New season: pull every team's rating back toward START_RATING."""
    c = float(carryover)
    return {
        team: float(START_RATING + c * (float(rating) - START_RATING))
        for team, rating in ratings.items()
    }


def compute_elo(
    games: pd.DataFrame,
    k: float = 20,
    home_adv: float = 100,
    season_carryover: float = 0.75,
) -> pd.DataFrame:
    """games: one row per game (game_id, game_date, season, home_team, away_team, home_win).
    Returns one row per game: game_id, home_elo_pre, away_elo_pre, elo_diff_pre (home - away).
    Spec: tests/test_elo.py and tests/test_leakage.py."""
    if games.empty:
        return pd.DataFrame(columns=["game_id", "home_elo_pre", "away_elo_pre", "elo_diff_pre"])

    df = games.copy()
    df["game_id"] = df["game_id"].astype(str)  # keep ids as given (games files are already 10-char)
    # No leading "_" in helper names: itertuples() renames such columns (namedtuple rule).
    df["date_key"] = pd.to_datetime(df["game_date"])
    df["home_win_f"] = df["home_win"].astype(float)

    # Sort deterministically by date and game_id so input order never changes results
    df = df.sort_values(["date_key", "game_id"], kind="mergesort").reset_index(drop=True)

    ratings: dict[str, float] = {}
    seen_seasons: set[str] = set()
    rows: list[dict] = []

    k_val = float(k)
    adv_val = float(home_adv)
    carry_val = float(season_carryover)

    for _, day_games in df.groupby("date_key", sort=True):
        day_seasons = [s for s in day_games["season"].astype(str).unique() if s not in seen_seasons]
        if day_seasons:
            ratings = regress_to_mean(ratings, carry_val)
            seen_seasons.update(day_seasons)

        # Record pregame ratings for every game on this date before any updates
        day_records: list[dict] = []
        for row in day_games.itertuples(index=False):
            home_team = str(row.home_team)
            away_team = str(row.away_team)
            home_pre = float(ratings.get(home_team, START_RATING))
            away_pre = float(ratings.get(away_team, START_RATING))
            day_records.append(
                {
                    "game_id": str(row.game_id),
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_elo_pre": home_pre,
                    "away_elo_pre": away_pre,
                    "elo_diff_pre": home_pre - away_pre,
                    "home_win": float(row.home_win_f),
                }
            )

        # Apply all rating updates from this date after recording pregame ratings
        for rec in day_records:
            p_home = expected_home_win(rec["home_elo_pre"], rec["away_elo_pre"], adv_val)
            delta = k_val * (rec["home_win"] - p_home)
            ratings[rec["home_team"]] = rec["home_elo_pre"] + delta
            ratings[rec["away_team"]] = rec["away_elo_pre"] - delta

            rows.append(
                {
                    "game_id": rec["game_id"],
                    "home_elo_pre": rec["home_elo_pre"],
                    "away_elo_pre": rec["away_elo_pre"],
                    "elo_diff_pre": rec["elo_diff_pre"],
                }
            )

    return pd.DataFrame(rows, columns=["game_id", "home_elo_pre", "away_elo_pre", "elo_diff_pre"])


def load_games(processed_dir: Path, seasons: list[str]) -> pd.DataFrame:
    """Stack games_<season>.parquet for all seasons, adding `season` from the file name
    (season_id is "2xxxx"/"4xxxx" by game type, so don't use it) and home_win as int."""
    frames: list[pd.DataFrame] = []
    base_dir = Path(processed_dir)

    for season in seasons:
        path = base_dir / f"games_{season}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path).copy()
        df["season"] = str(season)
        df["home_win"] = df["home_win"].astype(int)
        frames.append(df)

    if not frames:
        return pd.DataFrame(
            columns=["game_id", "game_date", "season", "home_team", "away_team", "home_win"]
        )

    return pd.concat(frames, ignore_index=True)


def _get_cfg_section(cfg, key: str, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def main(cfg) -> None:
    data_cfg = _get_cfg_section(cfg, "data", {})
    elo_cfg = _get_cfg_section(cfg, "elo", {})

    processed_dir = Path(_get_cfg_section(data_cfg, "processed_dir", "data/processed"))
    seasons = list(_get_cfg_section(data_cfg, "seasons", []) or [])
    test_season = _get_cfg_section(data_cfg, "test_season", None)

    if test_season and test_season not in seasons and (processed_dir / f"games_{test_season}.parquet").exists():
        seasons.append(test_season)

    games = load_games(processed_dir, seasons)

    k = float(_get_cfg_section(elo_cfg, "k", 20.0))
    home_adv = float(_get_cfg_section(elo_cfg, "home_adv", 100.0))
    season_carryover = float(_get_cfg_section(elo_cfg, "season_carryover", 0.75))

    elo_df = compute_elo(
        games,
        k=k,
        home_adv=home_adv,
        season_carryover=season_carryover,
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "elo.parquet"
    elo_df.to_parquet(out_path, index=False)

    # Sanity check: reconstruct postgame ratings and print top teams at season end
    if not games.empty:
        sorted_games = games.copy()
        sorted_games["game_id"] = sorted_games["game_id"].astype(str).str.zfill(10)
        sorted_games["_game_date"] = pd.to_datetime(sorted_games["game_date"])
        sorted_games = sorted_games.sort_values(["_game_date", "game_id"], kind="mergesort")

        elo_lookup = elo_df.set_index("game_id")
        latest_ratings: dict[str, float] = {}
        latest_season_by_team: dict[str, str] = {}

        for row in sorted_games.itertuples(index=False):
            gid = str(row.game_id)
            home_team = str(row.home_team)
            away_team = str(row.away_team)
            home_pre = float(elo_lookup.loc[gid, "home_elo_pre"])
            away_pre = float(elo_lookup.loc[gid, "away_elo_pre"])
            p_home = expected_home_win(home_pre, away_pre, home_adv)
            delta = k * (float(row.home_win) - p_home)

            latest_ratings[home_team] = home_pre + delta
            latest_ratings[away_team] = away_pre - delta
            latest_season_by_team[home_team] = str(row.season)
            latest_season_by_team[away_team] = str(row.season)

        final_season = sorted_games["season"].astype(str).iloc[-1]
        top_teams = sorted(
            [
                (team, rating)
                for team, rating in latest_ratings.items()
                if latest_season_by_team.get(team) == final_season
            ],
            key=lambda x: x[1],
            reverse=True,
        )[:10]

        print(f"Wrote {len(elo_df)} rows to {out_path}")
        print(f"Top teams at end of season {final_season}:")
        for rank, (team, rating) in enumerate(top_teams, start=1):
            print(f"  {rank:2d}. {team}: {rating:.1f}")


if __name__ == "__main__":
    from nbawp.config import cli_config

    main(cli_config())