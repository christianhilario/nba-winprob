# AI attribution: function outline from an AI-generated coding template (Claude); implementation by David.
"""Prospective test: score the FROZEN LSTM on 2026-27 games played after the freeze date.  (Both)

This is the honest final test. It runs ONCE, after:
  1. configs/default.yaml has the real freeze_date, committed,
  2. lstm.py --freeze has saved models/frozen/lstm/ (weights, preprocessors, config, metadata),
  3. post-freeze 2026-27 games were downloaded (download.py --seasons 2026-27) and cleaned.

Nothing here refits anything: windows are built with the FROZEN preprocessor.

Outputs (same formats as lstm.py, so plots.py --split test can compare all models):
  reports/predictions/lstm_<tag>_test.parquet          game_id, event_idx, y, p
  reports/tables/<kind>/lstm_<tag>_test_metrics.csv    log loss / Brier (+95% CI) per subset

Run (real):  python -m nbawp.eval.prospective --events data/processed/events.parquet --tag seq35
Run (fake):  python -m nbawp.eval.prospective --fake
"""

from __future__ import annotations

import argparse
import copy
import re

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from pathlib import Path
from datetime import datetime, timezone

from nbawp.config import load_config, set_seed
from nbawp.eval.metrics import (
    bootstrap_ci, close_late_mask, early_game_mask, not_garbage_mask, per_game_means,
)
from nbawp.features.sequences import (
    GameSequenceDataset, add_derived_columns, make_fake_events, make_loaders, validate_events, attach_elo, find_elo_path
)
from nbawp.models.lstm import WinProbLSTM, fit, load_frozen, predict, save_frozen, save_predictions
from nbawp.eval.metrics import EPS

REAL_FROZEN_DIR = "models/frozen/lstm"
FAKE_FROZEN_DIR = "models/frozen/fake_lstm"

# Freeze Checks (prove model exists before test games)
# --> read frozen model's metadata and confirm it was frozen before every test game

def read_freeze_metadata(frozen_dir: str | Path) -> dict:
    """metadata.yaml written by save_frozen: git_commit, freeze_timestamp"""
    
    metadata_path = Path(frozen_dir) / "metadata.yaml"

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Freeze metadata not found: {metadata_path}. "
            "Freeze the model before running prospective evaluation."
        )
    
    with open(metadata_path, "r") as f:
        meta = yaml.safe_load(f)

    if not isinstance(meta, dict):
        raise ValueError("Invalid freeze metadata")
    
    required = ["git_commit", "freeze_timestamp"]

    missing = [
        key for key in required
        if key not in meta
    ]

    if missing:
        raise ValueError(
            f"Missing freeze metadata fields: {missing}"
        )
    
    return meta

def check_freeze_before_games(meta: dict, cfg: dict, test_events: pd.DataFrame) -> None:
    """Fail loudly if any test game is on/before freeze date, or the model was
    frozen after the configured freeze date
    
    i.e., it could have seen test games
    """
    
    if test_events.empty:
        raise ValueError("No prospective test games provided")
    
    # configured freeze date
    freeze_date = pd.Timestamp(
        cfg["splits"]["freeze_date"]
    ).date()

    # actual time the model was saved (stored in UTC) -> US Eastern, like NBA game dates
    frozen_at = pd.Timestamp(
        meta["freeze_timestamp"]
    )

    if frozen_at.tzinfo is None:
        frozen_at = frozen_at.tz_localize("UTC")

    frozen_at = frozen_at.tz_convert("America/New_York")

    # date of test games
    dates = pd.to_datetime(
        test_events["game_date"],
        errors="coerce"
    )

    if pd.isna(freeze_date) or pd.isna(frozen_at):
        raise ValueError("Invalid model freeze date or timestamp")
    
    if dates.isna().any():
        raise ValueError("Invalid test game dates")
    
    # compare calendar dates
    if frozen_at.date() > freeze_date:
        raise ValueError(
            "Frozen model was frozen after the "
            "configured freeze date"
        )
    
    # all games must occur strictly after freeze date
    if (dates.dt.date <= freeze_date).any():
        raise ValueError(
            "Test data contains games played on or "
            "before the freeze date"
        )
    
    print(f"Configured freeze date: {freeze_date}")
    print(f"Actual freeze time: {frozen_at}")
    print(f"Git commit: {meta['git_commit']}")
    print(
        f"Test date range: "
        f"{dates.min().date()} to {dates.max().date()}"
    )

# Test Events
# --> keep only 2026-27 games played AFTER freeze date
# --> build their windows with the frozen preprocessor (never refitting on test data)

def load_test_events(events: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep ONLY test-season games played strictly after freeze_date"""
    
    # validate event data
    validate_events(events)

    # obtain test seasons and freeze date
    test_seasons = cfg["splits"]["test"]

    freeze_date = pd.Timestamp(
        cfg["splits"]["freeze_date"]
    ).date()

    dates = pd.to_datetime(events["game_date"])

    # ensure a game cannot be partially filtered by date
    date_counts = (
        events.assign(game_date=dates.dt.date)
        .groupby("game_id")["game_date"]
        .nunique()
    )

    if (date_counts != 1).any():
        raise ValueError(
            "Games contain inconsistent game dates"
        )
    
    # select eligible events
    mask = (
        events["season"].isin(test_seasons)
        & (dates.dt.date > freeze_date)
    )

    test_events = events.loc[mask].copy()

    if test_events.empty:
        raise ValueError(
            "No eligible test events. "
            "Download post-freeze games first."
        )
    
    test_dates = pd.to_datetime(
        test_events["game_date"]
    )

    print(f"Test games: {test_events['game_id'].nunique()}")
    print(f"Test events: {len(test_events)}")

    print(
        f"Test date range: "
        f"{test_dates.min().date()} to "
        f"{test_dates.max().date()}"
    )

    return test_events

def make_test_loader(test_events: pd.DataFrame, pre, cfg: dict) -> DataLoader:
    """Windows built with the FROZEN preprocessor -- no fitting on test data"""
    
    lstm_cfg = cfg["models"]["lstm"]

    seq_len = lstm_cfg["seq_len"]
    batch_size = lstm_cfg["batch_size"]

    # use the already-fitted preprocessor
    dataset = GameSequenceDataset(
        test_events,
        pre,
        seq_len
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )

# Scoring
# --> compute game-weighted log loss & Brier score
# --> include 95% bootstrap CIs (overall and for each subset)

def score_subsets(preds: pd.DataFrame, events: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    """Game-weighted log loss / Brier with 95% bootstrap CIs (resampling games) per subset
    preds: game_id, event_idx, y, p
    events: same rows with period, seconds_remaining, score_diff
    
    Contested subset is added later by plots.py --split test --baseline
    """
    
    if reps <= 0:
        raise ValueError("Bootstrap reps must be positive")
    
    # uniquely identify each event
    keys = ["game_id", "event_idx"]

    # select event columns needed for evaluation
    event_cols = [
        "game_id",
        "event_idx",
        "period",
        "seconds_remaining",
        "score_diff",
        "home_win"
    ]

    # merge predictions with game-state information
    df = preds.merge(
        events[event_cols],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    # ensure prediction match the exact event set
    if not (df["_merge"] == "both").all():
        raise ValueError(
            "Prediction and event keys do not match"
        )
    
    if len(df) != len(preds):
        raise ValueError(
            "Prediction and event counts do not match"
        )
    
    if not np.array_equal(
        df["y"].to_numpy(),
        df["home_win"].to_numpy()
    ):
        raise ValueError(
            "Prediction labels do not match event labels"
        )
    
    # obtain probabilities, labels and game IDs
    y = df["y"].to_numpy(dtype=float)
    p = df["p"].to_numpy(dtype=float)
    gids = df["game_id"].to_numpy()

    # validate predicted probabilities
    if (
        not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("Invalid predicted probabilities")
    
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid outcome labels")
    
    # per-event log loss
    p_clip = np.clip(p, EPS, 1 - EPS)

    ll_values = -(
        y * np.log(p_clip)
        + (1 - y) * np.log(1 - p_clip)
    )

    # per-event Brier loss
    br_values = (p - y) ** 2

    # define evaluation subsets
    subsets = {
        "all": np.ones(len(df), dtype=bool),
        "close_late": close_late_mask(df),
        "early_game": early_game_mask(df),
        "not_garbage": not_garbage_mask(df)
    }

    rows = []

    for name, mask in subsets.items():

        n_events = int(mask.sum())
        n_games = len(np.unique(gids[mask]))

        # handle empty subsets
        if n_events == 0:

            rows.append({
                "subset": name,
                "n_games": 0,
                "n_events": 0,
                "log_loss": np.nan,
                "ll_ci_lo": np.nan,
                "ll_ci_hi": np.nan,
                "brier": np.nan,
                "br_ci_lo": np.nan,
                "br_ci_hi": np.nan
            })

            continue

        # aggregate event losses by game
        game_ll = per_game_means(
            ll_values[mask],
            gids[mask]
        )

        game_br = per_game_means(
            br_values[mask],
            gids[mask]
        )

        # bootstrap CIs
        if n_games >= 2:

            ll_lo, ll_hi = bootstrap_ci(
                game_ll,
                reps=reps,
                seed=seed
            )

            br_lo, br_hi = bootstrap_ci(
                game_br,
                reps=reps,
                seed=seed
            )

        else:
            ll_lo = ll_hi = np.nan
            br_lo = br_hi = np.nan

        # save subset results
        rows.append({
            "subset": name,
            "n_games": n_games,
            "n_events": n_events,
            "log_loss": float(game_ll.mean()),
            "ll_ci_lo": ll_lo,
            "ll_ci_hi": ll_hi,
            "brier": float(game_br.mean()),
            "br_ci_lo": br_lo,
            "br_ci_hi": br_hi
        })

    return pd.DataFrame(rows)

# Fake-data Test Mode
# --> make a quick fake frozen model
# --> test whole script before real freeze w/o touching the real frozen model

def make_fake_frozen_model(cfg: dict, out_dir: str = FAKE_FROZEN_DIR) -> None:
    """Train a quick LSTM on fake train/val seasons and save_frozen it to models/frozen/fake_lstm
    Only for testing this script -- lstm.py refuses --fake --freeze intentionally"""
    
    if Path(out_dir).resolve() != Path(FAKE_FROZEN_DIR).resolve():
        raise ValueError(
            "Fake models must use the fake frozen directory"
        )
    
    # avoid modifying the original config
    fake_cfg = copy.deepcopy(cfg)

    # train quickly for pipeline testing
    fake_cfg["models"]["lstm"]["max_epochs"] = 1

    set_seed(fake_cfg["seed"])

    # obtain historical seasons
    seasons = tuple(
        season
        for name in ["train", "val", "holdout"]
        for season in fake_cfg["splits"][name]
    )

    # generate small synthetic dataset
    events = make_fake_events(
        n_games_per_season=5,
        seasons=seasons,
        events_per_game=60,
        seed=fake_cfg["seed"]
    )

    # build loaders and fit preprocessing
    train_loader, val_loader, _, pre = make_loaders(
        events,
        fake_cfg
    )

    lstm_cfg = fake_cfg["models"]["lstm"]

    # determine device
    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    # initialize the model
    model = WinProbLSTM(
        n_num_features=len(pre.num_cols),
        n_event_types=pre.n_event_types,
        emb_dim=lstm_cfg.get("emb_dim", 8),
        hidden_size=lstm_cfg.get("hidden_size", 64),
        num_layers=lstm_cfg.get("num_layers", 1),
        dropout=lstm_cfg.get("dropout", 0.2)
    )

    # train for one epoch
    model, _ = fit(
        model,
        train_loader,
        val_loader,
        fake_cfg,
        device
    )

    # save separately from real frozen model
    save_frozen(
        model,
        pre,
        fake_cfg,
        out_dir=out_dir
    )

    print(f"Fake frozen model saved to {out_dir}")

def make_fake_test_events(cfg: dict) -> pd.DataFrame:
    """Fake 2026-27 games; make_fake_events dates a season from Oct 1 + 0-180 days,
    so some fall after the freeze date and load_test_events only keeps those"""
    
    return make_fake_events(
        n_games_per_season=60,
        seasons=tuple(cfg["splits"]["test"]),
        events_per_game=120,
        seed=cfg["seed"] + 1
    )

# Entry Point
# --> main() runs everything in order (load frozen model, select test games, check freeze, score once, save prediction & metrics)
# --> refuses to rerun test once it's been done

def main() -> None:

    # command-line arguments
    parser = argparse.ArgumentParser(
        description="Evaluate a frozen LSTM on prospective games"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml"
    )

    parser.add_argument(
        "--events",
        type=str,
        default=None
    )

    parser.add_argument(
        "--fake",
        action="store_true"
    )

    parser.add_argument(
        "--elo",
        type=str,
        default=None,
        help="elo.parquet to attach elo_diff_pre (default: elo.parquet next to --events)"
    )

    parser.add_argument(
        "--tag",
        type=str,
        default=None
    )

    parser.add_argument(
        "--frozen-dir",
        type=str,
        default=None
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting existing test results"
    )

    args = parser.parse_args()

    # validate filename tag
    if args.tag and not re.fullmatch(
        r"[A-Za-z0-9_-]+", args.tag
    ):
        raise ValueError("Invalid run tag")

    # load initial configuration
    cfg = load_config(args.config)

    set_seed(cfg["seed"])

    # choose fake or real evaluation
    if args.fake:

        if args.frozen_dir is not None:
            raise ValueError(
                "--frozen-dir cannot be used with --fake"
            )

        frozen_dir = Path(FAKE_FROZEN_DIR)

        kind = "fake"
        prefix = "lstm_fake"

        # use a simulated cutoff within the test season
        fake_cfg = copy.deepcopy(cfg)

        test_season = min(
            fake_cfg["splits"]["test"]
        )

        start_year = int(test_season[:4])

        fake_cfg["splits"]["freeze_date"] = (
            f"{start_year}-10-01"
        )

        # check that all frozen files exist
        required_files = [
            "weights.pt",
            "architecture.yaml",
            "preprocessors.pkl",
            "config.yaml",
            "metadata.yaml"
        ]

        if not all(
            (frozen_dir / name).is_file()
            for name in required_files
        ):

            print("Creating fake frozen model...")

            make_fake_frozen_model(
                fake_cfg,
                out_dir=FAKE_FROZEN_DIR
            )

    else:

        if args.events is None:
            parser.error(
                "--events is required for real evaluation"
            )

        frozen_dir = Path(
            args.frozen_dir or REAL_FROZEN_DIR
        )

        # never use fake frozen model for real evaluation
        if frozen_dir.resolve() == Path(
            FAKE_FROZEN_DIR
        ).resolve():
            raise ValueError(
                "Cannot use fake model for real evaluation"
            )

        kind = (
            "smoke"
            if args.tag and "smoke" in args.tag
            else "real"
        )

        prefix = "lstm"

    # add experiment tag
    if args.tag:
        prefix = f"{prefix}_{args.tag}"

    # define output locations
    predictions_dir = Path("reports/predictions")
    tables_dir = Path("reports/tables") / kind

    out = predictions_dir / f"{prefix}_test.parquet"

    metrics_out = (
        tables_dir / f"{prefix}_test_metrics.csv"
    )

    # one-time evaluation guard
    if not args.fake and not args.force:

        # only REAL test outputs count; fake and smoke runs never block the real test
        existing_predictions = [
            path
            for path in predictions_dir.glob(
                "lstm*_test.parquet"
            )
            if "fake" not in path.name and "smoke" not in path.name
        ]

        existing_metrics = list(
            (Path("reports/tables") / "real")
            .glob("lstm*_test_metrics.csv")
        )

        if kind == "real" and (existing_predictions or existing_metrics):
            raise SystemExit(
                "Prospective test already scored once -- "
                "refusing to overwrite or rerun under a new tag."
            )

    # load frozen model and preprocessing
    model, pre, frozen_cfg = load_frozen(
        str(frozen_dir)
    )

    # use frozen configuration from here onward
    set_seed(frozen_cfg["seed"])

    # load evaluation events
    if args.fake:

        events = make_fake_test_events(frozen_cfg)

        print("Using synthetic prospective test data")

    else:

        events = pd.read_parquet(args.events)

        print(f"Loaded test events from {args.events}")

        # attach pregame Elo for the test games (elo.py must have been rerun after the download)
        elo_path = find_elo_path(args.events, args.elo)

        if elo_path is not None:
            events = attach_elo(events, elo_path)
            print(f"Attached elo from {elo_path}")

    # select eligible test events
    test_events = load_test_events(
        events,
        frozen_cfg
    )

    # verify freeze metadata
    meta = read_freeze_metadata(frozen_dir)

    if not args.fake:

        check_freeze_before_games(
            meta,
            frozen_cfg,
            test_events
        )

    else:

        print(
            "FAKE MODE: simulated freeze cutoff used; "
            "actual timestamp check skipped."
        )

    # build test loader using frozen preprocessor
    loader = make_test_loader(
        test_events,
        pre,
        frozen_cfg
    )

    # determine device
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Using device: {device}")

    # generate predictions without training
    model = model.to(device)

    p, y, gids = predict(
        model,
        loader,
        device
    )

    # create output directories
    predictions_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    tables_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # save event-level predictions
    preds = save_predictions(
        p,
        y,
        gids,
        test_events,
        out
    )

    # obtain bootstrap settings
    eval_cfg = frozen_cfg.get("eval", {})

    reps = eval_cfg.get("bootstrap_reps", 1000)

    seed = frozen_cfg["seed"]

    # calculate metrics and confidence intervals
    table = score_subsets(
        preds,
        add_derived_columns(test_events),
        reps=reps,
        seed=seed
    )

    # save test metrics
    table.to_csv(
        metrics_out,
        index=False
    )

    print("\nProspective test results:")
    print(table.to_string(index=False))

    print(f"\nPredictions saved to: {out}")
    print(f"Metrics saved to: {metrics_out}")

if __name__ == "__main__":
    main()