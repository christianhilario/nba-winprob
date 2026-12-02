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
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from nbawp.config import load_config, set_seed
from nbawp.eval.metrics import (
    bootstrap_ci, close_late_mask, early_game_mask, not_garbage_mask, per_game_means,
)
from nbawp.features.sequences import (
    GameSequenceDataset, add_derived_columns, make_fake_events, make_loaders, validate_events,
)
from nbawp.models.lstm import WinProbLSTM, fit, load_frozen, predict, save_frozen, save_predictions

REAL_FROZEN_DIR = "models/frozen/lstm"
FAKE_FROZEN_DIR = "models/frozen/fake_lstm"

# Freeze Checks (prove model exists before test games)
# --> read frozen model's metadata and confirm it was frozen before every test game

def read_freeze_metadata(frozen_dir: str | Path) -> dict:
    """metadata.yaml written by save_frozen: git_commit, freeze_timestamp"""
    # TODO: open frozen_dir / "metadata.yaml", yaml.safe_load, return dict
    # TODO: raise FileNotFoundError with a clear message if it's missing
    raise NotImplementedError

def check_freeze_before_games(meta: dict, cfg: dict, test_events: pd.DataFrame) -> None:
    """Fail loudly if any test game is on/before freeze date, or the model was
    frozen after the configured freeze date
    
    i.e., it could have seen test games
    """
    # TODO: freeze_date = pd.Timestamp(cfg["splits"]["freeze_date"])
    # TODO: frozen_at = pd.Timestamp(meta["freeze_timestamp"]) (convert to a date)
    # TODO: if frozen_at.date() > freeze_date.date(): raise ValueError("Frozen model was frozen after the configured freeze date")
    # TODO: if pd.to_datetime(test_events["game_date"]).min() <= freeze_date: raise ValueError
    # TODO: print freeze time, git commit, and date range of test games
    raise NotImplementedError

# Test Events
# --> keep only 2026-27 games played AFTER freeze date
# --> build their windows with the frozen preprocessor (never refitting on test data)

def load_test_events(events: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep ONLY test-season games played strictly after freeze_date"""
    # TODO: validate_events(events) (same data checks as training)
    # TODO: keep rows where season is in cfg["splits"]["test"]
    # TODO: and pd.to_datetime(game_date) > pd.Timestamp(cfg["splits"]["freeze_date"])
    # TODO: raise ValueError if nothing is left ("download post-freeze games first")
    # TODO: print number of games / events and the date range
    raise NotImplementedError

def make_test_loader(test_events: pd.DataFrame, pre, cfg: dict) -> DataLoader:
    """Windows built with the FROZEN preprocessor -- no fitting on test data"""
    # TODO: seq_len and batch_size from cfg["models"]["lstm"] (the frozen config)
    # TODO: dataset = GameSequenceDataset(test_events, pre, seq_len)
    # TODO: return DataLoader(dataset, batch_size=batch_size, shuffle=False)
    raise NotImplementedError

# Scoring
# --> compute game-weighted log loss & Brier score
# --> include 95% bootstrap CIs (overall and for each subset)

def score_subsets(preds: pd.DataFrame, events: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    """Game-weighted log loss / Brier with 95% bootstrap CIs (resampling games) per subset
    preds: game_id, event_idx, y, p
    events: same rows with period, seconds_remaining, score_diff
    
    Contested subset is added later by plots.py --split test --baseline
    """
    # TODO: merge preds with events on (game_id, event_idx); assert one row per prediction
    # TODO: masks: all, close_late, early_game, not_garbage (metrics.py)
    # TODO: per subset: per-event log loss and Brier -> per_game_means -> mean + bootstrap_ci
    # TODO: rows: subset, n_games, n_events, log_loss, ll_ci_lo, ll_ci_hi, brier, br_ci_lo, br_ci_hi
    raise NotImplementedError

# Fake-data Test Mode
# --> make a quick fake frozen model
# --> test whole script before real freeze w/o touching the real frozen model

def make_fake_frozen_model(cfg: dict, out_dir: str = FAKE_FROZEN_DIR) -> None:
    """Train a quick LSTM on fake train/val seasons and save_frozen it to models/frozen/fake_lstm
    Only for testing this script -- lstm.py refuses --fake --freeze intentionally"""
    # TODO: events = make_fake_events(seasons = train + val + holdout seasons)
    # TODO: make_loaders(events, cfg) -> model -> fit with max_epochs=1
    # TODO: save_frozen(model, pre, cfg, out_dir=out_dir)
    raise NotImplementedError

def make_fake_test_events(cfg: dict) -> pd.DataFrame:
    """Fake 2026-27 games; make_fake_events dates a season from Oct 1 + 0-180 days,
    so some fall after the freeze date and load_test_events only keeps those"""
    # TODO: make_fake_events(n_games_per_season=60, seasons=tuple(cfg["splits"]["test"]),
    #                        seed=cfg["seed"] + 1)  # different seed from training fakes
    raise NotImplementedError

# Entry Point
# --> main() runs everything in order (load frozen model, select test games, check freeze, score once, save prediction & metrics)
# --> refuses to rerun test once it's been done

def main() -> None:
    # TODO: argparse: --config, --events, --fake, --tag, --frozen-dir, --force
    # TODO: cfg = load_config(args.config); set_seed(cfg["seed"])

    # TODO: if --fake:
    #           frozen_dir = FAKE_FROZEN_DIR; create it with make_fake_frozen_model if missing
    #           events = make_fake_test_events(cfg); kind = "fake"; prefix = "lstm_fake"
    #       else:
    #           frozen_dir = args.frozen_dir or REAL_FROZEN_DIR
    #           events = pd.read_parquet(args.events); kind = "smoke" if "smoke" in tag else "real"
    #           prefix = "lstm" (+ f"_{tag}" if tag)

    # TODO: model, pre, frozen_cfg = load_frozen(frozen_dir)   <- use frozen_cfg from here on
    # TODO: test_events = load_test_events(events, frozen_cfg)
    # TODO: check_freeze_before_games(read_freeze_metadata(frozen_dir), frozen_cfg, test_events)

    # TODO: ONE-TIME GUARD: out = reports/predictions/{prefix}_test.parquet
    #       if out exists and not --force (and not --fake): raise SystemExit
    #       ("test already scored once -- refusing to overwrite")

    # TODO: loader = make_test_loader(test_events, pre, frozen_cfg)
    # TODO: device; p, y, gids = predict(model.to(device), loader, device)
    # TODO: preds = save_predictions(p, y, gids, test_events, out)
    # TODO: table = score_subsets(preds, add_derived_columns-style sorted test_events, reps, seed)
    # TODO: save table to reports/tables/{kind}/{prefix}_test_metrics.csv and print it
    raise NotImplementedError

if __name__ == "__main__":
    main()