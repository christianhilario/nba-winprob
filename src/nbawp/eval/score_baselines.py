"""Score the frozen snapshot models (score_time_lr, lr, gbm) on holdout or
post-freeze test games. Snapshot-model counterpart of prospective.py.

Usage:
    python -m nbawp.eval.score_baselines --split holdout
    python -m nbawp.eval.score_baselines --split test

Writes reports/predictions/<name>_<split>.parquet (game_id, event_idx, y, p),
same format as the _val files, so plots.py can compare all models.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from nbawp.config import load_config
from nbawp.eval import splits
from nbawp.eval.prospective import load_test_events
from nbawp.features import snapshot
from nbawp.models.baselines import build_xy

FROZEN_DIR = Path("models/frozen")
PRED_DIR = Path("reports/predictions")
MODELS = {                      # name -> flags for build_xy
    "score_time_lr": {"baseline": True},
    "lr": {},
    "gbm": {},
}


def load_frozen_snapshot(name: str):
    """Return (model, feature_names, frozen_at) from models/frozen/<name>/."""
    model = joblib.load(FROZEN_DIR / name / "model.joblib")
    with open(FROZEN_DIR / name / "freeze.yaml") as f:
        meta = yaml.safe_load(f)
    # TODO: return model, meta["feature_names"], meta["frozen_at_utc"]


def select_games(events: pd.DataFrame, cfg: dict, split: str) -> pd.DataFrame:
    """holdout -> the 2025-26 part from splits.split_by_season(events, cfg)
    test    -> load_test_events(events, cfg)  (strictly after freeze_date)
    Whole games only; never filter single events before build_xy."""
    # TODO


def check_frozen_before(frozen_at: str, cfg: dict) -> None:
    """For --split test: raise if frozen_at (UTC) converted to America/New_York
    is AFTER cfg['splits']['freeze_date'] (same rule as prospective.py)."""
    # TODO: pd.Timestamp(frozen_at).tz_convert("America/New_York").date()


def predict_one(name: str, df: pd.DataFrame, cfg: dict, split: str) -> pd.DataFrame:
    """build_xy -> X[feature_names] -> predict_proba -> prediction table."""
    model, feature_names, frozen_at = load_frozen_snapshot(name)
    if split == "test":
        check_frozen_before(frozen_at, cfg)

    X, y, game_ids, event_info = build_xy(df, cfg, MODELS[name])

    # TODO: assert every name in feature_names is in X.columns
    p = model.predict_proba(X[feature_names])[:, 1]   # order from freeze.yaml, NOT X's order

    # TODO: build DataFrame with game_id (str, zfill(10)), event_idx, y, p
    # TODO: assert no duplicate (game_id, event_idx); return it


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["holdout", "test"], required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    events = snapshot.load_events(Path(cfg["data"]["processed_dir"]))
    df = select_games(events, cfg, args.split)
    print(f"{args.split}: {df['game_id'].nunique()} games, {len(df)} events")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        out = predict_one(name, df, cfg, args.split)
        # TODO: out.to_parquet(PRED_DIR / f"{name}_{args.split}.parquet", index=False)
        # TODO: print name + game-weighted log loss as a sanity check
        #       (metrics.py has the game-weighted log loss you wrote)


if __name__ == "__main__":
    main()