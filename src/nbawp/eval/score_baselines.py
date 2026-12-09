# AI attribution: function outline from an AI-generated coding template (Claude); implementation by David.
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

import lightgbm  # noqa: F401 -- load LightGBM's OpenMP before anything imports torch (macOS segfault otherwise)
import joblib
import numpy as np
import pandas as pd
import yaml

from nbawp.config import load_config
from nbawp.eval import splits
from nbawp.features import snapshot
from nbawp.models.baselines import build_xy
from nbawp.eval.metrics import game_weights, log_loss

FROZEN_DIR = Path("models/frozen")
PRED_DIR = Path("reports/predictions")
MODELS = {                      # name -> flags for build_xy
    "score_time_lr": {"baseline": True},
    "lr": {},
    "gbm": {},
}


def load_frozen_snapshot(name: str):
    """Return (model, feature_names, frozen_at)."""

    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")

    model_dir = FROZEN_DIR / name

    model_path = model_dir / "model.joblib"
    meta_path = model_dir / "freeze.yaml"

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Frozen model not found: {model_path}"
        )

    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Freeze metadata not found: {meta_path}"
        )

    with open(meta_path, "r") as f:
        meta = yaml.safe_load(f)

    if not isinstance(meta, dict):
        raise ValueError(f"Invalid metadata for {name}")

    for key in ["feature_names", "frozen_at_utc"]:
        if key not in meta:
            raise ValueError(
                f"Missing metadata field for {name}: {key}"
            )

    model = joblib.load(model_path)

    return (
        model,
        meta["feature_names"],
        meta["frozen_at_utc"]
    )


def select_games(
    events: pd.DataFrame,
    cfg: dict,
    split: str
) -> pd.DataFrame:
    """Select whole games from the requested split."""

    if split == "holdout":

        parts = splits.split_by_season(events, cfg)

        df = parts["holdout"].copy()

    elif split == "test":

        # only test-season games played strictly after the freeze date
        # (same rule as prospective.load_test_events, without importing torch)
        freeze = pd.Timestamp(cfg["splits"]["freeze_date"]).date()
        dates = pd.to_datetime(events["game_date"]).dt.date
        mask = (
            events["season"].isin(cfg["splits"]["test"])
            & (dates > freeze)
        )
        df = events.loc[mask].copy()

    else:

        raise ValueError(f"Invalid split: {split}")

    if df.empty:
        raise ValueError(
            f"No events available for split: {split}"
        )

    # verify that selected games retain all their events
    original_counts = events.groupby("game_id").size()
    selected_counts = df.groupby("game_id").size()

    expected_counts = original_counts.loc[
        selected_counts.index
    ]

    if not np.array_equal(
        selected_counts.to_numpy(),
        expected_counts.to_numpy()
    ):
        raise ValueError(
            "Selected split contains incomplete games"
        )

    return df


def check_frozen_before(
    frozen_at: str,
    cfg: dict
) -> None:
    """Verify model was frozen by the configured freeze date."""

    freeze_date = pd.Timestamp(
        cfg["splits"]["freeze_date"]
    ).date()

    # parse actual freeze timestamp as UTC
    frozen_timestamp = pd.to_datetime(
        frozen_at,
        utc=True,
        errors="raise"
    )

    if pd.isna(frozen_timestamp) or pd.isna(freeze_date):
        raise ValueError("Invalid freeze date or timestamp")

    # convert UTC timestamp to Eastern time
    frozen_local = frozen_timestamp.tz_convert(
        "America/New_York"
    )

    frozen_date = frozen_local.date()

    if frozen_date > freeze_date:
        raise ValueError(
            f"Model was frozen on {frozen_date}, "
            f"after the configured freeze date "
            f"({freeze_date})"
        )

    print(f"Configured freeze date: {freeze_date}")
    print(f"Model frozen at: {frozen_local}")


def predict_one(
    name: str,
    df: pd.DataFrame,
    cfg: dict,
    split: str
) -> pd.DataFrame:
    """Generate event-level predictions from a frozen model."""

    # load frozen model and metadata
    model, feature_names, frozen_at = load_frozen_snapshot(
        name
    )

    # verify freeze date for prospective evaluation
    if split == "test":
        check_frozen_before(frozen_at, cfg)

    # construct snapshot features
    X, y, game_ids, event_info = build_xy(
        df,
        cfg,
        MODELS[name]
    )

    # verify required features are available
    missing = [
        feature
        for feature in feature_names
        if feature not in X.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features for {name}: {missing}"
        )

    # verify input lengths
    if not len(X) == len(y) == len(game_ids) == len(event_info):
        raise ValueError(
            f"Input lengths do not match for {name}"
        )

    if len(X) == 0:
        raise ValueError(
            f"No prediction events available for {name}"
        )

    # preserve original training feature order
    X = X[feature_names]

    # verify binary classification labels
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError(
            f"Unexpected model classes for {name}"
        )

    # generate P(home team wins)
    p = model.predict_proba(X)[:, 1]

    # construct prediction table
    out = pd.DataFrame({
        "game_id": (
            pd.Series(game_ids)
            .astype(str)
            .str.zfill(10)
            .to_numpy()
        ),
        "event_idx": event_info["event_idx"].to_numpy(),
        "y": np.asarray(y),
        "p": np.asarray(p)
    })

    # verify unique event identifiers
    if out.duplicated(["game_id", "event_idx"]).any():
        raise ValueError(
            f"Duplicate prediction event keys for {name}"
        )

    # verify valid probabilities
    if (
        not np.isfinite(out["p"]).all()
        or not out["p"].between(0, 1).all()
    ):
        raise ValueError(
            f"Invalid predicted probabilities for {name}"
        )

    # verify valid outcomes
    if not out["y"].isin([0, 1]).all():
        raise ValueError(
            f"Invalid outcome labels for {name}"
        )

    return out.sort_values(
        ["game_id", "event_idx"]
    ).reset_index(drop=True)


def main() -> None:

    # command-line arguments
    parser = argparse.ArgumentParser(
        description="Score frozen snapshot models"
    )

    parser.add_argument(
        "--split",
        choices=["holdout", "test"],
        required=True
    )

    parser.add_argument(
        "--config",
        default="configs/default.yaml"
    )

    args = parser.parse_args()

    # load configuration
    cfg = load_config(args.config)

    # load cleaned event data
    events = snapshot.load_events(
        Path(cfg["data"]["processed_dir"])
    )

    # select requested split
    df = select_games(
        events,
        cfg,
        args.split
    )

    print(
        f"{args.split}: "
        f"{df['game_id'].nunique()} games, "
        f"{len(df)} events"
    )

    # create predictions directory
    PRED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # store prediction tables before writing
    predictions = {}

    reference = None

    key_cols = [
        "game_id",
        "event_idx",
        "y"
    ]

    # score each frozen snapshot model
    for name in MODELS:

        print(f"\nScoring {name}...")

        out = predict_one(
            name,
            df,
            cfg,
            args.split
        )

        # ensure models predict identical events
        current = out[key_cols].reset_index(drop=True)

        if reference is None:

            reference = current

        else:

            pd.testing.assert_frame_equal(
                reference,
                current,
                check_dtype=False
            )

        predictions[name] = out

    # save only after all models pass alignment checks
    for name, out in predictions.items():

        out_path = (
            PRED_DIR / f"{name}_{args.split}.parquet"
        )

        out.to_parquet(
            out_path,
            index=False
        )

        # calculate game-weighted log loss
        weights = game_weights(
            out["game_id"].to_numpy()
        )

        ll = log_loss(
            out["y"].to_numpy(),
            out["p"].to_numpy(),
            weights=weights
        )

        print(
            f"{name}: "
            f"{out['game_id'].nunique()} games, "
            f"{len(out)} events, "
            f"log loss = {ll:.6f}"
        )

        print(f"Saved predictions to: {out_path}")

    print(
        f"\nFinished scoring all snapshot models "
        f"on the {args.split} split."
    )

if __name__ == "__main__":
    main()