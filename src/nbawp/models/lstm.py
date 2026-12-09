# AI attribution: function outline from an AI-generated coding template (Claude); implementation by David.
"""LSTM win-probability model.  (David)

Input: fixed-length windows from features/sequences.py (last seq_len events up to event t,
left-padded at game start). Output: P(home win) after event t.

Batch format (agree with sequences.py):
    x_num    float (B, L, F_num)   scaled numeric features (score_diff, time, fouls, elo, ...)
    x_event  long  (B, L)          event_type ids (0 = padding, 1 = unknown)
    mask     bool  (B, L)          True = real event, False = padding
    y        float (B,)            home_win
    game_id  list[str] (B,)        for game-weighted metrics

Run: python -m nbawp.models.lstm --config configs/default.yaml
"""

from __future__ import annotations

import numpy as np
import torch
import copy
import pickle
import subprocess
import warnings
import yaml

import argparse
import sys
import pandas as pd

from torch import nn
from pathlib import Path
from datetime import datetime, timezone

from nbawp.config import cli_config, set_seed
from nbawp.eval.metrics import (
    log_loss,
    brier,
    game_weights
)

from nbawp.features.sequences import (
    make_loaders,
    make_fake_events,
    add_derived_columns,
    attach_elo,
    find_elo_path,
    make_loaders,
)

from nbawp.eval.splits import split_by_season
from nbawp.eval.metrics import (
    close_late_mask,
    early_game_mask,
    not_garbage_mask
)

from nbawp.eval.interpretability import (
    lstm_group_importance
)

# Model
# --> defines LSTM itself; reads 20-50 events of a game, as event types + numeric features
# --> outputs one number that becomes the home team's win probability

class WinProbLSTM(nn.Module):
    def __init__(self, n_num_features: int, n_event_types: int, emb_dim: int = 8,
                 hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.2):
        """Event-type embedding + numeric features --> LSTM --> one logit"""
        super().__init__()
        
        self.embedding = nn.Embedding(
            n_event_types,
            emb_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=n_num_features + emb_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(dropout)

        self.head = nn.Linear(hidden_size, 1)
    
    def forward(self, x_num, x_event, mask) -> torch.Tensor:
        """Return logits of shape (B,),
        Apply sigmoid OUTSIDE (loss expects logits)"""
        # convert event IDs into embedding vectors
        x_emb = self.embedding(x_event)

        # combine numeric features and event embeddings
        x = torch.cat([x_num, x_emb], dim=-1)

        # zero out padded positions
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)

        # pass sequence through LSTM
        output, _ = self.lstm(x)

        # extract final event's hidden representation
        last_output = output[:, -1, :]

        # apply dropout
        last_output = self.dropout(last_output)

        # convert to one logit per sequence
        logits = self.head(last_output)

        return logits.squeeze(-1)  # shape (B,)
    
# Training
# --> fits the model on training seasons and checks it on the validation season after each pass
# --> fitting stops when validation log loss stops improving and keeps the best version

def train_one_epoch(model, loader, optimizer, loss_fn, device) -> float:
    """One pass over the training data. Return mean training loss"""
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch in loader:

        # move tensors to CPU or GPU
        x_num = batch["x_num"].to(device)
        x_event = batch["x_event"].to(device)
        mask = batch["mask"].to(device)
        y = batch["y"].to(device)

        # reset gradients from the previous batch
        optimizer.zero_grad()

        # forward pass
        logits = model(x_num, x_event, mask)

        # calculate loss
        loss = loss_fn(logits, y)

        # backpropagation
        loss.backward()

        # prevent exploding gradients
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        # update model parameters
        optimizer.step()

        # track training loss
        batch_size = y.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("No samples in training loader")
    
    return total_loss / total_samples

@torch.no_grad()
def predict(model, loader, device):
    """Return (p, y, game_ids) as numpy arrays over the whole loader.
    p = sigmoid(logits)
    """
    model.eval()

    probabilities = []
    labels= []
    game_ids = []

    for batch in loader:

        x_num = batch["x_num"].to(device)
        x_event = batch["x_event"].to(device)
        mask = batch["mask"].to(device)

        # generate logits
        logits = model(x_num, x_event, mask)

        # convert logits to probabilities
        p = torch.sigmoid(logits)

        # store results
        probabilities.append(p.cpu().numpy())
        labels.append(batch["y"].cpu().numpy())
        game_ids.extend(batch["game_id"])

    if not probabilities:
        raise ValueError("No samples in prediction loader")
    
    return (
        np.concatenate(probabilities),
        np.concatenate(labels),
        np.asarray(game_ids)
    )

def evaluate(model, loader, device) -> dict:
    """Game-weighted val metrics: {"log_loss": ..., "brier": ...,} via nbawp.eval.metrics"""
    p, y, gids = predict(model, loader, device)

    # give every game equal weight
    w = game_weights(gids)

    return {
        "log_loss": log_loss(y, p, weights=w),
        "brier": brier(y, p, weights=w)
    }

def save_predictions(p, y, gids, events: pd.DataFrame, out_path) -> pd.DataFrame:
    """Save event-level predictions aligned by game_id and event_idx"""

    # match ordering used by GameSequenceDataset
    events = add_derived_columns(events)

    p = np.asarray(p)
    y = np.asarray(y)
    gids = np.asarray(gids)

    # verify lengths match
    if not len(events) == len(p) == len(y) == len(gids):
        raise ValueError(
            "Prediction and event lengths do not match"
        )
    
    # verify game ID alignment
    if not np.array_equal(
        gids,
        events["game_id"].astype(str).to_numpy()
    ):
        raise ValueError(
            "Prediction game IDs do not match event rows"
        )
    
    # verify label alignment
    if not np.array_equal(
        y,
        events["home_win"].to_numpy(dtype=float)
    ):
        raise ValueError(
            "Prediction labels do not match event rows"
        )
    
    # construct event-level prediction table
    predictions = pd.DataFrame({
        "game_id": gids.astype(str),
        "event_idx": events["event_idx"].to_numpy(),
        "y": y,
        "p": p
    })

    # ensure every event has one prediction
    if predictions.duplicated(
        ["game_id", "event_idx"]
    ).any():
        raise ValueError("Duplicate prediction event keys")
    
    # create output directory
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # save predictions
    predictions.to_parquet(out_path, index=False)

    print(f"Saved {len(predictions)} predictions to {out_path}")

    return predictions

def fit(model, train_loader, val_loader, cfg: dict, device) -> tuple[nn.Module, list[dict]]:
    """Train with early stopping on val game-weighted log loss
    
    Returns the model with the BEST val weights restored, and a per-epoch history
    (epoch, train_loss, val_log_loss, val_brier) for a learning-curve figure
    """
    lstm_cfg = cfg["models"]["lstm"]

    model = model.to(device)
    
    loss_fn = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lstm_cfg["lr"]
    )

    max_epochs = lstm_cfg["max_epochs"]
    patience = lstm_cfg["patience"]

    best_val_loss = float("inf")
    best_weights = None
    counter = 0

    history = []

    for epoch in range(1, max_epochs + 1):

        # train for one epoch
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device
        )

        # evaluate validation performance
        val_metrics = evaluate(
            model,
            val_loader,
            device
        )

        val_loss = val_metrics["log_loss"]
        val_brier = val_metrics["brier"]

        # record learning curve
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_log_loss": val_loss,
            "val_brier": val_brier
        })

        print(
            f"Epoch {epoch}/{max_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Brier: {val_brier:.4f}"
        )

        # check if validation loss improved
        if val_loss < best_val_loss:
            
            best_val_loss = val_loss

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            counter = 0
        
        else:
            counter += 1

            if counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # restore best-performing model
    if best_weights is None:
        raise RuntimeError("No valid validation loss recorded")
    
    model.load_state_dict(best_weights)
    model.eval()

    return model, history

# Freezing
# --> saves the final model with everything needed to reproduce it exactly (e.g., weights, training-fitted scalers, config, etc.)
# --> This is done before touching any 2026-27 test games, so the prospective test is honest

def save_frozen(model, preprocessors, cfg: dict, out_dir: str = "models/frozen/lstm") -> None:
    """Save everything needed to reproduce predictions on 2026-27 games:
    weights (state_dict), the TRAIN-fitted scalers/encoders from sequences.py,
    the config, and the current git commit hash
    """
    
    out_dir = Path(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    # save model weights on CPU
    state_dict = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
    }

    torch.save(
        state_dict,
        out_dir / "weights.pt"
    )

    # save model architecture
    model_params = {
        "n_num_features": (
            model.lstm.input_size -
            model.embedding.embedding_dim
        ),
        "n_event_types": model.embedding.num_embeddings,
        "emb_dim": model.embedding.embedding_dim,
        "hidden_size": model.lstm.hidden_size,
        "num_layers": model.lstm.num_layers,
        "dropout": model.dropout.p
    }

    with open(out_dir / "architecture.yaml", "w") as f:
        yaml.safe_dump(model_params, f)

    # save training-fitted preprocessors
    with open(out_dir / "preprocessors.pkl", "wb") as f:
        pickle.dump(preprocessors, f)

    # save config
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    # retrieve current Git commit
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
             text=True,
             stderr=subprocess.DEVNULL
        ).strip()

    except (subprocess.CalledProcessError, FileNotFoundError):
        git_hash = None
        warnings.warn("Unable to retrieve Git commit hash")

    # save freeze information
    metadata = {
        "git_commit": git_hash,
        "freeze_timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }

    with open(out_dir / "metadata.yaml", "w") as f:
        yaml.safe_dump(metadata, f)

def load_frozen(in_dir: str = "models/frozen/lstm"):
    """Rebuild the model + preprocessors from save_frozen output.
    Returns (model, preprocessors, cfg)"""
    
    in_dir = Path(in_dir)

    # load config
    with open(in_dir / "config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # load architecture
    with open(in_dir / "architecture.yaml", "r") as f:
        model_params = yaml.safe_load(f)

    # load preprocessing objects
    with open(in_dir / "preprocessors.pkl", "rb") as f:
        preprocessors = pickle.load(f)

    # rebuild model architecture
    model = WinProbLSTM(**model_params)

    # load saved weights
    weights = torch.load(
        in_dir / "weights.pt",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights)

    model.eval()

    return model, preprocessors, cfg

# Entry Point
# --> runs the whole pipeline in order (load config, set seed, build data, train, record results, freeze)
# --> i.e., this is the main() function
# --> python -m nbawp.models.lstm to run it

def main() -> None:
    
    # parse LSTM-specific command-line flags
    parser = argparse.ArgumentParser(add_help=False)

    parser.add_argument(
        "--fake",
        action="store_true",
        help="Train using synthetic event data"
    )

    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Save the final trained model"
    )

    parser.add_argument(
        "--events",
        type=str,
        default=None,
        help="Path to clean event data"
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
        default=None,
        help="Optional run identifier, e.g., seq20, seq35, seq50"
    )

    parser.add_argument(
        "--interpret",
        action="store_true",
        help="Calculate feature-group permutation importance"
    )

    args, remaining = parser.parse_known_args()

    # pass remaining arguments (e.g., --config) to cli_config
    original_argv = sys.argv.copy()

    try:
        sys.argv = [sys.argv[0]] + remaining
        cfg = cli_config()
    finally:
        sys.argv = original_argv

    set_seed(cfg["seed"])

    # prevent accidentally freezing a synthetic model
    if args.fake and args.freeze:
        raise ValueError("Cannot freeze a model trained on synthetic data")
    
    # determine device
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Using device: {device}")

    lstm_cfg = cfg["models"]["lstm"]

    # load events
    if args.fake:

        seasons = tuple(
            season
            for name in ["train", "val", "holdout"]
            for season in cfg["splits"][name] 
        )

        events = make_fake_events(
            n_games_per_season=50,
            seasons=seasons,
            events_per_game=120,
            seed=cfg["seed"]
        )

        print("Using synthetic event data")

    else:

        if args.events is None:
            raise ValueError(
                "Provide cleaned event data using --events"
            )
        
        event_path = Path(args.events)

        if event_path.suffix == ".parquet":
            events = pd.read_parquet(event_path)

        elif event_path.suffix == ".csv":
            events = pd.read_csv(
                event_path,
                dtype={"game_id": str}
            )

        else:
            raise ValueError(
                f"Event data must be a CSV or Parquet file"
            )
        
        print(f"Loaded events from {event_path}")

        # attach pregame Elo (elo_diff_pre) from elo.parquet, unless the events already have it
        elo_path = find_elo_path(event_path, args.elo)

        if elo_path is not None:
            events = attach_elo(events, elo_path)
            print(f"Attached Elo from {elo_path}")
        elif "elo_diff_pre" not in events.columns:
            raise ValueError(
                "events have no elo_diff_pre and no elo.parquet was found; "
                "pass --elo data/processed/elo.parquet"
            )

    # exclude prospective test seasons from training pipeline
    events = events.loc[
        ~events["season"].isin(cfg["splits"]["test"])
    ].copy()

    # build data loaders and fit preprocessing on train only
    train_loader, val_loader, holdout_loader, pre = (
        make_loaders(events, cfg)
    )

    print(f"Training events: {len(train_loader.dataset)}")
    print(f"Validation events: {len(val_loader.dataset)}")
    print(f"Holdout events: {len(holdout_loader.dataset)}")

    # initialize LSTM
    model = WinProbLSTM(
        n_num_features=len(pre.num_cols),
        n_event_types=pre.n_event_types,
        emb_dim=lstm_cfg.get("emb_dim", 8),
        hidden_size=lstm_cfg.get("hidden_size", 64),
        num_layers=lstm_cfg.get("num_layers", 1),
        dropout=lstm_cfg.get("dropout", 0.2)
    )

    # train model with early stopping
    model, history = fit(
        model,
        train_loader,
        val_loader,
        cfg,
        device
    )

    # generate validation predictions
    p, y, gids = predict(
        model,
        val_loader,
        device
    )

    # obtain validation event rows in dataset order
    parts = split_by_season(events, cfg)

    val_events = add_derived_columns(parts["val"])

    # verify that predictions and event rows are aligned
    if len(val_events) != len(p):
        raise ValueError(
            "Validation predictions and events differ in length"
        )
    
    if not np.array_equal(
        gids,
        val_events["game_id"].astype(str).to_numpy()
    ):
        raise ValueError(
            "Validation predictions and game IDs are misaligned"
        )
    
    if not np.array_equal(
        y,
        val_events["home_win"].to_numpy(dtype=float)
    ):
        raise ValueError(
            "Validation predictions and labels are misaligned"
        )
    
    # define validation subsets
    subsets = {
        "all": np.ones(len(val_events), dtype=bool),
        "close_late": close_late_mask(val_events),
        "early_game": early_game_mask(val_events),
        "not_garbage": not_garbage_mask(val_events)
    }

    # evaluate each validation dataset
    results = []

    for name, mask in subsets.items():

        n_events = int(mask.sum())
        n_games = len(np.unique(gids[mask]))

        # handle empty subsets
        if n_events == 0:

            results.append({
                "subset": name,
                "n_events": 0,
                "n_games": 0,
                "log_loss": np.nan,
                "brier": np.nan
            })

            continue

        # recalculate game weights within each subset
        weights = game_weights(gids[mask])

        results.append({
            "subset": name,
            "n_events": n_events,
            "n_games": n_games,
            "log_loss": log_loss(
                y[mask],
                p[mask],
                weights=weights
            ),
            "brier": brier(
                y[mask],
                p[mask],
                weights=weights
            )
        })

    # create reports directory: reports/tables/<kind>/ keeps experiments apart
    #   fake  -> --fake runs, smoke -> tags containing "smoke", real -> everything else
    if args.fake:
        kind = "fake"
    elif args.tag and "smoke" in args.tag:
        kind = "smoke"
    else:
        kind = "real"

    reports_dir = Path("reports/tables") / kind
    reports_dir.mkdir(parents=True, exist_ok=True)

    # distinguish synthetic results from real results
    prefix = "lstm_fake" if args.fake else "lstm"

    if args.tag:
        prefix = f"{prefix}_{args.tag}"

    # save training history
    pd.DataFrame(history).to_csv(
        reports_dir / f"{prefix}_history.csv",
        index=False
    )

    # save validation metrics
    metrics_table = pd.DataFrame(results)

    metrics_table.to_csv(
        reports_dir / f"{prefix}_val_metrics.csv",
        index=False
    )

    # create predictions directory
    predictions_dir = Path("reports/predictions")
    predictions_dir.mkdir(parents=True, exist_ok=True)

    # save validation predictions
    save_predictions(
        p,
        y,
        gids,
        parts["val"],
        predictions_dir / f"{prefix}_val.parquet"
    )

    # generate holdout predictions
    p_holdout, y_holdout, gids_holdout = predict(
        model,
        holdout_loader,
        device
    )

    # save holdout predictions
    save_predictions(
        p_holdout,
        y_holdout,
        gids_holdout,
        parts["holdout"],
        predictions_dir / f"{prefix}_holdout.parquet"
    )

    # calculate feature-group permutation importance
    if args.interpret:

        print("\nCalculating LSTM feature-group permutation importance...")

        importance = lstm_group_importance(
            model=model,
            dataset=val_loader.dataset,
            pre=pre,
            device=device,
            n_repeats=5,
            seed=cfg["seed"],
            max_games=lstm_cfg.get("interpret_max_games", 300)
        )

        # save feature-group importance table
        importance.to_csv(
            reports_dir / f"{prefix}_group_importance.csv",
            index=False
        )

        print("\nLSTM feature-group importance:")
        print(importance.to_string(index=False))

    # freeze only when explicitly requested
    if args.freeze:

        save_frozen(model, pre, cfg)

        print("\nFinal LSTM model frozen successfully")

if __name__ == "__main__":
    main()
