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

from torch import nn
from pathlib import Path
from datetime import datetime, timezone

from nbawp.config import cli_config, set_seed
from nbawp.eval.metrics import (
    log_loss,
    brier,
    game_weights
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
    cfg = cli_config()
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # TODO: build train/val loaders from features/sequences.py (scalers fit on TRAIN only)
    # TODO: model = WinProbLSTM(...) using cfg["models"]["lstm"]
    # TODO: model, history = fit(...)
    # TODO: write val metrics + history to reports/tables/ (all events AND contested subsets)
    # TODO: save_frozen(...) only for the final chosen config
    raise NotImplementedError

if __name__ == "__main__":
    main()
