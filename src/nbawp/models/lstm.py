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
from torch import nn

from nbawp.config import cli_config, set_seed

# Model
# --> defines LSTM itself; reads 20-50 events of a game, as event types + numeric features
# --> outputs one number that becomes the home team's win probability

class WinProbLSTM(nn.Module):
    def __init__(self, n_num_features: int, n_event_types: int, emb_dim: int = 8,
                 hidden_size: int = 64, num_layers: int = 1, dropout: float = 0.2):
        """Event-type embedding + numeric features --> LSTM --> one logit"""
        super().__init__()
        # TODO: nn.Embedding(n_event_types, emb_dim, padding_idx=0)
        # TODO: nn.LSTM(input_size=n_num_features + emb_dim, hidden_size, num_layers,
        #               batch_first=True, dropout=dropout if num_layers > 1 else 0)
        # TODO: nn.Dropout(dropout) before the head
        # TODO: head = nn.Linear(hidden_size, 1)
        raise NotImplementedError
    
    def forward(self, x_num, x_event, mask) -> torch.Tensor:
        """Return logits of shape (B,),
        Apply sigmoid OUTSIDE (loss expects logits)"""
        # TODO: embed x_event, concat with x_num on the last dim
        # TODO: run LSTM; with LEFT padding, the last position [:, -1] is always event t
        # TODO: (optional) zero padded inputs with mask so pads carry no signal
        # TODO: dropout -> head -> squeeze to (B,)
        raise NotImplementedError
    
# Training
# --> fits the model on training seasons and checks it on the validation season after each pass
# --> fitting stops when validation log loss stops improving and keeps the best version

def train_one_epoch(model, loader, optimizer, loss_fn, device) -> float:
    """One pass over the training data. Return mean training loss"""
    # TODO: model.train()
    # TODO: for each batch: move tensors to device, zero_grad, forward, loss, backward, step
    # TODO: (optional) clip grad norm, e.g., 1.0 for stability
    raise NotImplementedError

@torch.no_grad()
def predict(model, loader, device):
    """Return (p, y, game_ids) as numpy arrays over the whole loader.
    p = sigmoid(logits)
    """
    # TODO: model.eval(); collect sigmoid(logits), y, game_id per batch; concatenate
    raise NotImplementedError

def evaluate(model, loader, device) -> dict:
    """Game-weighted val metrics: {"log_loss": ..., "brier": ...,} via nbawp.eval.metrics"""
    # TODO: p, y, gids = predict(...)
    # TODO: w = game_weights(gids); log_loss(y, p, w); brier(y, p, w)
    raise NotImplementedError

def fit(model, train_loader, val_loader, cfg: dict, device) -> tuple[nn.Module, list[dict]]:
    """Train with early stopping on val game-weighted log loss
    
    Returns the model with the BEST val weights restored, and a per-epoch history
    (epoch, train_loss, val_log_loss, val_brier) for a learning-curve figure
    """
    # TODO: loss_fn = nn.BCEWithLogitsLoss()
    # TODO: optimizer = torch.optim.Adam(model.parameters(), lr=cfg["models"]["lstm"]["lr"])
    # TODO: loop up to max_epochs:
    #            train_one_epoch -> evaluate on val -> append to history
    #            if val_log_loss improved, save model.state_dict(), reset patience counter
    #            else: counter += 1; stop when counter == patience
    # TODO: load the best model.state_dict() back into the model
    raise NotImplementedError

# Freezing
# --> saves the final model with everything needed to reproduce it exactly (e.g., weights, training-fitted scalers, config, etc.)
# --> This is done before touching any 2026-27 test games, so the prospective test is honest

def save_frozen(model, preprocessors, cfg: dict, out_dir: str = "models/frozen/lstm") -> None:
    """Save everything needed to reproduce predictions on 2026-27 games:
    weights (state_dict), the TRAIN-fitted scalers/encoders from sequences.py,
    the config, and the current git commit hash
    """
    # TODO: torch.save(model.state_dict(), ...)
    # TODO: save preprocessors (pickle/joblib) -- w/o these, the frozen model is useless
    # TODO: save cfg as yaml + git hash (subprocess: git rev-parse HEAD) + freeze timestamp
    raise NotImplementedError

def load_frozen(in_dir: str = "models/frozen/lstm"):
    """Rebuild the model + preprocessors from save_frozen output.
    Returns (model, preprocessors, cfg)"""
    # TODO
    raise NotImplementedError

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
