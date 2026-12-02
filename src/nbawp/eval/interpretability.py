"""How models use features (prof feedback).  (Both)  See docs/EVALUATION.md.

Main method (comparable across all three models):
    permute one feature GROUP across examples on validation -> increase in
    game-weighted log loss. Bigger increase = model relies more on that group.

Extras:
    LR  -> standardized coefficients (+ bootstrap CI)
    GBM -> gain importance

Output tables go to reports/tables/; the combined figure is made in plots.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from nbawp.eval.metrics import game_weights, log_loss
from nbawp.features.sequences import FEATURE_GROUPS

EVENT_GROUP = "event_type"  # LSTM-only group (x_event)

# Shared Helpers
# --> compute the same game-weighted log loss used everywhere else
# --> turn the per-repeat changes into one tidy row per feature group

def weighted_log_loss(y, p, game_ids) -> float:
    """Game-weighted log loss (same def. as everywhere else in the project)"""
    # TODO: log_loss(y, p, weights=game_weights(game_ids))
    raise NotImplementedError

def summarize_deltas(base_ll: float, deltas: dict[str, list[float]], model_name: str) -> pd.DataFrame:
    """deltas: group -> list of (permuted_ll - base_ll), one per repeat
    Returns one row per group: model, group, base_log_loss, delta_mean, delta_std, n_repeats
    """
    # TODO: build rows; sort by delta_mean descending
    raise NotImplementedError

# LSTM: feature-group permutation
# --> stack validation windows
# --> shuffle one feature group at a time across examples
# --> measure how much the LSTM's log loss gets worse

def collect_lstm_inputs(dataset, max_games: int | None = None, seed: int = 340) -> dict:
    """Stack a GameSequenceDataset into tensors:
    x_num (N, L, F)
    x_event (N, L)
    mask (N, L)
    y (N,)
    game_id (N,)
    """
    # TODO: pick game indices (all, or rng.choice(len(dataset.games), max_games, replace=False))
    # TODO: keep only dataset.index entries whose game_idx is selected
    # TODO: call dataset[i] for each, stack with torch.stack; game_ids as np.array of str
    raise NotImplementedError

@torch.no_grad()
def predict_lstm_array(model, x_num, x_event, mask, device, batch_size: int = 1024) -> np.ndarray:
    """Predict P(home win) for already-stacked tensors, in batches
    Returns numpy (N,)
    """
    # TODO: model.eval(); loop over slices of batch_size; sigmoid(model(...)); concatenate on CPU
    raise NotImplementedError

def lstm_group_importance(model, dataset, pre, device, n_repeats: int = 5,
                          seed: int = 340, max_games: int | None = None) -> pd.DataFrame:
    """Permute each feature group across examples (not within a batch) and measure
    the increase in game-weighted log loss
    
    Groups: every key of pre.group_slices (numeric columns of x_num) + EVENT_GROUP (x_event)
    """
    # TODO: data = collect_lstm_inputs(dataset, max_games, seed)
    # TODO: base_p = predict_lstm_array(...); base_ll = weighted_log_loss(y, base_p, gids)
    # TODO: rng = np.random.default_rng(seed); deltas = {}
    #       for each group in pre.group_slices:
    #           for r in range(n_repeats):
    #             perm = rng.permutation(N)
    #             x_perm = x_num.clone(); x_perm[..., sl]  = x_num[perm][..., sl]
    #             ll = weighted_log_loss(y, predict(x_perm, x_event, mask), gids)
    #             deltas[group].append(ll - base_ll)
    # TODO: same loop for EVENT_GROUP, permuting x_event instead (x_event[perm])
    # TODO: keep mask unchanged; note in the paper that pads come along with permuted windows
    # TODO: return summarize_deltas(base_ll, deltas, "LSTM")
    raise NotImplementedError

# LR / GBM: same group permutation on snapshot features (any sklearn model)
# --> same shuffling on snapshot features (snapshot.py) for any sklearn model + the extras
# --> logistic regression's standardized coefficients and gradient boosting's built-in importance

def snapshot_group_importance(model, X: pd.DataFrame, y, game_ids,
                              groups: dict[str, list[str]], model_name: str,
                              n_repeats: int = 5, seed: int = 340) -> pd.DataFrame:
    """For sklearn models with predict_proba. group maps group -> snapshot column names;
    trend features go in the groups they describe (e.g., 'score')
    
    Permute all columns of one group together (same row permutation) so the group 
    stays internally consistent
    """
    # TODO: base_p = model.predict_proba(X)[:, 1]; base_ll = weighted_log_loss(...)
    # TODO: for each group, repeat: perm = rng.permutation(len(X));
    #           X_perm = X.copy(); X_perm[cols] = X[cols].to_numpy()[perm]
    #           delta = weighted_log_loss(y, model.predict_proba(X_perm)[:, 1], game_ids) - base_ll
    # TODO: return summarize_deltas(base_ll, deltas, model_name)
    raise NotImplementedError

def lr_standardized_coefficients(model, feature_names: list[str],
                                 X_train: pd.DataFrame | None = None,
                                 y_train=None, game_ids_train=None,
                                 n_boot: int = 0, seed: int = 340,
                                 max_games: int | None = 2000) -> pd.DataFrame:
    """Logistic regression coefficients on STANDARDIZED features.

    Assumes baselines.py returns an sklearn Pipeline:
        Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(...))])
    fit on TRAIN seasons only. Then each coefficient = change in the log-odds of a
    home win for a one-standard-deviation increase in that feature, so coefficients
    are comparable across features.

    Bootstrap CI (n_boot > 0): refit the same pipeline on TRAIN data
    resampled by GAME (not by event), collect coefficients, take percentiles.

    Returns one row per feature, sorted by |coef| descending:
        feature, coef, odds_ratio, abs_coef, ci_lo, ci_hi (NaN if n_boot == 0)
    """
    # 1. get the fitted logistic regression + check the scaler exists
    # TODO: logreg = model.named_steps["logreg"]   (or model[-1] if names differ)
    # TODO: if "scaler" not in model.named_steps: raise ValueError -- coefficients
    #       would be on raw units and not comparable (or multiply coef by train std)

    # 2. point estimates
    # TODO: coef = logreg.coef_.ravel()          # shape (n_features,)
    # TODO: assert len(coef) == len(feature_names)
    # TODO: odds_ratio = np.exp(coef)            # x1.5 = 50% higher odds per +1 SD

    # 3. optional bootstrap by GAME
    # TODO: if n_boot > 0:
    #           require X_train, y_train, game_ids_train
    #           rng = np.random.default_rng(seed)
    #           games = np.unique(game_ids_train)
    #           if max_games: subsample games once (refitting on millions of rows is slow)
    #           for b in range(n_boot):
    #               drawn = rng.choice(games, size=len(games), replace=True)
    #               rows  = concatenate the row indices of each drawn game (duplicates allowed)
    #               m = sklearn.base.clone(model).fit(X_train.iloc[rows], y_train[rows])
    #               collect m.named_steps["logreg"].coef_.ravel()
    #           ci_lo, ci_hi = 2.5th / 97.5th percentiles per feature
    # TODO: else: ci_lo = ci_hi = NaN

    # 4. table
    # TODO: DataFrame(feature, coef, odds_ratio, abs_coef=|coef|, ci_lo, ci_hi)
    #       sorted by abs_coef descending
    raise NotImplementedError

def gbm_gain_importance(model, feature_names: list[str],
                        groups: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Gradient boosting's built-in (training-based) feature importance.

    Assumes baselines.py returns a fitted sklearn GradientBoostingClassifier,
    possibly as the last step of a Pipeline, trained on TRAIN seasons only.

    What it measures depends on the library:
        sklearn GradientBoostingClassifier -> feature_importances_ = total impurity
            reduction from splits on each feature, normalized to sum to 1
        LightGBM                           -> booster_.feature_importance("gain")
        XGBoost                            -> get_booster().get_score(importance_type="gain")
        sklearn HistGradientBoostingClassifier -> has NO built-in importance;
            use snapshot_group_importance (permutation) instead

    Caveat: computed from the TRAINING fit and biased toward continuous /
    many-valued features, so it is an EXTRA; permutation on validation
    (snapshot_group_importance) is the main, cross-model comparison.

    groups: group -> column names, to also sum importance per group
    (same group names as the LSTM: score, time, possession, fouls_timeouts, elo).

    Returns one row per feature, sorted by importance descending:
        feature, importance, importance_frac, rank
    (+ a second table per group if groups is given -- return a tuple then, or
     split into a separate helper; decide.)
    """
    # 1. unwrap a Pipeline
    # TODO: est = model[-1] if hasattr(model, "steps") else model

    # 2. pull raw importances by library
    # TODO: if hasattr(est, "feature_importances_"):        # sklearn GBC (also LightGBM's sklearn API)
    #           imp = np.asarray(est.feature_importances_, dtype=float)
    #       elif hasattr(est, "booster_"):                   # LightGBM, gain explicitly
    #           imp = est.booster_.feature_importance(importance_type="gain").astype(float)
    #       elif hasattr(est, "get_booster"):                # XGBoost: dict keyed by feature name
    #           scores = est.get_booster().get_score(importance_type="gain")
    #           imp = np.array([scores.get(f, 0.0) for f in feature_names])
    #       else:
    #           raise TypeError("no built-in importance (e.g. HistGradientBoosting) -- use permutation")

    # 3. sanity checks
    # TODO: assert len(imp) == len(feature_names)
    # TODO: features never used in a split get 0 -- keep them in the table (that's informative)

    # 4. table
    # TODO: importance_frac = imp / imp.sum()  (guard against sum == 0)
    # TODO: DataFrame(feature, importance, importance_frac); sort descending; rank = 1..n

    # 5. per-group totals
    # TODO: if groups: map each feature to its group, sum importance_frac per group;
    #       features not in any group -> "other" (and print a warning listing them)
    raise NotImplementedError


# Combine for the cross-model figure
# --> stack all three models' results into one table
# --> this is so the plot can rank feature groups side by side across models

def combine_group_importance(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack the per-model group tables into one long table:
    model, group, base_log_loss, delta_mean, delta_std.
    Groups missing for a model (e.g., event_type for LR/GBM) are simply absent
    """
    # TODO: pd.concat(tables, ignore_index=True)
    raise NotImplementedError
