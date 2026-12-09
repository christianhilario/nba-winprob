# AI attribution: module outline (function signatures and docstrings) from the AI-generated repo template (Claude); implementation by us.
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

from sklearn.base import clone

import numpy as np
import pandas as pd
import torch

import warnings

from nbawp.eval.metrics import game_weights, log_loss
from nbawp.features.sequences import FEATURE_GROUPS

EVENT_GROUP = "event_type"  # LSTM-only group (x_event)

# Shared Helpers
# --> compute the same game-weighted log loss used everywhere else
# --> turn the per-repeat changes into one tidy row per feature group

def weighted_log_loss(y, p, game_ids) -> float:
    """Game-weighted log loss (same def. as everywhere else in the project)"""
    
    weights = game_weights(game_ids)

    return log_loss(y, p, weights=weights)

def summarize_deltas(base_ll: float, deltas: dict[str, list[float]], model_name: str) -> pd.DataFrame:
    """deltas: group -> list of (permuted_ll - base_ll), one per repeat
    Returns one row per group: model, group, base_log_loss, delta_mean, delta_std, n_repeats
    """

    rows = []

    for group, values in deltas.items():
        
        values = np.asarray(values, dtype=float)

        rows.append({
            "model": model_name,
            "group": group,
            "base_log_loss": base_ll,
            "delta_mean": float(np.mean(values)),
            "delta_std": float(np.std(values)),
            "n_repeats": len(values)
        })

    return pd.DataFrame(rows).sort_values(
        "delta_mean",
        ascending=False,
    ).reset_index(drop=True)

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
    
    rng = np.random.default_rng(seed)

    n_games = len(dataset.games)

    if max_games is None or max_games >= n_games:
        
        selected_games = set(range(n_games))

    else:
        
        selected_games = set(
            rng.choice(
                n_games,
                size=max_games,
                replace=False
            )
        )

    # collect indices belonging to selected games
    indices = [
        i
        for i, (game_idx, t) in enumerate(dataset.index)
        if game_idx in selected_games
    ]

    if not indices:
        raise ValueError("No LSTM examples selected")
    
    # collect sequence windows
    samples = [dataset[i] for i in indices]

    return {
        "x_num": torch.stack([
            s["x_num"] for s in samples
        ]),
        "x_event": torch.stack([
            s["x_event"] for s in samples
        ]),
        "mask": torch.stack([
            s["mask"] for s in samples
        ]),
        "y": torch.tensor([
            s["y"] for s in samples
        ]),
        "game_id": np.asarray([
            s["game_id"] for s in samples
        ], dtype=str)
    }

@torch.no_grad()
def predict_lstm_array(model, x_num, x_event, mask, device, batch_size: int = 1024) -> np.ndarray:
    """Predict P(home win) for already-stacked tensors, in batches
    Returns numpy (N,)
    """
    
    model.eval()

    probabilities = []

    n = len(x_num)

    if n == 0:
        raise ValueError("No LSTM inputs provided")
    
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    
    for start in range(0, n, batch_size):
        
        end = start + batch_size

        # move current batch to device
        batch_num = x_num[start:end].to(device)
        batch_event = x_event[start:end].to(device)
        batch_mask = mask[start:end].to(device)

        # generate logits
        logits = model(
            batch_num,
            batch_event,
            batch_mask
        )

        # convert logits into probabilities
        p = torch.sigmoid(logits)

        probabilities.append(p.cpu().numpy())

    return np.concatenate(probabilities)

def lstm_group_importance(model, dataset, pre, device, n_repeats: int = 5,
                          seed: int = 340, max_games: int | None = None) -> pd.DataFrame:
    """Permute each feature group across examples (not within a batch) and measure
    the increase in game-weighted log loss
    
    Groups: every key of pre.group_slices (numeric columns of x_num) + EVENT_GROUP (x_event)
    """
    
    if n_repeats <= 0:
        raise ValueError("n_repeats must be positive")
    
    model = model.to(device)

    # collect validation inputs
    data = collect_lstm_inputs(
        dataset,
        max_games=max_games,
        seed=seed
    )

    x_num = data["x_num"]
    x_event = data["x_event"]
    mask = data["mask"]

    y = data["y"].numpy()
    gids = data["game_id"]

    n = len(y)

    # calculate original model performance
    base_p = predict_lstm_array(
        model,
        x_num,
        x_event,
        mask,
        device
    )

    base_ll = weighted_log_loss(y, base_p, gids)

    rng = np.random.default_rng(seed)

    deltas = {}

    # permute each numeric feature group
    for group, sl in pre.group_slices.items():
        
        deltas[group] = []

        for r in range(n_repeats):
            
            # shuffle examples
            perm = torch.from_numpy(
                rng.permutation(n)
            )

            # preserve original numeric inputs
            x_perm = x_num.clone()

            # shuffle only the selected feature group
            x_perm[..., sl] = x_num[..., sl][perm]

            # predict with permuted inputs
            p_perm = predict_lstm_array(
                model,
                x_perm,
                x_event,
                mask,
                device
            )

            # calculate change in log loss
            ll = weighted_log_loss(
                y,
                p_perm,
                gids
            )

            deltas[group].append(ll - base_ll)

            del x_perm

    # permute event-type sequences separately
    deltas[EVENT_GROUP] = []

    for r in range(n_repeats):
        
        perm = torch.from_numpy(
            rng.permutation(n)
        )

        x_event_perm = x_event[perm]

        p_perm = predict_lstm_array(
            model,
            x_num,
            x_event_perm,
            mask,
            device
        )

        ll = weighted_log_loss(
            y,
            p_perm,
            gids
        )

        deltas[EVENT_GROUP].append(ll - base_ll)

    return summarize_deltas(
        base_ll,
        deltas,
        "LSTM"
    )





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
    
    y = np.asarray(y)
    game_ids = np.asarray(game_ids)

    if not len(X) == len(y) == len(game_ids):
        raise ValueError("Input lengths do not match")
    
    if len(X) == 0:
        raise ValueError("No snapshot examples provided")
    
    if n_repeats <= 0:
        raise ValueError("n_repeats must be positive")
    
    # calculate original prediction
    base_p = model.predict_proba(X)[:, 1]

    base_ll = weighted_log_loss(
        y,
        base_p,
        game_ids
    )

    rng = np.random.default_rng(seed)

    deltas = {}

    for group, cols in groups.items():
        
        if not cols:
            continue
        
        # verify feature columns exist
        missing = [
            col for col in cols
            if col not in X.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns in {group}: {missing}"
            )
        
        deltas[group] = []

        for r in range(n_repeats):
            
            # shuffle rows
            perm = rng.permutation(len(X))

            # preserve original features
            X_perm = X.copy()

            # shuffle all columns in the group together
            X_perm[cols] = X[cols].to_numpy()[perm]

            # generate prediction
            p_perm = model.predict_proba(X_perm)[:, 1]

            # calculate permuted log loss
            ll = weighted_log_loss(
                y,
                p_perm,
                game_ids
            )

            deltas[group].append(ll - base_ll)

    return summarize_deltas(
        base_ll,
        deltas,
        model_name
    )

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
    
    # verify that the model uses standardization
    if not hasattr(model, "named_steps"):
        raise ValueError(
            "Expected a fitted sklearn Pipeline"
        )
    
    if "scaler" not in model.named_steps:
        raise ValueError(
            "Model must contain a scaler"
        )
    
    # obtain fitted logistic regression
    logreg = model.named_steps["logreg"]

    # extract coefficients
    coef = logreg.coef_.ravel()

    if len(coef) != len(feature_names):
        raise ValueError(
            "Coefficient and feature counts do not match"
        )
    
    # calculate odd ratios
    odds_ratio = np.exp(coef)

    # initialize confidence intervals
    ci_lo = np.full(len(coef), np.nan)
    ci_hi = np.full(len(coef), np.nan)

    # bootstrap by game
    if n_boot > 0:
        
        if (
            X_train is None
            or y_train is None
            or game_ids_train is None
        ):
            raise ValueError(
                "Bootstrap requires training features, "
                "labels and game IDs"
            )

        y_train = np.asarray(y_train)
        game_ids_train = np.asarray(game_ids_train)

        if not (
            len(X_train)
            == len(y_train)
            == len(game_ids_train)
        ):
            raise ValueError(
                "Training input lengths do not match"
            )
        
        rng = np.random.default_rng(seed)

        games = np.unique(game_ids_train)

        if len(games) == 0:
            raise ValueError("No training games provided")
        
        if max_games is not None and max_games <= 0:
            raise ValueError("max_games must be positive")
        
        # limit the number of games
        if max_games is not None and len(games) > max_games:
            
            games = rng.choice(
                games,
                size=max_games,
                replace=False
            )

        # store row indices for each selected game
        game_rows = {
            game: np.flatnonzero(
                game_ids_train == game
            )
            for game in games
        }

        boot_coefs = []

        # bootstrap repetitions
        for b in range(n_boot):
            
            # sample whole games with replacement
            drawn = rng.choice(
                games,
                size=len(games),
                replace=True
            )

            rows = np.concatenate([
                game_rows[game]
                for game in drawn
            ])

            # logistic regression requires both classes
            if np.unique(y_train[rows]).size < 2:
                continue
            
            # refit independent pipeline
            m = clone(model)

            m.fit(
                X_train.iloc[rows],
                y_train[rows]
            )

            boot_coefs.append(
                m.named_steps["logreg"].coef_.ravel()
            )

        if len(boot_coefs) < n_boot:
            warnings.warn(
                f"Only {len(boot_coefs)} of {n_boot} "
                "bootstrap samples contained both classes"
            )

        if len(boot_coefs) < 2:
            raise ValueError(
                "Too few valid bootstrap samples"
            )
        
        boot_coefs = np.asarray(boot_coefs)

        # calculate percentile confidence intervals
        ci_lo, ci_hi = np.percentile(
            boot_coefs,
            [2.5, 97.5],
            axis=0
        )

    # construct coefficient table
    table = pd.DataFrame({
        "feature": feature_names,
        "coef": coef,
        "odds_ratio": odds_ratio,
        "abs_coef": np.abs(coef),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi
    })

    return table.sort_values(
        "abs_coef",
        ascending=False
    ).reset_index(drop=True)

def gbm_gain_importance(model, feature_names: list[str],
                        groups: dict[str, list[str]] | None = None
                        ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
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
    If groups is given, returns (table, group_table) instead, where group_table
    has one row per group: group, importance_frac.
    """
    
    # unwrap pipeline if necessary
    est = model[-1] if hasattr(model, "steps") else model

    # LightGBM: explicitly use gain
    if hasattr(est, "booster_"):
        
        imp = est.booster_.feature_importance(
            importance_type="gain"
        ).astype(float)

    # XGBoost: explicitly use gain
    elif hasattr(est, "get_booster"):
        
        booster = est.get_booster()

        scores = booster.get_score(
            importance_type="gain"
        )

        keys = booster.feature_names

        if keys is None:
            keys = [
                f"f{i}"
                for i in range(len(feature_names))
            ]

        imp = np.asarray([
            scores.get(k, 0.0)
            for k in keys
        ], dtype=float)

    # sklearn GradientBoostingClassifier
    elif hasattr(est, "feature_importances_"):
        
        imp = np.asarray(
            est.feature_importances_,
            dtype=float
        )

    else:
        
        raise ValueError(
            "Model has no built-in feature importance. "
            "Use snapshot_group_importance instead."
        )
    
    # verify feature count
    if len(imp) != len(feature_names):
        raise ValueError(
            "Importance and feature counts do not match"
        )
    
    # normalize importance
    total = imp.sum()

    if total > 0:
        importance_frac = imp / total
    else:
        importance_frac = np.zeros_like(imp)

    # construct feature importance table
    table = pd.DataFrame({
        "feature": feature_names,
        "importance": imp,
        "importance_frac": importance_frac
    })

    table = table.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    table["rank"] = np.arange(
        1,
        len(table) + 1
    )

    # return feature-level importance if no groups given
    if groups is None:
        return table
    
    # map features to groups
    feature_to_group = {}

    for group, cols in groups.items():
        
        for col in cols:
            
            if col in feature_to_group:
                raise ValueError(
                    f"Feature {col} assigned to multiple groups"
                )
            
            feature_to_group[col] = group

    # identify ungrouped features
    ungrouped = [
        feature
        for feature in feature_names
        if feature not in feature_to_group
    ]

    if ungrouped:
        warnings.warn(
            f"Features assigned to 'other': {ungrouped}"
        )

    # assign group to each feature
    group_table = table.copy()

    group_table["group"] = (
        group_table["feature"]
        .map(feature_to_group)
        .fillna("other")
    )

    # sum importance within each group
    group_table = (
        group_table.groupby("group", as_index=False)
        ["importance_frac"]
        .sum()
        .sort_values(
            "importance_frac",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return table, group_table


# Combine for the cross-model figure
# --> stack all three models' results into one table
# --> this is so the plot can rank feature groups side by side across models

def combine_group_importance(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack the per-model group tables into one long table:
    model, group, base_log_loss, delta_mean, delta_std.
    Groups missing for a model (e.g., event_type for LR/GBM) are simply absent
    """
    
    return pd.concat(
        tables,
        ignore_index=True
    )

