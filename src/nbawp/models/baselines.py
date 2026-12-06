"""Logistic regression + gradient boosting baselines.  (Chris)

AI attribution: function outline and docstrings from an AI-generated skeleton (Claude);
Claude fixed the subset masks and interpret() calls and wrote the bootstrap-CI code in
evaluate() (_event_log_loss and the CI columns).

Models to train (all on TRAIN seasons only, scored on VAL):
1. score_time_lr  — LR on BASELINE_FEATURES [score_diff, seconds_remaining].
   The reference every other model is compared against (prof feedback: beat THIS, not chance).
   Its val predictions also define the "contested" subset (metrics.contested_mask).
2. lr             — LR on the full snapshot X (score, time, possession, fouls/timeouts, elo,
                    interaction + trend features)
3. gbm            — gradient boosting on the same full snapshot X
Ablations (Table 3): lr and gbm again with drop_elo=True, and with drop_score=True.

Outputs
- models/frozen/<name>/model.joblib, config.yaml, freeze.yaml (git hash)  — same idea as
  lstm.save_frozen, so the 2026-27 test loads every model the same way
- reports/predictions/<name>_val.parquet  — columns game_id, event_idx, y, p (same format as
  lstm.save_predictions, so eval code can line LR/GBM/LSTM up event by event)
- reports/tables/baselines_val_metrics.csv      — one row per model x subset
- reports/tables/lr_coefficients.csv, gbm_gain_importance.csv, snapshot_group_importance.csv

Interpretability helpers already exist in eval/interpretability.py (David) — call them,
don't rewrite them. They assume:
- LR is an sklearn Pipeline with steps named exactly "scaler" and "logreg"
- GBM exposes gain importance (sklearn GradientBoosting, LightGBM or XGBoost;
  HistGradientBoosting has NONE — see the TODO in make_gbm)

Leakage rules (CLAUDE.md #1): split by season/game via eval.splits, fit scalers on train
only (the Pipeline does this for you if you only ever call .fit on train), never touch
holdout (2025-26) or test (2026-27) here.

Run: python -m nbawp.models.baselines --config configs/default.yaml
"""
from __future__ import annotations

import datetime as dt
import inspect
import os
import random
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nbawp.eval import interpretability, metrics, splits
from nbawp.features import snapshot

MODEL_DIR = Path("models/frozen")
PRED_DIR = Path("reports/predictions")
TABLE_DIR = Path("reports/tables")

# name -> build_snapshot flags. One entry per row of the results table.
VARIANTS = {
    "score_time_lr": {"model": "lr", "baseline": True},
    "lr": {"model": "lr"},
    "gbm": {"model": "gbm"},
    "lr_no_elo": {"model": "lr", "drop_elo": True},
    "gbm_no_elo": {"model": "gbm", "drop_elo": True},
    "lr_no_score": {"model": "lr", "drop_score": True},
    "gbm_no_score": {"model": "gbm", "drop_score": True},
}

SUBSET_NAMES = ("all", "contested", "close_late", "early", "not_garbage")


def _cfg_get(obj, key: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def load_split_events(cfg: dict) -> dict[str, pd.DataFrame]:
    """events (+ elo) -> {"train": df, "val": df}.
    Use snapshot.load_events, then splits.split_by_season + splits.assert_games_whole.
    Keep only train and val (drop holdout/test here so nothing below can touch them).
    Hint: print splits.split_summary(parts) once as a sanity check."""
    data_cfg = _cfg_get(cfg, "data", {})
    processed_dir = Path(_cfg_get(data_cfg, "processed_dir", "data/processed"))
    events = snapshot.load_events(processed_dir)

    all_parts = splits.split_by_season(events, cfg)
    splits.assert_games_whole(all_parts)

    parts = {k: v for k, v in all_parts.items() if k in ("train", "val") and v is not None}
    if "train" not in parts or "val" not in parts:
        missing = [k for k in ("train", "val") if k not in parts]
        raise ValueError(f"Missing required splits after split_by_season: {missing}")

    if hasattr(splits, "split_summary"):
        print(splits.split_summary(parts))

    return parts


def make_lr(cfg: dict) -> Pipeline:
    """Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(...))]).
    Step names MUST be "scaler" and "logreg" (interpretability.lr_standardized_coefficients
    looks them up by name). C from cfg["models"]["logreg"]["C"]; set max_iter high enough
    to converge on ~4M rows. Question to think about: which solver suits a big n, small p
    problem?"""
    models_cfg = _cfg_get(cfg, "models", {})
    lr_cfg = _cfg_get(models_cfg, "logreg", {})

    c_val = float(_cfg_get(lr_cfg, "C", 1.0))
    max_iter = int(_cfg_get(lr_cfg, "max_iter", 1000))
    tol = float(_cfg_get(lr_cfg, "tol", 1e-4))
    solver = _cfg_get(lr_cfg, "solver", "lbfgs")
    seed = int(_cfg_get(cfg, "seed", 42))

    # For large n (~4M events) and small p (~10-20 features), 'lbfgs' or 'saga'
    # converges reliably on standardized dense features without excessive memory overhead.
    clf = LogisticRegression(
        C=c_val,
        max_iter=max_iter,
        tol=tol,
        solver=solver,
        random_state=seed,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", clf),
    ])


def make_gbm(cfg: dict) -> LGBMClassifier:
    """Gradient boosting classifier with params from cfg["models"]["gbm"] and random_state=seed.
    DECIDE (and write the choice in the paper):
- sklearn GradientBoostingClassifier: has gain-style importance, but 400 trees on ~4M
      rows will take hours. You'd need to subsample train GAMES (not events!) to make it fit.
- LightGBM (add lightgbm to requirements.txt): fast on 4M rows and gives real gain
      importance, which interpretability.gbm_gain_importance already handles.
- HistGradientBoostingClassifier: fast, but no gain importance -> permutation only,
      which doesn't meet "gain + permutation" in docs/EVALUATION.md."""
    models_cfg = _cfg_get(cfg, "models", {})
    gbm_cfg = dict(_cfg_get(models_cfg, "gbm", {}) or {})
    seed = int(_cfg_get(cfg, "seed", 42))

    # Map common config keys if present while letting explicit LightGBM params pass through
    if "n_estimators" not in gbm_cfg and "n_trees" in gbm_cfg:
        gbm_cfg["n_estimators"] = gbm_cfg.pop("n_trees")
    if "learning_rate" not in gbm_cfg and "lr" in gbm_cfg:
        gbm_cfg["learning_rate"] = gbm_cfg.pop("lr")
    if "max_depth" not in gbm_cfg and "num_leaves" not in gbm_cfg:
        gbm_cfg["num_leaves"] = 31

    gbm_cfg.setdefault("n_estimators", 300)
    gbm_cfg.setdefault("learning_rate", 0.05)
    gbm_cfg.setdefault("random_state", seed)
    gbm_cfg.setdefault("n_jobs", -1)
    gbm_cfg.setdefault("verbose", -1)

    valid_keys = set(inspect.signature(LGBMClassifier.__init__).parameters.keys()) - {"self"}
    filtered_params = {k: v for k, v in gbm_cfg.items() if k in valid_keys}
    filtered_params["random_state"] = seed

    return LGBMClassifier(**filtered_params)


def build_xy(df: pd.DataFrame, cfg: dict, flags: dict):
    """snapshot.build_snapshot(df, cfg, drop_score=..., drop_elo=..., baseline=...)
    -> (X, y, game_ids, event_info).
    Careful: build_snapshot re-sorts rows by (game_id, event_idx) and doesn't return
    event_idx / period / score_diff. You need those for the prediction file and the
    subset masks (close_late_mask etc. read period + score_diff even when the model
    didn't use them). Make sure event_info lines up row-for-row with X."""
    drop_score = bool(flags.get("drop_score", False))
    drop_elo = bool(flags.get("drop_elo", False))
    baseline = bool(flags.get("baseline", False))

    sorted_src = df.copy()
    sorted_src["game_id"] = sorted_src["game_id"].astype(str).str.zfill(10)
    sorted_src = sorted_src.sort_values(["game_id", "event_idx"], kind="mergesort").reset_index(drop=True)

    X, y, game_ids, _ = snapshot.build_snapshot(
        sorted_src,
        cfg,
        drop_score=drop_score,
        drop_elo=drop_elo,
        baseline=baseline,
    )

    if len(sorted_src) != len(X):
        raise ValueError(f"Row count mismatch between sorted source ({len(sorted_src)}) and X ({len(X)})")

    info_cols = [c for c in ("game_id", "event_idx", "period", "seconds_remaining", "score_diff", "season") if c in sorted_src.columns]
    event_info = sorted_src[info_cols].reset_index(drop=True)

    gids = pd.Series(game_ids).astype(str).reset_index(drop=True)
    y_ser = pd.Series(y).astype(int).reset_index(drop=True)
    X_clean = X.reset_index(drop=True)

    return X_clean, y_ser, gids, event_info


def fit_model(model, X: pd.DataFrame, y, game_ids):
    """Fit on TRAIN only. Decide: should each game count equally, i.e. pass
    sample_weight=metrics.game_weights(game_ids)? (Long games have more events. The eval
    metrics are game-weighted, so training the same way is consistent; either way, say
    which in the paper.) Not every Pipeline step accepts sample_weight the same way:
    look up the "<step>__sample_weight" fit-param syntax."""
    weights = np.asarray(metrics.game_weights(game_ids), dtype=float)

    if isinstance(model, Pipeline):
        final_step_name = model.steps[-1][0]
        model.fit(X, y, **{f"{final_step_name}__sample_weight": weights})
    else:
        sig = inspect.signature(model.fit)
        if "sample_weight" in sig.parameters:
            model.fit(X, y, sample_weight=weights)
        else:
            model.fit(X, y)

    return model


def _subset_mask(
    subset: str,
    p_baseline: np.ndarray,
    event_info: pd.DataFrame,
    cfg: dict,
) -> np.ndarray:
    # Use David's metrics.py definitions directly so LR/GBM and LSTM tables use the
    # SAME subsets (no local fallbacks with different thresholds).
    n = len(p_baseline)
    eval_cfg = _cfg_get(cfg, "eval", {})

    if subset == "all":
        return np.ones(n, dtype=bool)
    if subset == "contested":
        band = tuple(_cfg_get(eval_cfg, "contested_band", (0.25, 0.75)))
        return np.asarray(metrics.contested_mask(p_baseline, band=band), dtype=bool)
    if subset == "close_late":
        margin = int(_cfg_get(eval_cfg, "close_late_margin", 5))
        return np.asarray(metrics.close_late_mask(event_info, margin=margin), dtype=bool)
    if subset == "early":
        return np.asarray(metrics.early_game_mask(event_info), dtype=bool)
    if subset == "not_garbage":
        return np.asarray(metrics.not_garbage_mask(event_info), dtype=bool)

    raise ValueError(f"Unknown subset: {subset}")


def _event_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-event binary cross-entropy (same clipping as metrics.log_loss)."""
    p = np.clip(p, metrics.EPS, 1 - metrics.EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def evaluate(name: str, y, p, game_ids, event_info: pd.DataFrame, p_baseline, cfg: dict) -> pd.DataFrame:
    """One row per subset: all, contested, close_late, early, not_garbage.
    Columns: model, subset, n_events, n_games, log_loss (+ _lo/_hi 95% CI), brier (+ CI),
    skill_vs_baseline, ll_diff_vs_baseline (+ paired-bootstrap CI; CI < 0 = significantly better).
- Use game-weighted metrics.log_loss / metrics.brier (weights=metrics.game_weights(...)).
- contested = metrics.contested_mask(p_baseline, band=cfg["eval"]["contested_band"]),
      where p_baseline is score_time_lr's VAL predictions (never the model's own).
- skill_vs_baseline needs the baseline's log loss on the SAME subset rows.
    Rule #2 in CLAUDE.md: every headline number also gets reported on the contested subsets."""
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    p_base_arr = np.asarray(p_baseline, dtype=float)
    gids_ser = pd.Series(game_ids).astype(str).reset_index(drop=True)
    reps = int(_cfg_get(_cfg_get(cfg, "eval", {}), "bootstrap_reps", 1000))
    seed = int(_cfg_get(cfg, "seed", 340))

    rows: list[dict] = []
    for subset in SUBSET_NAMES:
        mask = _subset_mask(subset, p_base_arr, event_info, cfg)
        n_events = int(np.sum(mask))
        if n_events == 0:
            rows.append({
                "model": name,
                "subset": subset,
                "n_events": 0,
                "n_games": 0,
                "log_loss": np.nan,
                "brier": np.nan,
                "skill_vs_baseline": np.nan,
            })
            continue

        sub_gids = gids_ser[mask].reset_index(drop=True)
        sub_y = y_arr[mask]
        sub_p = p_arr[mask]
        sub_p_base = p_base_arr[mask]
        w = metrics.game_weights(sub_gids)

        ll = float(metrics.log_loss(sub_y, sub_p, weights=w))
        ll_base = float(metrics.log_loss(sub_y, sub_p_base, weights=w))
        br = float(metrics.brier(sub_y, sub_p, weights=w))

        skill = float(metrics.skill_vs_baseline(ll, ll_base)) if ll_base > 0 else np.nan

        # 95% CIs by resampling whole GAMES (events in a game share a label, so they are
        # not independent). Mean of per-game means == the game-weighted metric above.
        g = sub_gids.to_numpy()
        ll_game = metrics.per_game_means(_event_log_loss(sub_y, sub_p), g)
        ll_base_game = metrics.per_game_means(_event_log_loss(sub_y, sub_p_base), g)
        br_game = metrics.per_game_means((sub_p - sub_y) ** 2, g)
        ll_lo, ll_hi = metrics.bootstrap_ci(ll_game, reps=reps, seed=seed)
        br_lo, br_hi = metrics.bootstrap_ci(br_game, reps=reps, seed=seed)
        # Paired: model minus baseline on the same resampled games. CI below 0 = model
        # is significantly better than the baseline on this subset.
        diff, diff_lo, diff_hi = metrics.paired_bootstrap_diff(ll_game, ll_base_game, reps=reps, seed=seed)

        rows.append({
            "model": name,
            "subset": subset,
            "n_events": n_events,
            "n_games": int(sub_gids.nunique()),
            "log_loss": ll,
            "log_loss_lo": ll_lo,
            "log_loss_hi": ll_hi,
            "brier": br,
            "brier_lo": br_lo,
            "brier_hi": br_hi,
            "skill_vs_baseline": skill,
            "ll_diff_vs_baseline": diff,
            "ll_diff_lo": diff_lo,
            "ll_diff_hi": diff_hi,
        })

    return pd.DataFrame(rows)


def save_predictions(name: str, p, y, game_ids, event_info: pd.DataFrame) -> None:
    """reports/predictions/<name>_val.parquet with columns game_id, event_idx, y, p.
    Assert no duplicate (game_id, event_idx), as lstm.save_predictions does."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({
        "game_id": pd.Series(game_ids).astype(str).str.zfill(10).to_numpy(),
        "event_idx": event_info["event_idx"].astype(int).to_numpy(),
        "y": np.asarray(y, dtype=int),
        "p": np.asarray(p, dtype=float),
    })

    dups = out.duplicated(subset=["game_id", "event_idx"]).sum()
    assert dups == 0, f"Found {dups} duplicate (game_id, event_idx) rows for {name}"

    out.to_parquet(PRED_DIR / f"{name}_val.parquet", index=False)


def save_frozen(name: str, model, feature_names: list[str], cfg: dict) -> None:
    """models/frozen/<name>/: model.joblib (joblib.dump), config.yaml, and freeze.yaml with
    feature_names, git commit hash (git rev-parse HEAD) and a timestamp.
    Look at lstm.save_frozen for the pattern. Rule #4: do this BEFORE any 2026-27 games."""
    target_dir = MODEL_DIR / name
    target_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, target_dir / "model.joblib")

    with (target_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg if isinstance(cfg, dict) else {"config": str(cfg)}, f, sort_keys=False)

    freeze_meta = {
        "model_name": name,
        "feature_names": list(feature_names),
        "n_features": len(feature_names),
        "git_commit": _git_commit_hash(),
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    with (target_dir / "freeze.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(freeze_meta, f, sort_keys=False)


def interpret(models: dict, data: dict, cfg: dict) -> None:
    """Write the interpretability tables (Rule #3) for the FULL lr and gbm only:
- interpretability.lr_standardized_coefficients(lr_pipeline, feature_names, ...)
- interpretability.gbm_gain_importance(gbm, feature_names, groups=snapshot.groups_for(cols))
- interpretability.snapshot_group_importance(model, X_val, y_val, gids_val,
          snapshot.groups_for(cols), model_name, seed=cfg["seed"])   for both models, on VAL
    Save each to reports/tables/. Permutation on all val events may be slow; check whether
    the helper takes a max_games-style limit, or subsample val GAMES."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    seed = int(_cfg_get(cfg, "seed", 42))

    lr_model = models["lr"]
    gbm_model = models["gbm"]

    X_val = data["X_val"]
    y_val = data["y_val"]
    gids_val = data["gids_val"]
    cols = list(X_val.columns)
    groups = snapshot.groups_for(cols)

    # Call David's helpers directly (no kwarg filtering) so a wrong argument errors loudly.
    lr_coef_df = interpretability.lr_standardized_coefficients(lr_model, cols, seed=seed)
    lr_coef_df.to_csv(TABLE_DIR / "lr_coefficients.csv", index=False)

    # With groups=..., gbm_gain_importance returns (feature_table, group_table).
    gbm_gain_df, gbm_gain_groups = interpretability.gbm_gain_importance(gbm_model, cols, groups=groups)
    gbm_gain_df.to_csv(TABLE_DIR / "gbm_gain_importance.csv", index=False)
    gbm_gain_groups.to_csv(TABLE_DIR / "gbm_gain_group_importance.csv", index=False)

    max_val_games = int(_cfg_get(_cfg_get(cfg, "eval", {}), "permutation_max_games", 150))
    unique_gids = pd.Series(gids_val).astype(str).unique()
    if len(unique_gids) > max_val_games:
        rng = np.random.default_rng(seed)
        sampled_gids = set(rng.choice(unique_gids, size=max_val_games, replace=False))
        sub_mask = pd.Series(gids_val).astype(str).isin(sampled_gids).to_numpy()
        X_perm = X_val.loc[sub_mask].reset_index(drop=True)
        y_perm = np.asarray(y_val)[sub_mask]
        gids_perm = pd.Series(gids_val).astype(str).to_numpy()[sub_mask]
    else:
        X_perm = X_val
        y_perm = np.asarray(y_val)
        gids_perm = pd.Series(gids_val).astype(str).to_numpy()

    group_frames: list[pd.DataFrame] = []
    for model_name, mdl in (("lr", lr_model), ("gbm", gbm_model)):
        res = interpretability.snapshot_group_importance(
            mdl, X_perm, y_perm, gids_perm, groups, model_name, seed=seed,
        )
        if "model" not in res.columns:
            res = res.copy()
            res["model"] = model_name
        group_frames.append(res)

    if group_frames:
        pd.concat(group_frames, ignore_index=True).to_csv(
            TABLE_DIR / "snapshot_group_importance.csv",
            index=False,
        )


def main(cfg: dict) -> None:
    """Outline:
1. set_seed(cfg["seed"]); parts = load_split_events(cfg)
2. score_time_lr first (its val predictions = p_baseline for every other model)
3. for each VARIANTS entry: build_xy on train + val -> make_* -> fit_model on train ->
       predict_proba on val -> save_predictions, evaluate, save_frozen
4. concat the evaluate() rows -> reports/tables/baselines_val_metrics.csv; print it
5. interpret(...)
    """
    seed = int(_cfg_get(cfg, "seed", 42))
    _set_seed(seed)

    parts = load_split_events(cfg)
    train_df = parts["train"]
    val_df = parts["val"]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Score-time baseline LR first so its VAL predictions define p_baseline
    base_name = "score_time_lr"
    base_flags = VARIANTS[base_name]
    X_tr_base, y_tr_base, gids_tr_base, _ = build_xy(train_df, cfg, base_flags)
    X_va_base, y_va_base, gids_va_base, info_va_base = build_xy(val_df, cfg, base_flags)

    base_model = make_lr(cfg)
    fit_model(base_model, X_tr_base, y_tr_base, gids_tr_base)
    p_baseline = base_model.predict_proba(X_va_base)[:, 1]

    save_predictions(base_name, p_baseline, y_va_base, gids_va_base, info_va_base)
    save_frozen(base_name, base_model, list(X_tr_base.columns), cfg)

    all_metrics = [
        evaluate(base_name, y_va_base, p_baseline, gids_va_base, info_va_base, p_baseline, cfg)
    ]
    trained_models: dict[str, object] = {base_name: base_model}
    interp_data: dict[str, object] = {}

    # 2. All remaining variants in VARIANTS
    for name, flags in VARIANTS.items():
        if name == base_name:
            continue

        X_tr, y_tr, gids_tr, _ = build_xy(train_df, cfg, flags)
        X_va, y_va, gids_va, info_va = build_xy(val_df, cfg, flags)

        model_kind = flags["model"]
        if model_kind == "lr":
            model = make_lr(cfg)
        elif model_kind == "gbm":
            model = make_gbm(cfg)
        else:
            raise ValueError(f"Unsupported model kind '{model_kind}' for variant '{name}'")

        fit_model(model, X_tr, y_tr, gids_tr)
        p_val = model.predict_proba(X_va)[:, 1]

        save_predictions(name, p_val, y_va, gids_va, info_va)
        save_frozen(name, model, list(X_tr.columns), cfg)
        all_metrics.append(
            evaluate(name, y_va, p_val, gids_va, info_va, p_baseline, cfg)
        )
        trained_models[name] = model

        if name in ("lr", "gbm"):
            interp_data["X_train"] = X_tr
            interp_data["X_val"] = X_va
            interp_data["y_val"] = y_va
            interp_data["gids_val"] = gids_va

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    metrics_path = TABLE_DIR / "baselines_val_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(metrics_df.to_string(index=False))

    if "lr" in trained_models and "gbm" in trained_models and interp_data:
        interpret(trained_models, interp_data, cfg)


if __name__ == "__main__":
    from nbawp.config import cli_config

    main(cli_config())