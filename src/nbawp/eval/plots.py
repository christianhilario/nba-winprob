"""Figures + tables for the paper.  (Both)  Plotting boilerplate written with Claude.

Reads the per-event prediction files the models save
(reports/predictions/<model>[_<tag>]_<split>.parquet with game_id, event_idx, y, p),
joins them to the event table for game context, and writes:

    reports/figures/<kind>/calibration.png        Figure: calibration curves
    reports/figures/<kind>/logloss_by_phase.png   Figure: log loss by quarter (+95% CI)
    reports/figures/<kind>/example_game.png       Figure: win-probability curves for one game
    reports/figures/<kind>/feature_importance.png Figure: feature-group importance across models
    reports/tables/<kind>/main_results.{csv,tex}  Table: log loss / Brier (+CI) per model x subset
    reports/tables/<kind>/paired_vs_lstm.csv      Table: paired-bootstrap differences vs the LSTM
    reports/tables/<kind>/dataset_summary.{csv,tex} Table: games / events per split

<kind> keeps experiments apart (same rule as lstm.py):
    fake  -> --fake (synthetic games)            git-ignored
    smoke -> any tag containing "smoke"          git-ignored
    real  -> everything else (what the paper uses; committed)

Whatever models have prediction files are included; missing ones are skipped, so this
runs today on the LSTM alone and later on all three models without changes.

All models are compared on the SAME events (intersection of their prediction keys).
The contested subset needs the score+time LR baseline predictions (--baseline).

Run (real data):
    python -m nbawp.eval.plots --events data/processed/events.parquet --lstm-tag noelo_seq35
Run (fake data -> reports/*/fake/):
    python -m nbawp.eval.plots --fake
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nbawp.config import load_config  # noqa: E402
from nbawp.eval.metrics import (  # noqa: E402
    EPS,
    bootstrap_ci,
    calibration_table,
    close_late_mask,
    contested_mask,
    early_game_mask,
    game_weights,
    not_garbage_mask,
    paired_bootstrap_diff,
    per_game_means,
)
from nbawp.eval.splits import split_by_season, split_summary  # noqa: E402

# ---------------------------------------------------------------------------
# Style: fixed model order -> fixed color (never reassigned when a model is missing).
# Palette validated for color-vision deficiency; line styles + legend give a
# second, non-color cue (also survives black-and-white printing).
# ---------------------------------------------------------------------------

MODELS = ["LR", "GBM", "LSTM"]                      # display order everywhere
FILE_PREFIX = {"LR": "lr", "GBM": "gbm", "LSTM": "lstm"}
COLORS = {"LR": "#257de0", "GBM": "#f47230", "LSTM": "#00b894"}
LINESTYLES = {"LR": "--", "GBM": "-.", "LSTM": "-"}
MARKERS = {"LR": "s", "GBM": "^", "LSTM": "o"}

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
COIN_FLIP_LL = float(np.log(2))

PHASES = ["Q1", "Q2", "Q3", "Q4", "OT"]


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "lines.linewidth": 2,
    })


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


def _legend(ax, n_models: int, **kw) -> None:
    """Legend only when there is more than one model (a single series is named in the title)."""
    if n_models > 1:
        ax.legend(**kw)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

EVENT_COLS = ["game_id", "event_idx", "season", "game_date", "period",
              "seconds_remaining", "score_diff", "home_score", "away_score", "home_win"]


def load_events(path: str | Path) -> pd.DataFrame:
    """Event table, only the columns the figures/tables need. game_id kept as string."""
    cols = None
    try:
        import pyarrow.parquet as pq
        available = set(pq.read_schema(path).names)
        cols = [c for c in EVENT_COLS if c in available]
    except Exception:  # noqa: BLE001 - fall back to reading everything
        pass
    ev = pd.read_parquet(path, columns=cols)
    ev["game_id"] = ev["game_id"].astype(str)
    return ev


def resolve_prediction_path(pred_dir: Path, prefix: str, tag: str | None, split: str) -> Path | None:
    """reports/predictions/<prefix>_<tag>_<split>.parquet, else <prefix>_<split>.parquet."""
    candidates = []
    if tag:
        candidates.append(pred_dir / f"{prefix}_{tag}_{split}.parquet")
    candidates.append(pred_dir / f"{prefix}_{split}.parquet")
    for c in candidates:
        if c.exists():
            return c
    return None


def load_model_frames(paths: dict[str, Path], events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Read each model's predictions, join game context, and restrict ALL models to the
    events every model predicted (so comparisons use identical rows)."""
    frames = {}
    for name in MODELS:
        if name not in paths:
            continue
        pr = pd.read_parquet(paths[name])
        pr["game_id"] = pr["game_id"].astype(str)
        if pr.duplicated(["game_id", "event_idx"]).any():
            raise ValueError(f"{name}: duplicate (game_id, event_idx) in {paths[name]}")
        merged = pr.merge(events, on=["game_id", "event_idx"], how="left", validate="one_to_one")
        if merged["period"].isna().any():
            n_bad = int(merged["period"].isna().sum())
            raise ValueError(f"{name}: {n_bad} predictions have no matching event in the events table")
        if not np.array_equal(merged["y"].to_numpy(dtype=float), merged["home_win"].to_numpy(dtype=float)):
            raise ValueError(f"{name}: prediction labels disagree with home_win in the events table")
        frames[name] = merged

    if not frames:
        raise FileNotFoundError("No prediction files found for any model")

    # common events across models
    keys = None
    for df in frames.values():
        k = set(zip(df["game_id"], df["event_idx"]))
        keys = k if keys is None else keys & k
    for name, df in list(frames.items()):
        mask = [(g, e) in keys for g, e in zip(df["game_id"], df["event_idx"])]
        if not all(mask):
            warnings.warn(f"{name}: keeping {sum(mask)} of {len(mask)} events shared by all models")
        frames[name] = (df.loc[mask].sort_values(["game_id", "event_idx"]).reset_index(drop=True))
    return frames


def attach_baseline(frames: dict[str, pd.DataFrame], baseline_path: Path | None) -> np.ndarray | None:
    """Score+time LR probabilities aligned to the shared events (for the contested subset)."""
    if baseline_path is None:
        return None
    base = pd.read_parquet(baseline_path)[["game_id", "event_idx", "p"]]
    base["game_id"] = base["game_id"].astype(str)
    ref = next(iter(frames.values()))[["game_id", "event_idx"]]
    aligned = ref.merge(base, on=["game_id", "event_idx"], how="left", validate="one_to_one")
    if aligned["p"].isna().any():
        raise ValueError("Baseline predictions are missing for some shared events")
    return aligned["p"].to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def per_event_log_loss(y, p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def per_event_brier(y, p) -> np.ndarray:
    return (np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2


def phase_of(df: pd.DataFrame) -> pd.Series:
    return df["period"].clip(upper=5).map({1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4", 5: "OT"})


def elapsed_minutes(df: pd.DataFrame) -> np.ndarray:
    """Game time elapsed. Regulation: seconds_remaining counts 2880 -> 0.
    OT period k (period 5, 6, ...): seconds_remaining counts 300 -> 0 within that period."""
    per = df["period"].to_numpy()
    sec = df["seconds_remaining"].to_numpy(dtype=float)
    reg = (2880 - sec) / 60
    ot = (2880 + (per - 5) * 300 + (300 - sec)) / 60
    return np.where(per <= 4, reg, ot)


def subset_masks(df: pd.DataFrame, p_baseline: np.ndarray | None, cfg: dict) -> dict[str, np.ndarray]:
    ev = cfg.get("eval", {})
    masks = {"all": np.ones(len(df), dtype=bool)}
    if p_baseline is not None:
        masks["contested"] = contested_mask(p_baseline, tuple(ev.get("contested_band", (0.25, 0.75))))
    masks["close_late"] = close_late_mask(df, ev.get("close_late_margin", 5))
    masks["early_game"] = early_game_mask(df)
    masks["not_garbage"] = not_garbage_mask(df)
    return masks


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_calibration(frames: dict[str, pd.DataFrame], out: Path, bins: int = 10) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=":", zorder=1)
    ax.text(0.97, 0.90, "perfect calibration", color=INK_2, fontsize=8, ha="right", rotation=45,
            rotation_mode="anchor", transform=ax.transData)
    for name, df in frames.items():
        t = calibration_table(df["y"], df["p"], bins=bins, weights=game_weights(df["game_id"]))
        ax.plot(t["mean_p"], t["mean_y"], color=COLORS[name], ls=LINESTYLES[name],
                marker=MARKERS[name], ms=6, mec="white", mew=1.5, label=name, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted P(home win)")
    ax.set_ylabel("Observed home win rate")
    title = "Calibration" if len(frames) > 1 else f"Calibration — {next(iter(frames))}"
    ax.set_title(title, loc="left")
    _legend(ax, len(frames), loc="upper left")
    _save(fig, out)


def logloss_by_phase(frames: dict[str, pd.DataFrame], reps: int, seed: int) -> pd.DataFrame:
    rows = []
    for name, df in frames.items():
        ph = phase_of(df)
        ll = per_event_log_loss(df["y"], df["p"])
        for phase in PHASES:
            m = (ph == phase).to_numpy()
            if not m.any():
                continue
            g = per_game_means(ll[m], df["game_id"].to_numpy()[m])
            lo, hi = bootstrap_ci(g, reps=reps, seed=seed)
            rows.append({"model": name, "phase": phase, "log_loss": float(g.mean()),
                         "ci_lo": lo, "ci_hi": hi, "n_games": len(g), "n_events": int(m.sum())})
    return pd.DataFrame(rows)


def fig_logloss_by_phase(table: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    models = [m for m in MODELS if m in set(table["model"])]
    offsets = np.linspace(-0.12, 0.12, len(models)) if len(models) > 1 else [0.0]
    for off, name in zip(offsets, models):
        t = table[table["model"] == name].set_index("phase").reindex(PHASES).dropna(subset=["log_loss"])
        x = np.array([PHASES.index(ph) for ph in t.index]) + off
        yerr = np.vstack([t["log_loss"] - t["ci_lo"], t["ci_hi"] - t["log_loss"]])
        ax.errorbar(x, t["log_loss"], yerr=yerr, color=COLORS[name], ls=LINESTYLES[name],
                    marker=MARKERS[name], ms=6, mec="white", mew=1.5, capsize=3, elinewidth=1,
                    label=name, zorder=3)
    ax.axhline(COIN_FLIP_LL, color=AXIS, lw=1, ls=":", zorder=1)
    ax.text(len(PHASES) - 0.55, COIN_FLIP_LL, "coin flip (0.693)", color=INK_2, fontsize=8,
            va="bottom", ha="right")
    ax.set_xticks(range(len(PHASES)), PHASES)
    ax.set_xlim(-0.5, len(PHASES) - 0.5)
    ax.set_ylim(0, max(COIN_FLIP_LL * 1.08, float(table["ci_hi"].max()) * 1.05))
    ax.set_xlabel("Game phase of the event")
    ax.set_ylabel("Log loss (game-weighted)")
    title = "Log loss by game phase" if len(models) > 1 else f"Log loss by game phase — {models[0]}"
    ax.set_title(title, loc="left")
    if len(models) > 1:
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=COLORS[m], ls=LINESTYLES[m], marker=MARKERS[m], ms=6,
                          mec="white", mew=1.5, label=m) for m in models]
        ax.legend(handles=handles, loc="lower left")
    _save(fig, out)


def pick_example_game(df: pd.DataFrame, game_id: str | None = None) -> str:
    """A close, back-and-forth game: final margin <= 5, most lead changes; deterministic."""
    if game_id is not None:
        if game_id not in set(df["game_id"]):
            raise ValueError(f"game_id {game_id} not in predictions")
        return game_id
    g = df.sort_values(["game_id", "event_idx"]).groupby("game_id")
    sign = np.sign(df.sort_values(["game_id", "event_idx"])["score_diff"])
    changes = (sign.groupby(df.sort_values(["game_id", "event_idx"])["game_id"])
               .apply(lambda s: int(((s != 0) & (s != s.shift()) & (s.shift().fillna(0) != 0)).sum())))
    final_margin = g["score_diff"].last().abs()
    close = changes[final_margin <= 5]
    pool = close if len(close) else changes
    return str(pool.sort_values(ascending=False, kind="stable").index[0])


def _matchup_label(game_id: str, games_dir: Path | None, season: str) -> str | None:
    if games_dir is None:
        return None
    path = games_dir / f"games_{season}.parquet"
    if not path.exists():
        return None
    g = pd.read_parquet(path)
    g["game_id"] = g["game_id"].astype(str).str.zfill(10)
    row = g[g["game_id"] == game_id]
    if row.empty:
        return None
    r = row.iloc[0]
    date = pd.to_datetime(r["game_date"]).strftime("%b %d, %Y")
    return f"{r['away_team']} {int(r['away_pts'])} @ {r['home_team']} {int(r['home_pts'])}, {date}"


def fig_example_game(frames: dict[str, pd.DataFrame], out: Path, game_id: str | None,
                     games_dir: Path | None) -> str:
    ref = next(iter(frames.values()))
    gid = pick_example_game(ref, game_id)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    one = ref[ref["game_id"] == gid].sort_values("event_idx")
    t = elapsed_minutes(one)
    end = float(t.max())
    for q in [12, 24, 36] + list(np.arange(48, end, 5)):
        ax.axvline(q, color=GRID, lw=1, zorder=1)
    ax.axhline(0.5, color=AXIS, lw=1, ls=":", zorder=1)
    for name, df in frames.items():
        d = df[df["game_id"] == gid].sort_values("event_idx")
        ax.plot(elapsed_minutes(d), d["p"], color=COLORS[name], ls=LINESTYLES[name],
                lw=1.6 if len(frames) > 1 else 2, label=name, zorder=3)
    ax.set_xlim(0, max(48, end))
    ax.set_ylim(0, 1)
    ticks = [0, 12, 24, 36, 48] + ([] if end <= 48 else [round(end)])
    ax.set_xticks(ticks)
    ax.set_xlabel("Minutes played")
    ax.set_ylabel("P(home win)")
    season = str(one["season"].iloc[0]) if "season" in one.columns else ""
    matchup = _matchup_label(gid, games_dir, season)
    outcome = "home win" if int(one["y"].iloc[0]) == 1 else "away win"
    sub = matchup if matchup else f"game {gid}"
    ax.set_title(f"Win probability through one game\n{sub} ({outcome})", loc="left")
    _legend(ax, len(frames), loc="upper left", ncol=len(frames))
    _save(fig, out)
    return gid


def fig_feature_importance(tables: list[pd.DataFrame], out: Path) -> None:
    imp = pd.concat(tables, ignore_index=True)
    models = [m for m in MODELS if m in set(imp["model"])]
    order = (imp.groupby("group")["delta_mean"].mean().sort_values(ascending=True).index.tolist())
    fig_h = 0.45 * len(order) * max(1, len(models) * 0.55) + 1.2
    fig, ax = plt.subplots(figsize=(6.2, fig_h))
    height = 0.8 / len(models)
    for i, name in enumerate(models):
        t = imp[imp["model"] == name].set_index("group").reindex(order)
        y = np.arange(len(order)) - (i - (len(models) - 1) / 2) * height
        ok = t["delta_mean"].notna().to_numpy()
        ax.barh(y[ok], t["delta_mean"][ok], height=height * 0.85, color=COLORS[name],
                edgecolor="white", linewidth=1, label=name, zorder=3)
        ax.errorbar(t["delta_mean"][ok], y[ok], xerr=t["delta_std"][ok], fmt="none",
                    ecolor=INK_2, elinewidth=1, capsize=2, zorder=4)
    ax.axvline(0, color=AXIS, lw=1, zorder=2)
    nice = {"score": "Score", "time": "Time", "possession": "Possession",
            "fouls_timeouts": "Fouls / timeouts", "elo": "Elo", "event_type": "Event type"}
    ax.set_yticks(range(len(order)), [nice.get(g, g) for g in order])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Increase in validation log loss when the group is shuffled")
    title = "Feature-group importance" if len(models) > 1 else f"Feature-group importance — {models[0]}"
    ax.set_title(title, loc="left")
    _legend(ax, len(models), loc="lower right")
    _save(fig, out)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def table_main_results(frames: dict[str, pd.DataFrame], p_baseline: np.ndarray | None,
                       cfg: dict, reps: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref = next(iter(frames.values()))
    masks = subset_masks(ref, p_baseline, cfg)
    gids = ref["game_id"].to_numpy()
    rows, paired = [], []
    for subset, m in masks.items():
        if not m.any():
            continue
        base_ll = None
        if p_baseline is not None:
            base_ll = per_game_means(per_event_log_loss(ref["y"][m], p_baseline[m]), gids[m]).mean()
        per_model_ll = {}
        for name, df in frames.items():
            ll_g = per_game_means(per_event_log_loss(df["y"][m], df["p"][m]), gids[m])
            br_g = per_game_means(per_event_brier(df["y"][m], df["p"][m]), gids[m])
            per_model_ll[name] = ll_g
            ll_lo, ll_hi = bootstrap_ci(ll_g, reps=reps, seed=seed)
            br_lo, br_hi = bootstrap_ci(br_g, reps=reps, seed=seed)
            rows.append({
                "subset": subset, "model": name,
                "n_games": len(ll_g), "n_events": int(m.sum()),
                "log_loss": ll_g.mean(), "ll_ci_lo": ll_lo, "ll_ci_hi": ll_hi,
                "brier": br_g.mean(), "br_ci_lo": br_lo, "br_ci_hi": br_hi,
                "skill_vs_baseline": (1 - ll_g.mean() / base_ll) if base_ll else np.nan,
            })
        if "LSTM" in per_model_ll:
            for other in [n for n in per_model_ll if n != "LSTM"]:
                diff, lo, hi = paired_bootstrap_diff(per_model_ll["LSTM"], per_model_ll[other],
                                                     reps=reps, seed=seed)
                paired.append({"subset": subset, "comparison": f"LSTM - {other}",
                               "log_loss_diff": diff, "ci_lo": lo, "ci_hi": hi,
                               "lstm_better": hi < 0, "lstm_worse": lo > 0})
    return pd.DataFrame(rows), pd.DataFrame(paired)


SUBSET_LABELS = {"all": "All events", "contested": "Contested", "close_late": "Close-late",
                 "early_game": "Early game", "not_garbage": "No garbage time"}


def _tex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#"))


def write_tex_table(df: pd.DataFrame, path: Path, caption: str, label: str,
                    align: str | None = None) -> None:
    """Minimal booktabs table (no jinja2 needed). \\input{} it, or paste it into main.tex."""
    align = align or ("l" + "r" * (df.shape[1] - 1))
    lines = [r"\begin{table}[H]", r"\centering", r"\small", rf"\begin{{tabular}}{{{align}}}",
             r"\toprule", " & ".join(_tex_escape(c) for c in df.columns) + r" \\", r"\midrule"]
    prev_first = None
    for _, row in df.iterrows():
        cells = [_tex_escape(v) for v in row.tolist()]
        if prev_first is not None and cells[0] != prev_first and cells[0] != "":
            lines.append(r"\midrule")
        prev_first = cells[0] if cells[0] != "" else prev_first
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
              r"\end{table}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")


def format_main_results(res: pd.DataFrame) -> pd.DataFrame:
    out = []
    last = None
    for _, r in res.iterrows():
        label = SUBSET_LABELS.get(r["subset"], r["subset"])
        out.append({
            "Subset": label if label != last else "",
            "Model": r["model"],
            "Games": f"{int(r['n_games']):,}",
            "Log loss (95% CI)": f"{r['log_loss']:.3f} ({r['ll_ci_lo']:.3f}--{r['ll_ci_hi']:.3f})",
            "Brier (95% CI)": f"{r['brier']:.3f} ({r['br_ci_lo']:.3f}--{r['br_ci_hi']:.3f})",
            "Skill": "--" if pd.isna(r["skill_vs_baseline"]) else f"{r['skill_vs_baseline']:+.3f}",
        })
        last = label
    return pd.DataFrame(out)


def table_dataset_summary(events: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts = split_by_season(events, cfg)
    s = split_summary(parts)
    labels = {
        "train": f"Train ({cfg['splits']['train'][0]} to {cfg['splits']['train'][-1]})",
        "val": f"Validation ({', '.join(cfg['splits']['val'])})",
        "holdout": f"Holdout ({', '.join(cfg['splits']['holdout'])})",
        "test": f"Test ({', '.join(cfg['splits']['test'])}, post-freeze)",
    }
    return pd.DataFrame({
        "Split": [labels.get(x, x) for x in s["split"]],
        "Games": [f"{int(x):,}" for x in s["n_games"]],
        "Events": [f"{int(x):,}" for x in s["n_events"]],
        "First game": [pd.to_datetime(x).strftime("%Y-%m-%d") if pd.notna(x) else "--" for x in s["first_game_date"]],
        "Last game": [pd.to_datetime(x).strftime("%Y-%m-%d") if pd.notna(x) else "--" for x in s["last_game_date"]],
        "Home win rate": [f"{x:.3f}" if pd.notna(x) else "--" for x in s["home_win_rate"]],
    })


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _fake_events(cfg: dict) -> pd.DataFrame:
    """Same synthetic games lstm.py --fake trains on (same seed and sizes)."""
    from nbawp.features.sequences import make_fake_events
    seasons = tuple(s for name in ["train", "val", "holdout"] for s in cfg["splits"][name])
    return make_fake_events(n_games_per_season=50, seasons=seasons, events_per_game=120,
                            seed=cfg["seed"])

def load_snapshot_importance(table_dir: Path, models_present: set[str]) -> list[pd.DataFrame]:
    """LR/GBM group importance written by baselines.py as ONE file
    (snapshot_group_importance.csv, model column 'lr' / 'gbm'). Looked up in the run's
    table folder first, then in reports/tables/. Only models that are being plotted are kept."""
    for folder in [table_dir, Path("reports/tables")]:
        path = folder / "snapshot_group_importance.csv"
        if path.exists():
            df = pd.read_csv(path)
            df["model"] = df["model"].astype(str).str.upper()
            print(f"  LR/GBM importance: {path}")
            return [g for name, g in df.groupby("model") if name in models_present]
    return []

def run_kind(fake: bool, tags: list[str | None]) -> str:
    """Which subfolder a run's outputs belong in: fake / smoke / real (same rule as lstm.py)."""
    if fake:
        return "fake"
    if any(t and "smoke" in t for t in tags):
        return "smoke"
    return "real"


def main() -> None:
    p = argparse.ArgumentParser(description="Make the paper's figures and tables.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--events", default=None, help="events.parquet (omit with --fake)")
    p.add_argument("--fake", action="store_true", help="use synthetic games; outputs go to */fake/")
    p.add_argument("--split", default="val", choices=["val", "holdout", "test"])
    p.add_argument("--lstm-tag", default=None)
    p.add_argument("--lr-tag", default=None)
    p.add_argument("--gbm-tag", default=None)
    p.add_argument("--baseline", default=None,
                   help="score+time LR predictions parquet (enables the contested subset)")
    p.add_argument("--example-game", default=None, help="game_id for the example-game figure")
    p.add_argument("--pred-dir", default="reports/predictions")
    p.add_argument("--kind", default=None, choices=["real", "smoke", "fake"],
                   help="output subfolder; default: fake if --fake, smoke if a tag contains 'smoke', else real")
    p.add_argument("--fig-dir", default=None, help="default: reports/figures/<kind>")
    p.add_argument("--table-dir", default=None, help="default: reports/tables/<kind>")
    p.add_argument("--games-dir", default="data/processed",
                   help="folder with games_<season>.parquet, for team names in the example game")
    args = p.parse_args()

    cfg = load_config(args.config)
    reps = int(cfg.get("eval", {}).get("bootstrap_reps", 1000))
    bins = int(cfg.get("eval", {}).get("calib_bins", 10))
    seed = int(cfg["seed"])
    _style()

    if args.fake:
        events = _fake_events(cfg)
        events["game_id"] = events["game_id"].astype(str)
        model_suffix = "_fake"
    else:
        if args.events is None:
            raise SystemExit("Provide --events data/processed/events.parquet (or use --fake)")
        events = load_events(args.events)
        model_suffix = ""

    pred_dir = Path(args.pred_dir)
    tags = {"LR": args.lr_tag, "GBM": args.gbm_tag, "LSTM": args.lstm_tag}
    kind = args.kind or run_kind(args.fake, list(tags.values()))
    fig_dir = Path(args.fig_dir) if args.fig_dir else Path("reports/figures") / kind
    table_dir = Path(args.table_dir) if args.table_dir else Path("reports/tables") / kind
    table_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {fig_dir}/ and {table_dir}/  (kind = {kind})")
    paths = {}
    for name in MODELS:
        path = resolve_prediction_path(pred_dir, FILE_PREFIX[name] + model_suffix, tags[name], args.split)
        if path is not None:
            paths[name] = path
            print(f"{name}: {path}")
        else:
            print(f"{name}: no {args.split} predictions found - skipped")

    frames = load_model_frames(paths, events)
    baseline_path = Path(args.baseline) if args.baseline else None
    if baseline_path is None:
        auto = pred_dir / f"score_time_lr{model_suffix}_{args.split}.parquet"
        if auto.exists():
            baseline_path = auto
            print(f"Baseline (score+time LR): {auto}")
    p_base = attach_baseline(frames, baseline_path)
    if p_base is None:
        print("No --baseline given: contested subset and skill-vs-baseline are skipped")

    n_games = next(iter(frames.values()))["game_id"].nunique()
    print(f"Comparing {', '.join(frames)} on {len(next(iter(frames.values()))):,} shared events "
          f"from {n_games:,} games ({args.split})\n")

    sfx = "" if args.split == "val" else f"_{args.split}"

    fig_calibration(frames, fig_dir / f"calibration{sfx}.png", bins=bins)

    phase_tab = logloss_by_phase(frames, reps=reps, seed=seed)
    fig_logloss_by_phase(phase_tab, fig_dir / f"logloss_by_phase{sfx}.png")
    phase_tab.to_csv(table_dir / f"logloss_by_phase{sfx}.csv", index=False)

    games_dir = None if args.fake else Path(args.games_dir)
    gid = fig_example_game(frames, fig_dir / f"example_game{sfx}.png",
                           args.example_game, games_dir)
    print(f"  example game: {gid}")

    imp_tables = load_snapshot_importance(table_dir, set(frames))
    for name in MODELS:
        if name in {t["model"].iloc[0] for t in imp_tables}:
            continue
        tag = tags[name]
        base = f"{FILE_PREFIX[name]}{model_suffix}"
        cands = ([table_dir / f"{base}_{tag}_group_importance.csv"] if tag else []) + \
                [table_dir / f"{base}_group_importance.csv"]
        found = next((c for c in cands if c.exists()), None)
        if found is not None:
            t = pd.read_csv(found)
            t["model"] = name
            imp_tables.append(t)
    if imp_tables:
        fig_feature_importance(imp_tables, fig_dir / f"feature_importance.png")
    else:
        print("  no *_group_importance.csv found (run with --interpret) - importance figure skipped")

    res, paired = table_main_results(frames, p_base, cfg, reps=reps, seed=seed)
    res.to_csv(table_dir / f"main_results{sfx}.csv", index=False)
    write_tex_table(format_main_results(res), table_dir / f"main_results{sfx}.tex",
                    caption=f"Results on the {args.split} split, game-weighted. Lower log loss / Brier is better.",
                    label=f"tab:main{sfx}", align="llrlll")
    if not paired.empty:
        paired.to_csv(table_dir / f"paired_vs_lstm{sfx}.csv", index=False)
        print(f"  wrote {table_dir / f'paired_vs_lstm{sfx}.csv'}")

    summary = table_dataset_summary(events, cfg)
    summary.to_csv(table_dir / f"dataset_summary.csv", index=False)
    write_tex_table(summary, table_dir / f"dataset_summary.tex",
                    caption="Dataset summary by split.", label="tab:data", align="lrrccc")

    print("\nMain results:")
    print(res[["subset", "model", "n_games", "log_loss", "ll_ci_lo", "ll_ci_hi", "brier"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
