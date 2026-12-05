# nba-winprob

DS340 final project (Fall '26) — Christian & David.

We train and compare **logistic regression**, **gradient boosting**, and an **LSTM** that predict the home team's win probability after every play-by-play event, then freeze them and test prospectively on 2026-27 games.

## Repo layout

```
nba-winprob/
├── README.md
├── SETUP.md                    # git + env setup for both of us
├── docs/
│   ├── PLAN.md                 # timeline, milestones, who owns what
│   └── EVALUATION.md           # eval protocol incl. prof feedback (nontrivial preds, interpretability)
├── configs/
│   ├── default.yaml            # seasons, splits, freeze_date, hyperparams (frozen LSTM uses L = 35)
│   ├── seq20.yaml              # L = 20 run (validation comparison, after freeze)
│   └── seq50.yaml              # L = 50 run (validation comparison, after freeze)
├── data/                       # NOT committed (see data/README.md)
├── models/frozen/              # NOT committed: frozen lstm, lr, gbm, score_time_lr (+ ablations)
├── notebooks/                  # exploration only — real code lives in src/
├── src/nbawp/
│   ├── config.py               # load configs/*.yaml
│   ├── data/                   # download.py, clean.py                       (Chris)
│   ├── features/               # elo.py, snapshot.py (Chris), sequences.py (David)
│   ├── models/                 # baselines.py (Chris), lstm.py (David)
│   └── eval/
│       ├── splits.py           # season splits, whole games only            (both)
│       ├── metrics.py          # game-weighted log loss / Brier, subsets, bootstrap CIs (both)
│       ├── interpretability.py # LR coefficients, GBM gain, group permutation importance (both)
│       ├── prospective.py      # score the frozen LSTM on post-freeze 2026-27 games
│       ├── score_baselines.py  # score frozen LR / GBM / score+time LR on holdout or test
│       └── plots.py            # figures + tables for the paper
├── reports/
│   ├── predictions/            # <model>_<split>.parquet (val, holdout, test)
│   ├── figures/real/           # figures used in the paper (fake/ and smoke/ stay local)
│   └── tables/real/            # tables used in the paper (fake/ and smoke/ stay local)
└── tests/                      # leakage, metrics, cleaning, Elo, snapshot tests
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Pipeline

```bash
python -m nbawp.data.download  --config configs/default.yaml   # raw PBP -> data/raw/
python -m nbawp.data.clean     --config configs/default.yaml   # -> data/processed/events.parquet
python -m nbawp.features.elo   --config configs/default.yaml   # -> data/processed/elo.parquet
python -m nbawp.models.baselines --config configs/default.yaml # LR, GBM, score+time LR: val predictions + frozen models
python -m nbawp.models.lstm --events data/processed/events.parquet --tag seq35 --freeze --interpret

# after the freeze (models are never refit)
OMP_NUM_THREADS=1 python -m nbawp.eval.score_baselines --split holdout   # or --split test
python -m nbawp.eval.prospective --events data/processed/events.parquet  # frozen LSTM on post-freeze games
python -m nbawp.eval.plots --events data/processed/events.parquet --split val --lstm-tag seq35   # or holdout / test
```

`OMP_NUM_THREADS=1` avoids a macOS crash when LightGBM and PyTorch share a process.

## AI use

Per our proposal, Claude/other AI is used as a **tutor and debugger**. Pipeline, features, models, and eval code are written by us.
