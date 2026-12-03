"""One-off experiment: predict cloud cover as oktas (eighths of the sky) instead of a percentage plus the devil.

SMHI reports total cloud cover in oktas (0, 13, 25 ... 100 %). Three setups, scored on the same holdout:
  A  live: percentage model (absolute error) + overcast devil
  B  okta classes: one model gives a probability for each of the 9 oktas
  C  okta ordinal: 8 yes/no models "more than k oktas?", which keeps the order 0 < 1 < ... < 8
B and C forecast the median okta of their probabilities (the value that minimises absolute error).
Does not touch the live model.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

from overcast_devil import (
    EXTRA_FEATURES,
    apply_devil,
    choose_threshold,
    out_of_fold_predictions,
    overcast_probability,
    train_devil,
)
from train_model import (
    DEFAULT_EARLY_STOPPING_ROUNDS,
    DEFAULT_HISTORY_DAYS,
    FEATURE_ORDER,
    build_features,
    cloud_evaluation_slices,
    extra_matrix,
    fetch_history,
    split_temporal,
)

SEEDS = [42, 7, 123]
DEPTHS = [3, 4, 6]
ETAS = [0.03, 0.1]
OKTA_PCT = 12.5


def load_data(cache: Path):
    if cache.exists():
        d = np.load(cache)
        return d["x"], d["y"], d["extra"]
    data = fetch_history(DEFAULT_HISTORY_DAYS)
    x, y, keep_times = build_features(data)
    extra = extra_matrix(data, keep_times)
    np.savez(cache, x=x, y=y, extra=extra)
    return x, y, extra


def to_okta(pct: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(pct) / OKTA_PCT), 0, 8).astype(int)


def median_okta(probs: np.ndarray) -> np.ndarray:
    """First okta where the cumulative probability reaches 50 %."""
    return np.argmax(np.cumsum(probs, axis=1) >= 0.5, axis=1)


def scores(y_pct: np.ndarray, pred_pct: np.ndarray) -> dict:
    yo, po = to_okta(y_pct), to_okta(pred_pct)
    return {
        "mae": float(np.mean(np.abs(y_pct - pred_pct))),
        "exact": float(np.mean(yo == po)),
        "within1": float(np.mean(np.abs(yo - po) <= 1)),
        "overcast_hit": float(np.mean(po[yo == 8] == 8)),  # of overcast hours, share we called overcast
        "overcast_prec": float(np.mean(yo[po == 8] == 8)) if np.any(po == 8) else float("nan"),
        "clear_hit": float(np.mean(po[yo == 0] == 0)),
        "clear_prec": float(np.mean(yo[po == 0] == 0)) if np.any(po == 0) else float("nan"),
    }


def base_params(depth: int, eta: float, seed: int) -> dict:
    return {"max_depth": depth, "eta": eta, "subsample": 0.9, "colsample_bytree": 0.9,
            "lambda": 1.0, "min_child_weight": 2.0, "seed": seed}


def fit(params, x, y, tune_x, tune_y, metric):
    dtrain, dtune = xgb.DMatrix(x, label=y), xgb.DMatrix(tune_x, label=tune_y)
    return xgb.train({**params, "eval_metric": metric}, dtrain, num_boost_round=2000, evals=[(dtune, "val")],
                     callbacks=[xgb.callback.EarlyStopping(rounds=DEFAULT_EARLY_STOPPING_ROUNDS, save_best=True)],
                     verbose_eval=False)


def predict(booster, x):
    return booster.predict(xgb.DMatrix(x), iteration_range=(0, booster.best_iteration + 1))


def run_live(x, y, extra, n_train, tune, holdout, seed):
    """A: the live recipe (percentage model with its fixed params, devil threshold picked on the tune window)."""
    params = {**base_params(4, 0.06, seed), "objective": "reg:absoluteerror"}
    xt, yt = x[:n_train], y[:n_train]
    dtrain = xgb.DMatrix(xt, label=yt, feature_names=FEATURE_ORDER)
    dtune = xgb.DMatrix(x[tune], label=y[tune], feature_names=FEATURE_ORDER)
    booster = xgb.train({**params, "eval_metric": "mae"}, dtrain, num_boost_round=1000, evals=[(dtune, "val")],
                        callbacks=[xgb.callback.EarlyStopping(rounds=DEFAULT_EARLY_STOPPING_ROUNDS, save_best=True)],
                        verbose_eval=False)
    rounds = booster.best_iteration + 1

    def train_main(xs, ys):
        return xgb.train(params, xgb.DMatrix(xs, label=ys, feature_names=FEATURE_ORDER), num_boost_round=rounds)

    def base(rows):
        return booster.predict(xgb.DMatrix(x[rows], feature_names=FEATURE_ORDER), iteration_range=(0, rounds))

    devil = train_devil(xt, extra[:n_train], out_of_fold_predictions(xt, yt, train_main, FEATURE_ORDER), yt, FEATURE_ORDER)
    p_tune = overcast_probability(devil, x[tune], FEATURE_ORDER, extra[tune], base(tune))
    threshold, _, _ = choose_threshold(base(tune), p_tune, y[tune])
    hold_base = base(holdout)
    p_hold = overcast_probability(devil, x[holdout], FEATURE_ORDER, extra[holdout], hold_base)
    return hold_base, apply_devil(hold_base, p_hold, threshold)


def run_classes(x, okta, n_train, tune, holdout, params):
    """B: one 9-class model."""
    p = {**params, "objective": "multi:softprob", "num_class": 9}
    booster = fit(p, x[:n_train], okta[:n_train], x[tune], okta[tune], "mlogloss")
    return median_okta(predict(booster, x[holdout]))


def run_ordinal(x, okta, n_train, tune, holdout, params):
    """C: P(okta > k) for k = 0..7, turned into a probability per okta."""
    p = {**params, "objective": "binary:logistic"}
    above = np.column_stack([
        predict(fit(p, x[:n_train], (okta[:n_train] > k).astype(float), x[tune], (okta[tune] > k).astype(float),
                    "logloss"), x[holdout])
        for k in range(8)
    ])
    above = np.minimum.accumulate(above, axis=1)  # "more than k+1" can't be likelier than "more than k"
    cum_le = 1.0 - above  # P(okta <= k), k = 0..7
    return np.argmax(np.column_stack([cum_le, np.ones(len(cum_le))]) >= 0.5, axis=1)


def mean_scores(rows: list[dict]) -> dict:
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


def show(name: str, s: dict) -> None:
    print(f"{name:34} MAE {s['mae']:5.2f}  exact {s['exact']:.3f}  ±1 {s['within1']:.3f}  "
          f"overcast hit/prec {s['overcast_hit']:.2f}/{s['overcast_prec']:.2f}  "
          f"clear hit/prec {s['clear_hit']:.2f}/{s['clear_prec']:.2f}", flush=True)


def main() -> None:
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("oktas_data.npz")
    x, y, extra = load_data(cache)
    okta = to_okta(y)
    x_train, _, x_eval, _ = split_temporal(x, y)
    n_train = len(x_train)
    tune, holdout = cloud_evaluation_slices(n_train, len(x_eval))
    print(f"rows: train {n_train}, tune {tune.stop - tune.start}, holdout {holdout.stop - holdout.start}")
    print("okta counts in training:", np.bincount(okta[:n_train], minlength=9).tolist())
    yh = y[holdout]

    base_rows, live_rows = [], []
    for seed in SEEDS:
        base, live = run_live(x, y, extra, n_train, tune, holdout, seed)
        base_rows.append(scores(yh, base))
        live_rows.append(scores(yh, live))
    show("A0 percentage, no devil", mean_scores(base_rows))
    show("A  live: percentage + devil", mean_scores(live_rows))

    x_extra = np.hstack([x, extra])
    results = []
    for method, use_extra, depth, eta in itertools.product(["B classes", "C ordinal"], [False, True], DEPTHS, ETAS):
        features = x_extra if use_extra else x
        runner = run_classes if method.startswith("B") else run_ordinal
        rows = [scores(yh, runner(features, okta, n_train, tune, holdout, base_params(depth, eta, seed)) * OKTA_PCT)
                for seed in SEEDS]
        name = f"{method} {'+extra' if use_extra else '      '} d{depth} eta{eta}"
        s = mean_scores(rows)
        results.append((name, s))
        show(name, s)

    print("\nbest by MAE:")
    for name, s in sorted(results, key=lambda r: r[1]["mae"])[:5]:
        show(name, s)


if __name__ == "__main__":
    main()
