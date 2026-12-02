"""One-off experiment: do the forecasts for the hour before and after help? Does not touch the live model."""
from __future__ import annotations

import numpy as np
import xgboost as xgb

from train_model import (
    DEFAULT_BOOST_ROUNDS,
    DEFAULT_EARLY_STOPPING_ROUNDS,
    DEFAULT_HISTORY_DAYS,
    FEATURE_ORDER,
    build_features,
    cloud_evaluation_slices,
    fetch_history,
    mae,
    split_temporal,
)

SEEDS = [42, 7, 123]


def neighbor_columns(data, keep_times, fields: list[str]) -> tuple[np.ndarray, list[str]]:
    """Forecast for hour-1 and hour+1 of each kept row (NaN at the ends of the series)."""
    index = {t[:16]: i for i, t in enumerate(data.times)}
    rows = np.array([index[dt.strftime("%Y-%m-%dT%H:%M")] for dt in keep_times])
    cols, names = [], []
    for field in fields:
        series = np.concatenate([[np.nan], data.weather[field], [np.nan]])  # padded so rows-1 and rows+1 exist
        cols += [series[rows], series[rows + 2]]
        names += [f"{field}_prev", f"{field}_next"]
    return np.column_stack(cols), names


def train_and_score(x, y, names, train_rows, tune, holdout, seed):
    params = {
        "objective": "reg:absoluteerror",
        "eval_metric": "mae",
        "max_depth": 4,
        "eta": 0.06,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "lambda": 1.0,
        "min_child_weight": 2.0,
        "seed": seed,
    }
    dtrain = xgb.DMatrix(x[:train_rows], label=y[:train_rows], feature_names=names)
    dtune = xgb.DMatrix(x[tune], label=y[tune], feature_names=names)
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        evals=[(dtune, "val")],
        callbacks=[xgb.callback.EarlyStopping(rounds=DEFAULT_EARLY_STOPPING_ROUNDS, metric_name="mae", save_best=True)],
        verbose_eval=False,
    )
    pred = booster.predict(xgb.DMatrix(x[holdout], feature_names=names), iteration_range=(0, booster.best_iteration + 1))
    return mae(y[holdout], pred), booster.best_iteration, booster


def main() -> None:
    data = fetch_history(DEFAULT_HISTORY_DAYS)
    x, y, keep_times = build_features(data)
    x_train, _, x_eval, _ = split_temporal(x, y)
    tune, holdout = cloud_evaluation_slices(len(x_train), len(x_eval))
    print(f"rows: train {len(x_train)}, tune {tune.stop - tune.start}, holdout {holdout.stop - holdout.start}")
    print(f"holdout: {keep_times[holdout.start]:%Y-%m-%d} to {keep_times[holdout.stop - 1]:%Y-%m-%d}")

    total, total_names = neighbor_columns(data, keep_times, ["cloud_cover"])
    low, low_names = neighbor_columns(data, keep_times, ["cloud_cover_low"])
    variants = {
        "A baseline": (x, FEATURE_ORDER),
        "B +cloud prev/next": (np.hstack([x, total]), FEATURE_ORDER + total_names),
        "C +low prev/next": (np.hstack([x, total, low]), FEATURE_ORDER + total_names + low_names),
    }
    for name, (features, names) in variants.items():
        scores, iters = [], []
        for seed in SEEDS:
            score, best_iter, booster = train_and_score(features, y, names, len(x_train), tune, holdout, seed)
            scores.append(score)
            iters.append(best_iter)
        print(f"{name:20} holdout MAE {np.mean(scores):.2f} (seeds {', '.join(f'{s:.2f}' for s in scores)}), best iter {iters}")
        if name.startswith("C"):
            gain = booster.get_score(importance_type="gain")
            top = sorted(gain.items(), key=lambda kv: kv[1], reverse=True)[:8]
            print("  most useful inputs:", ", ".join(f"{k} ({v:.0f})" for k, v in top))


if __name__ == "__main__":
    main()
