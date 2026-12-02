"""One-off experiment: do hour-before/after forecasts help the precipitation model? Does not touch the live model."""
from __future__ import annotations

import numpy as np
import xgboost as xgb

from compare_neighbors import neighbor_columns
from precip_model import (
    CLASS_TO_ID,
    DEFAULT_PRECIP_EARLY_STOPPING,
    DEFAULT_PRECIP_ROUNDS,
    PRECIP_FEATURE_ORDER,
    PRECIP_XGB_PARAMS,
    _binary_f1,
    _multiclass_logloss,
    build_precip_features,
    choose_precip_threshold,
    classify_precip_probs,
    fetch_smhi_precip_obs,
)
from train_model import DEFAULT_HISTORY_DAYS, fetch_history

SEEDS = [42, 7, 123]


def run(x, y, names, rounds, seed):
    split = int(len(x) * 0.8)
    holdout_start = split + (len(x) - split) // 2
    dtrain = xgb.DMatrix(x[:split], label=y[:split], feature_names=names)
    dtune = xgb.DMatrix(x[split:holdout_start], label=y[split:holdout_start], feature_names=names)
    booster = xgb.train(
        {**PRECIP_XGB_PARAMS, "seed": seed},
        dtrain,
        num_boost_round=rounds,
        evals=[(dtune, "tune")],
        callbacks=[xgb.callback.EarlyStopping(rounds=DEFAULT_PRECIP_EARLY_STOPPING, metric_name="mlogloss", save_best=True)],
        verbose_eval=False,
    )
    best = (0, booster.best_iteration + 1)
    threshold, _ = choose_precip_threshold(booster.predict(dtune, iteration_range=best), y[split:holdout_start])
    y_val = y[holdout_start:]
    probs = booster.predict(xgb.DMatrix(x[holdout_start:], feature_names=names), iteration_range=best)
    preds = np.array([CLASS_TO_ID[classify_precip_probs(p, precip_threshold=threshold)["precip_label"]] for p in probs])
    return {
        "acc": float(np.mean(preds == y_val)),
        "logloss": _multiclass_logloss(probs, y_val),
        "wet_f1": _binary_f1(y_val > 0, preds > 0),
        "iter": booster.best_iteration,
    }, booster


def main() -> None:
    data = fetch_history(DEFAULT_HISTORY_DAYS)
    x, y, keep_times = build_precip_features(data.times, data.weather, fetch_smhi_precip_obs())
    holdout_start = int(len(x) * 0.8) + (len(x) - int(len(x) * 0.8)) // 2
    print(f"rows {len(x)}, holdout {len(x) - holdout_start} from {keep_times[holdout_start]:%Y-%m-%d}, wet share {np.mean(y[holdout_start:] > 0):.1%}")
    print(f"always 'no precipitation' accuracy on holdout: {np.mean(y[holdout_start:] == 0):.4f}")

    precip, precip_names = neighbor_columns(data, keep_times, ["precipitation"])
    low, low_names = neighbor_columns(data, keep_times, ["cloud_cover_low"])
    variants = {
        "A today (cap 250)": (x, PRECIP_FEATURE_ORDER, DEFAULT_PRECIP_ROUNDS),
        "A cap 1000": (x, PRECIP_FEATURE_ORDER, 1000),
        "B +precip prev/next": (np.hstack([x, precip]), PRECIP_FEATURE_ORDER + precip_names, 1000),
        "C +low cloud too": (np.hstack([x, precip, low]), PRECIP_FEATURE_ORDER + precip_names + low_names, 1000),
    }
    for name, (features, names, rounds) in variants.items():
        results = [run(features, y, names, rounds, seed) for seed in SEEDS]
        scores = [r for r, _ in results]
        mean = {k: np.mean([s[k] for s in scores]) for k in ("acc", "logloss", "wet_f1")}
        print(
            f"{name:22} acc {mean['acc']:.4f} ({', '.join(f'{s['acc']:.4f}' for s in scores)})"
            f"  logloss {mean['logloss']:.4f}  wet F1 {mean['wet_f1']:.3f}  iter {[s['iter'] for s in scores]}"
        )
        if name.startswith("C"):
            gain = results[-1][1].get_score(importance_type="gain")
            top = sorted(gain.items(), key=lambda kv: kv[1], reverse=True)[:8]
            print("  most useful inputs:", ", ".join(f"{k} ({v:.0f})" for k, v in top))


if __name__ == "__main__":
    main()
