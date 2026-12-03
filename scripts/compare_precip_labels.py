"""One-off experiment: pick the precipitation label by hand-written rules (today) or as the most likely class?

Also tests precipitation from the five extra weather models as inputs. Same split as the live training:
oldest 80 % train, next 10 % tune (early stopping, rule threshold), newest 10 % holdout. Does not touch the live model.
"""
from __future__ import annotations

import pickle
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
import xgboost as xgb

from extra_models import EXTRA_MODELS
from model_common import UPPSALA_LAT, UPPSALA_LON
from precip_model import (
    CLASS_TO_ID,
    PRECIP_XGB_PARAMS,
    build_precip_features,
    choose_precip_threshold,
    classify_precip_probs,
    fetch_smhi_precip_obs,
)
from train_model import DEFAULT_HISTORY_DAYS, FORECAST_HISTORY_URL, fetch_history

SEEDS = [42, 7, 123]
EXTRA_PRECIP = [f"extra_precip_{m}" for m in EXTRA_MODELS]


def fetch_extra_precip(times: list[str]) -> dict[str, np.ndarray]:
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    params = {
        "latitude": f"{UPPSALA_LAT:.4f}", "longitude": f"{UPPSALA_LON:.4f}",
        "start_date": (end - timedelta(days=DEFAULT_HISTORY_DAYS)).isoformat(), "end_date": end.isoformat(),
        "hourly": "precipitation", "models": ",".join(EXTRA_MODELS), "timezone": "UTC",
    }
    response = requests.get(FORECAST_HISTORY_URL, params=params, timeout=300)
    response.raise_for_status()
    hourly = response.json()["hourly"]
    index = {t: i for i, t in enumerate(hourly["time"])}
    out = {}
    for model, name in zip(EXTRA_MODELS, EXTRA_PRECIP):
        series = hourly.get(f"precipitation_{model}") or []
        out[name] = np.array([series[index[t]] if t in index and series[index[t]] is not None else np.nan for t in times], dtype=float)
    return out


def load(cache: Path):
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    data = fetch_history(DEFAULT_HISTORY_DAYS)
    obs = fetch_smhi_precip_obs()
    x, y, keep = build_precip_features(data.times, data.weather, obs)
    extra = fetch_extra_precip(data.times)
    index = {t[:16]: i for i, t in enumerate(data.times)}
    rows = [index[dt.strftime("%Y-%m-%dT%H:%M")] for dt in keep]
    x_extra = np.column_stack([extra[name][rows] for name in EXTRA_PRECIP])
    result = (x, y, x_extra)
    cache.write_bytes(pickle.dumps(result))
    return result


def scores(y: np.ndarray, pred: np.ndarray) -> dict:
    def hit_prec(true_pos, pred_pos):
        hit = float(np.mean(pred_pos[true_pos])) if true_pos.any() else float("nan")
        prec = float(np.mean(true_pos[pred_pos])) if pred_pos.any() else float("nan")
        return hit, prec
    wet_hit, wet_prec = hit_prec(y > 0, pred > 0)
    rain_hit, rain_prec = hit_prec(y == CLASS_TO_ID["Regn"], pred == CLASS_TO_ID["Regn"])
    snow_hit, snow_prec = hit_prec(y == CLASS_TO_ID["Sno"], pred == CLASS_TO_ID["Sno"])
    return {"acc": float(np.mean(pred == y)), "wet_share": float(np.mean(pred > 0)),
            "wet_hit": wet_hit, "wet_prec": wet_prec, "rain_hit": rain_hit, "rain_prec": rain_prec,
            "snow_hit": snow_hit, "snow_prec": snow_prec}


def show(name: str, rows: list[dict]) -> None:
    s = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    print(f"{name:30} acc {s['acc']:.3f}  shown wet {s['wet_share']:.3f}  "
          f"wet hit/prec {s['wet_hit']:.2f}/{s['wet_prec']:.2f}  rain {s['rain_hit']:.2f}/{s['rain_prec']:.2f}  "
          f"snow {s['snow_hit']:.2f}/{s['snow_prec']:.2f}", flush=True)


def main() -> None:
    x, y, x_extra = load(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("precip_data.pkl"))
    split = int(len(x) * 0.8)
    hold = split + (len(x) - split) // 2
    tune, holdout = slice(split, hold), slice(hold, len(x))
    print(f"rows: train {split}, tune {hold - split}, holdout {len(x) - hold}")
    print("holdout classes (none, rain, snow, sleet):", np.bincount(y[holdout], minlength=4).tolist())
    print("extra precip present in holdout:", float(np.mean(np.isfinite(x_extra[holdout]))))

    for label, features in [("today's inputs", x), ("+ extra models", np.hstack([x, x_extra]))]:
        rules, argmax = [], []
        for seed in SEEDS:
            dtrain = xgb.DMatrix(features[:split], label=y[:split])
            dtune = xgb.DMatrix(features[tune], label=y[tune])
            booster = xgb.train({**PRECIP_XGB_PARAMS, "seed": seed}, dtrain, num_boost_round=250,
                                evals=[(dtune, "tune")], verbose_eval=False,
                                callbacks=[xgb.callback.EarlyStopping(rounds=30, save_best=True)])
            threshold, _ = choose_precip_threshold(booster.predict(dtune), y[tune])
            probs = booster.predict(xgb.DMatrix(features[holdout]))
            rule_pred = np.array([CLASS_TO_ID[classify_precip_probs(p, precip_threshold=threshold)["precip_label"]] for p in probs])
            rules.append(scores(y[holdout], rule_pred))
            argmax.append(scores(y[holdout], probs.argmax(axis=1)))
        show(f"rules, {label}", rules)
        show(f"most likely, {label}", argmax)


if __name__ == "__main__":
    main()
