"""Cloud cover from five more weather models in Open-Meteo, used as extra inputs to the cloud model.

ICON is already a separate input. Beyond ~2 days some models stop (DMI, UKMO); their hours go in as missing,
which the model handles (checked offline: no loss in accuracy).
"""
from __future__ import annotations

import requests

# Same names in the live and archive APIs.
EXTRA_MODELS = ["dmi_seamless", "gfs_seamless", "ukmo_seamless", "meteofrance_seamless", "ecmwf_ifs025"]
EXTRA_FEATURES = [f"extra_cloud_{model}" for model in EXTRA_MODELS]


def add_extra_cloud(url: str, base_params: dict, hourly: dict, timeout: int = 120) -> None:
    """Fetch cloud cover from EXTRA_MODELS and add extra_cloud_* series to `hourly`, aligned on its "time" list.

    Hours a model does not cover (or a failed request) become None; XGBoost treats them as missing.
    """
    params = {key: value for key, value in base_params.items() if key not in ("hourly", "daily")}
    params.update({"hourly": "cloud_cover", "models": ",".join(EXTRA_MODELS)})
    try:
        response = requests.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        extra = response.json().get("hourly", {})
    except (requests.RequestException, ValueError):
        extra = {}

    index = {t: i for i, t in enumerate(extra.get("time", []))}
    for model, name in zip(EXTRA_MODELS, EXTRA_FEATURES):
        series = extra.get(f"cloud_cover_{model}") or []
        hourly[name] = [
            series[index[t]] if t in index and index[t] < len(series) else None for t in hourly.get("time", [])
        ]
