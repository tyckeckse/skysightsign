"""Shared constants, cyclical time features, and JSON/legacy-pickle metadata helpers."""
from __future__ import annotations

import json
import math
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
UPPSALA_LAT = 59.8586
UPPSALA_LON = 17.6389

# Hourly Open-Meteo fields shared by the solar and precipitation models.
WEATHER_FEATURES = [
    "cloud_cover",
    "precipitation",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "relative_humidity_2m",
]

# Forecast for the hour before and after, so a model can see a front arriving early or late.
NEIGHBOR_FIELDS = ["cloud_cover", "cloud_cover_low", "precipitation"]
CLOUD_NEIGHBOR_FEATURES = ["cloud_cover_prev", "cloud_cover_next", "cloud_cover_low_prev", "cloud_cover_low_next"]
PRECIP_NEIGHBOR_FEATURES = ["precipitation_prev", "precipitation_next"]


def add_neighbor_hours(hourly: dict) -> None:
    """Add <field>_prev and <field>_next series to `hourly`, shifted one step; the series ends become None."""
    for field in NEIGHBOR_FIELDS:
        values = list(hourly.get(field) or [])
        hourly[f"{field}_prev"] = [None] + values[:-1] if values else []
        hourly[f"{field}_next"] = values[1:] + [None] if values else []


SOLAR_MODEL_FILE = "uppsala_solar_model.ubj"
SOLAR_META_FILE = "uppsala_solar_meta.json"
PRECIP_MODEL_FILE = "uppsala_precip_model.ubj"
PRECIP_META_FILE = "uppsala_precip_meta.json"

# SMHI reports cloud cover in oktas (eighths of the sky): 0, 13, 25 ... 100 %.
OKTA_PCT = 12.5


def to_okta(cloud_pct):
    """Observed cloud cover in % -> okta 0..8."""
    return np.clip(np.rint(np.asarray(cloud_pct, dtype=float) / OKTA_PCT), 0, 8).astype(int)


def cloud_from_okta_probs(probs):
    """Probabilities for okta 0..8 (one row per hour) -> forecast in %, at the median okta.

    The median is the okta where the probabilities, added up from 0, first reach 50 %.
    It gives the lowest average error, and unlike the mean it does not hedge toward the middle.
    """
    median = np.argmax(np.cumsum(np.atleast_2d(probs), axis=1) >= 0.5, axis=1)
    return median * OKTA_PCT


def day_of_year(dt: datetime) -> int:
    return int(dt.strftime("%j"))


def time_features(dt: datetime) -> dict[str, float]:
    """Cyclical hour-of-day and day-of-year features in UTC."""
    two_pi = 2.0 * math.pi
    hour = dt.hour
    doy = day_of_year(dt)
    return {
        "hour_sin": math.sin(two_pi * hour / 24.0),
        "hour_cos": math.cos(two_pi * hour / 24.0),
        "doy_sin": math.sin(two_pi * doy / 365.25),
        "doy_cos": math.cos(two_pi * doy / 365.25),
    }


def resolve_meta_path(json_path: Path) -> Path | None:
    """Return the JSON metadata path if present, falling back to a legacy .pkl file."""
    if json_path.exists():
        return json_path
    legacy_path = json_path.with_suffix(".pkl")
    if legacy_path.exists():
        return legacy_path
    return None


def load_meta(json_path: Path) -> dict[str, Any] | None:
    """Load model metadata from JSON, with read fallback to legacy .pkl state archives."""
    actual = resolve_meta_path(json_path)
    if actual is None:
        return None
    if actual.suffix == ".pkl":
        with actual.open("rb") as f:
            data = pickle.load(f)
    else:
        data = json.loads(actual.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def save_meta(json_path: Path, payload: dict[str, Any]) -> None:
    """Write model metadata as UTF-8 JSON and clean up any legacy .pkl sibling."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    json_path.write_text(text, encoding="utf-8")
    legacy_path = json_path.with_suffix(".pkl")
    if legacy_path != json_path:
        legacy_path.unlink(missing_ok=True)
