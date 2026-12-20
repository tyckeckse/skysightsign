from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_model


def _response(payload: dict) -> mock.Mock:
    response = mock.Mock()
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


class DateChunksTest(unittest.TestCase):
    def test_splits_without_gaps_or_overlap(self):
        chunks = train_model._date_chunks(date(2023, 1, 1), date(2025, 1, 10), chunk_days=365)
        self.assertEqual(
            chunks,
            [
                (date(2023, 1, 1), date(2023, 12, 31)),
                (date(2024, 1, 1), date(2024, 12, 30)),
                (date(2024, 12, 31), date(2025, 1, 10)),
            ],
        )

    def test_single_chunk_when_range_fits(self):
        chunks = train_model._date_chunks(date(2026, 1, 1), date(2026, 1, 30), chunk_days=365)
        self.assertEqual(chunks, [(date(2026, 1, 1), date(2026, 1, 30))])


class RetryFetchTest(unittest.TestCase):
    def test_retries_transient_timeout_and_succeeds(self):
        side_effects = [requests.ReadTimeout("timeout"), _response({"hourly": {"time": ["T1"]}})]
        with mock.patch.object(train_model.requests, "get", side_effect=side_effects) as get, mock.patch.object(
            train_model.time, "sleep"
        ) as sleep:
            data = train_model._get_json_with_retry("https://example.test", {"a": "1"}, attempts=3)
        self.assertEqual(data, {"hourly": {"time": ["T1"]}})
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(train_model.FETCH_RETRY_BACKOFF_S)

    def test_raises_after_final_attempt(self):
        with mock.patch.object(train_model.requests, "get", side_effect=requests.ReadTimeout("timeout")) as get, mock.patch.object(
            train_model.time, "sleep"
        ):
            with self.assertRaises(requests.ReadTimeout):
                train_model._get_json_with_retry("https://example.test", {"a": "1"}, attempts=2)
        self.assertEqual(get.call_count, 2)


class FetchHistoryChunkingTest(unittest.TestCase):
    def test_concatenates_chunks_and_computes_neighbors_across_boundary(self):
        fields = list(dict.fromkeys(train_model.WEATHER_FEATURES + train_model.PRECIP_EXTRA_HOURLY + ["is_day"]))

        def fake_get(_url, params, timeout=120):
            start = params["start_date"]
            if start.startswith("2025"):
                times = ["2025-12-31T23:00"]
                cloud = [20.0]
            else:
                times = ["2026-01-01T00:00"]
                cloud = [80.0]
            hourly = {"time": times, **{f: [1.0] for f in fields}}
            hourly["cloud_cover"] = cloud
            return _response({"hourly": hourly})

        def fake_add_icon(_url, _params, hourly, timeout=120):
            for name in train_model.ICON_FEATURES:
                hourly[name] = [50.0] * len(hourly["time"])

        def fake_add_extra(_url, _params, hourly, timeout=120):
            for name in train_model.EXTRA_FEATURES + train_model.EXTRA_PRECIP_FEATURES:
                hourly[name] = [None] * len(hourly["time"])

        with mock.patch.object(
            train_model,
            "_date_chunks",
            return_value=[(date(2025, 1, 1), date(2025, 12, 31)), (date(2026, 1, 1), date(2026, 1, 1))],
        ), mock.patch.object(train_model.requests, "get", side_effect=fake_get), mock.patch.object(
            train_model, "add_icon_features", side_effect=fake_add_icon
        ) as icon_mock, mock.patch.object(
            train_model, "add_extra_models", side_effect=fake_add_extra
        ) as extra_mock, mock.patch.object(
            train_model, "fetch_smhi_cloud_obs", return_value={"2025-12-31T23:00": 25.0, "2026-01-01T00:00": 75.0}
        ):
            ds = train_model.fetch_history(history_days=366)

        self.assertEqual(ds.times, ["2025-12-31T23:00", "2026-01-01T00:00"])
        self.assertEqual(icon_mock.call_count, 2)
        self.assertEqual(extra_mock.call_count, 2)
        # Neighbor feature across the chunk boundary: hour 0 sees hour 1's cloud cover (80.0) as cloud_cover_next.
        self.assertEqual(ds.weather["cloud_cover_next"][0], 80.0)
        self.assertEqual(ds.weather["cloud_cover_prev"][1], 20.0)


if __name__ == "__main__":
    unittest.main()
