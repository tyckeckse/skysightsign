from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import extra_models


def _response(hourly: dict) -> mock.Mock:
    response = mock.Mock()
    response.json.return_value = {"hourly": hourly}
    response.raise_for_status.return_value = None
    return response


class AddExtraCloudTest(unittest.TestCase):
    def test_aligns_on_time_and_fills_gaps_with_none(self):
        hourly = {"time": ["T1", "T2"]}
        extra = {"time": ["T2"], **{f"cloud_cover_{m}": [80] for m in extra_models.EXTRA_MODELS},
                 **{f"precipitation_{m}": [1.5] for m in extra_models.EXTRA_MODELS}}
        with mock.patch.object(extra_models.requests, "get", return_value=_response(extra)) as get:
            extra_models.add_extra_models("url", {"hourly": "x", "daily": "y", "latitude": "1"}, hourly)
        self.assertEqual(hourly["extra_cloud_dmi_seamless"], [None, 80])
        self.assertEqual(hourly["extra_precip_dmi_seamless"], [None, 1.5])
        sent = get.call_args.kwargs["params"]
        self.assertEqual(sent["models"], ",".join(extra_models.EXTRA_MODELS))
        self.assertNotIn("daily", sent)

    def test_failed_request_gives_none(self):
        hourly = {"time": ["T1"]}
        with mock.patch.object(extra_models.requests, "get", side_effect=requests.ConnectionError):
            extra_models.add_extra_models("url", {}, hourly)
        self.assertEqual(hourly["extra_cloud_gfs_seamless"], [None])
        self.assertEqual(hourly["extra_precip_gfs_seamless"], [None])


if __name__ == "__main__":
    unittest.main()
