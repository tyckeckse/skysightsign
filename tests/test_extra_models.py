from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import extra_models as devil


def _response(hourly: dict) -> mock.Mock:
    response = mock.Mock()
    response.json.return_value = {"hourly": hourly}
    response.raise_for_status.return_value = None
    return response


class AddExtraCloudTest(unittest.TestCase):
    def test_aligns_on_time_and_fills_gaps_with_none(self):
        hourly = {"time": ["T1", "T2"]}
        extra = {"time": ["T2"], **{f"cloud_cover_{m}": [80] for m in devil.EXTRA_MODELS}}
        with mock.patch.object(devil.requests, "get", return_value=_response(extra)) as get:
            devil.add_extra_cloud("url", {"hourly": "x", "daily": "y", "latitude": "1"}, hourly)
        self.assertEqual(hourly["extra_cloud_dmi_seamless"], [None, 80])
        sent = get.call_args.kwargs["params"]
        self.assertEqual(sent["models"], ",".join(devil.EXTRA_MODELS))
        self.assertNotIn("daily", sent)

    def test_failed_request_gives_none(self):
        hourly = {"time": ["T1"]}
        with mock.patch.object(devil.requests, "get", side_effect=requests.ConnectionError):
            devil.add_extra_cloud("url", {}, hourly)
        self.assertEqual(hourly["extra_cloud_gfs_seamless"], [None])


if __name__ == "__main__":
    unittest.main()
