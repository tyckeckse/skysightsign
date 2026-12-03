from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import xgboost as xgb

import train_model


class CloudEvaluationSplitTest(unittest.TestCase):
    def test_promotion_holdout_contains_only_rows_after_tuning(self):
        rows = list(range(501))
        tune, holdout = train_model.cloud_evaluation_slices(400, len(rows) - 400)

        self.assertEqual(rows[tune], list(range(400, 450)))
        self.assertEqual(rows[holdout], list(range(450, 501)))


class LoadChampionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "model.ubj"
        self.meta = Path(self.tmp.name) / "meta.json"
        self.meta.write_text('{"cloud_target": "okta"}', encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _save_model(self, names: list[str]):
        x = np.arange(20.0 * len(names)).reshape(20, len(names))
        data = xgb.DMatrix(x, label=x[:, 0], feature_names=names)
        xgb.train({"max_depth": 2}, data, num_boost_round=2).save_model(self.path)

    def test_missing_file_means_no_champion(self):
        self.assertIsNone(train_model.load_champion(self.path, self.meta))

    def test_loads_model_with_known_features(self):
        names = train_model.FEATURE_ORDER[:2]
        self._save_model(names)
        self.assertEqual(train_model.load_champion(self.path, self.meta).feature_names, names)

    def test_percentage_model_is_replaced_without_a_duel(self):
        self._save_model(train_model.FEATURE_ORDER[:2])
        self.meta.write_text('{"target": "smhi_observed_cloud_cover_pct"}', encoding="utf-8")
        self.assertIsNone(train_model.load_champion(self.path, self.meta))

    def test_model_with_unknown_features_is_not_a_champion(self):
        self._save_model(["unknown_a", "unknown_b"])
        self.assertIsNone(train_model.load_champion(self.path, self.meta))

    def test_unreadable_file_raises_instead_of_forcing_promotion(self):
        self.path.write_bytes(b"broken")
        with self.assertRaises(xgb.core.XGBoostError):
            train_model.load_champion(self.path, self.meta)


class TrainLockTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lock = Path(self.tmp.name) / "train.lock"

    def tearDown(self):
        self.tmp.cleanup()

    def test_second_run_is_blocked_and_lock_is_released(self):
        with train_model.train_lock(self.lock) as first:
            with train_model.train_lock(self.lock) as second:
                self.assertTrue(first)
                self.assertFalse(second)
        self.assertFalse(self.lock.exists())

    def test_stale_lock_is_taken_over(self):
        self.lock.touch()
        old = time.time() - train_model.STALE_LOCK_SECONDS - 60
        os.utime(self.lock, (old, old))
        with train_model.train_lock(self.lock) as acquired:
            self.assertTrue(acquired)


if __name__ == "__main__":
    unittest.main()
