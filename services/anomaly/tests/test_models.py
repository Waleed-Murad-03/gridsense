from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from config import UNSUPERVISED_FEATURES
from models import fit_isolation_forest, fit_lof, robust_peer_baseline


def model_features() -> pd.DataFrame:
    rows = []
    for category in ("household", "commercial", "industrial"):
        for index in range(8):
            values = {
                name: float(index + 1)
                for name in UNSUPERVISED_FEATURES
            }
            values.update(
                {
                    "mean_kwh": float(index + 1),
                    "zero_share": index / 8,
                    "step_stat": (index - 3) / 10,
                    "silent_days": float(index),
                    "zero_streak_max": float(index * 2),
                }
            )
            rows.append(
                {"meter_id": f"{category}-{index}", "category": category, **values}
            )
    return pd.DataFrame(rows)


class UnsupervisedModelTests(unittest.TestCase):
    def test_baseline_clips_and_explains_largest_deviations(self) -> None:
        features = model_features().iloc[:8].copy()
        features.loc[7, ["mean_kwh", "zero_share", "step_stat"]] = [1000, 1, 10]
        scores, _ = robust_peer_baseline(features)
        outlier = scores.loc[scores.meter_id.eq("household-7")].iloc[0]
        self.assertGreater(outlier.baseline_score, 5.0)
        self.assertLess(outlier.baseline_score, 10.0)
        self.assertIn("mean_kwh", outlier.baseline_reasons)
        self.assertIn("step_stat", outlier.baseline_reasons)
        self.assertTrue(scores.baseline_rank.between(0, 1).all())

    def test_isolation_forest_averages_seed_scores_and_ranks_by_category(self) -> None:
        features = model_features()
        scores, models = fit_isolation_forest(
            features, seeds=(42, 43), n_estimators=10
        )
        self.assertEqual(len(models), 3)
        self.assertTrue(all(len(model.estimators) == 2 for model in models.values()))
        self.assertTrue(scores.iforest_rank.between(0, 1).all())
        self.assertEqual(scores.meter_id.nunique(), len(features))

    def test_lof_uses_training_outlier_factors_without_novelty(self) -> None:
        features = model_features()
        scores, models = fit_lof(features)
        self.assertEqual(len(models), 3)
        for model in models.values():
            self.assertFalse(model.detector.novelty)
            np.testing.assert_allclose(
                model.training_scores, -model.detector.negative_outlier_factor_
            )
        self.assertTrue(scores.lof_rank.between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
