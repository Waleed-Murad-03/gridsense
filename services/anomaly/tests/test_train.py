from __future__ import annotations

import unittest

import pandas as pd

from train import score_meters


class ScoreMetersTests(unittest.TestCase):
    def test_final_scores_have_required_schema_and_global_rank(self) -> None:
        unsupervised = pd.DataFrame(
            {
                "meter_id": ["M1", "M2", "M3"],
                "category": ["household"] * 3,
                "baseline_rank": [0.2, 0.6, 1.0],
                "iforest_rank": [0.2, 0.6, 1.0],
                "lof_rank": [0.2, 0.6, 1.0],
                "baseline_reasons": ["zero_share:+1.0σ"] * 3,
            }
        )
        supervised = pd.DataFrame(
            {
                "meter_id": ["M1", "M2", "M3"],
                "category": ["household"] * 3,
                "logistic_probability": [0.8, 0.5, 0.2],
            }
        )
        scores = score_meters(
            pd.DataFrame({"meter_id": ["M1", "M2", "M3"]}),
            {
                "unsupervised_scores": unsupervised,
                "supervised_scores": supervised,
                "supervised_weight": 0.25,
                "run_id": "test-run",
                "model_version": "0.1.0",
            },
        )
        self.assertEqual(
            scores.columns.tolist(),
            ["meter_id", "run_id", "score", "rank", "reasons", "model_version"],
        )
        self.assertEqual(scores.meter_id.tolist(), ["M3", "M2", "M1"])
        self.assertEqual(scores["rank"].tolist(), [1, 2, 3])
        self.assertTrue(scores.score.between(0, 1).all())
        self.assertAlmostEqual(scores.score.tolist()[0], 5 / 6)


if __name__ == "__main__":
    unittest.main()
