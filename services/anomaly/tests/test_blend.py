from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from blend import blend_scores, nested_blend_cv, select_blend_weight
from config import SUPERVISED_FEATURES


class BlendTests(unittest.TestCase):
    def test_industrial_scores_use_only_unsupervised_rank(self) -> None:
        unsupervised = pd.DataFrame(
            {
                "meter_id": ["H1", "H2", "H3", "I1", "I2", "I3"],
                "category": ["household"] * 3 + ["industrial"] * 3,
                "baseline_rank": [0.1, 0.5, 1.0, 0.1, 0.5, 1.0],
                "iforest_rank": [0.1, 0.5, 1.0, 0.1, 0.5, 1.0],
                "lof_rank": [0.1, 0.5, 1.0, 0.1, 0.5, 1.0],
            }
        )
        supervised = pd.DataFrame(
            {
                "meter_id": ["H1", "H2", "H3", "I1", "I2", "I3"],
                "category": ["household"] * 3 + ["industrial"] * 3,
                "logistic_probability": [0.9, 0.2, 0.1, 0.01, 0.5, 0.99],
            }
        )
        result = blend_scores(unsupervised, supervised, weight=0.5).set_index("meter_id")
        self.assertAlmostEqual(result.loc["I1", "score"], 0.1)
        self.assertAlmostEqual(result.loc["I2", "score"], 0.5)
        self.assertAlmostEqual(result.loc["I3", "score"], 1.0)
        self.assertEqual(result.loc["I1", "supervised_weight"], 0.0)
        self.assertTrue(result.score.between(0, 1).all())

    def test_tied_pooled_inner_scores_keep_default_weight(self) -> None:
        scores = pd.DataFrame(
            {
                "meter_id": [f"M{i}" for i in range(6)],
                "category": ["household"] * 6,
                "repeat": [0] * 6,
                "logistic_probability": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            }
        )
        unsupervised = pd.DataFrame(
            {
                "meter_id": scores.meter_id,
                "category": scores.category,
                "baseline_rank": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "iforest_rank": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "lof_rank": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            }
        )
        labels = pd.DataFrame(
            {
                "meter_id": scores.meter_id,
                "outcome": ["confirmed", "no_issue", "no_issue", "no_issue", "no_issue", "no_issue"],
            }
        )
        selected = select_blend_weight(
            scores, labels, unsupervised, bootstrap_samples=20
        )
        self.assertEqual(selected.selected_weight, 0.5)

    def test_nested_blend_returns_oof_scores_and_one_choice_per_outer_fold(self) -> None:
        rng = np.random.default_rng(42)
        meter_ids = [f"M{i:03d}" for i in range(45)]
        categories = ["household"] * 15 + ["commercial"] * 15 + ["industrial"] * 15
        features = pd.DataFrame(
            {
                "meter_id": meter_ids,
                "category": categories,
                **{name: rng.normal(size=45) for name in SUPERVISED_FEATURES},
            }
        )
        unsupervised = pd.DataFrame(
            {
                "meter_id": meter_ids,
                "category": categories,
                "baseline_rank": np.tile(np.linspace(0.1, 1.0, 15), 3),
                "iforest_rank": np.tile(np.linspace(0.2, 1.0, 15), 3),
                "lof_rank": np.tile(np.linspace(0.3, 1.0, 15), 3),
            }
        )
        labels = pd.DataFrame(
            {
                "meter_id": meter_ids[:36],
                "outcome": [
                    "confirmed" if i in {0, 2, 4, 6, 8, 15, 17, 19, 21, 23}
                    else "no_issue"
                    for i in range(36)
                ],
            }
        )
        result = nested_blend_cv(
            features,
            labels,
            unsupervised,
            n_splits=3,
            n_repeats=1,
            forest_estimators=5,
            inner_splits=2,
            bootstrap_samples=10,
        )
        self.assertEqual(len(result.labelled_oof_scores), len(labels))
        self.assertEqual(len(result.all_meter_scores), len(features))
        self.assertEqual(len(result.weight_selections), 3)
        self.assertTrue(result.all_meter_scores.score.between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
