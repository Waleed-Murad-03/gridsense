from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from config import LOGISTIC_C_VALUES, SUPERVISED_FEATURES
from models import repeated_oof_supervised


def small_supervised_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    categories = ("household", "commercial", "industrial")
    meter_ids = [f"M{i:03d}" for i in range(45)]
    features = pd.DataFrame(
        {
            "meter_id": meter_ids,
            "category": [categories[i // 15] for i in range(45)],
            **{
                name: rng.normal(size=45)
                for name in SUPERVISED_FEATURES
            },
        }
    )
    labels = pd.DataFrame(
        {
            "meter_id": meter_ids[:36],
            "outcome": [
                "confirmed" if i in {0, 2, 4, 6, 8, 15, 17, 19, 21, 23}
                else "false_positive" if i % 4 == 0
                else "no_issue"
                for i in range(36)
            ],
        }
    )
    return features, labels


class SupervisedCVTests(unittest.TestCase):
    def test_oof_predictions_cover_each_label_once_per_repeat(self) -> None:
        features, labels = small_supervised_data()
        result = repeated_oof_supervised(
            features,
            labels,
            n_splits=5,
            n_repeats=2,
            forest_estimators=10,
        )
        self.assertEqual(len(result.all_meter_scores), len(features) * 2)
        self.assertEqual(len(result.labelled_oof_scores), len(labels) * 2)
        counts = result.labelled_oof_scores.groupby(["repeat", "meter_id"]).size()
        self.assertTrue((counts == 1).all())
        self.assertEqual(len(result.selected_c), 10)
        self.assertTrue(result.selected_c.selected_c.isin(LOGISTIC_C_VALUES).all())
        self.assertTrue(
            result.all_meter_scores[["logistic_probability", "forest_probability"]]
            .apply(lambda column: column.between(0, 1).all())
            .all()
        )

    def test_labelled_all_meter_scores_are_replaced_with_oof_values(self) -> None:
        features, labels = small_supervised_data()
        result = repeated_oof_supervised(
            features,
            labels,
            n_splits=5,
            n_repeats=1,
            forest_estimators=10,
        )
        all_scores = result.all_meter_scores.set_index(["repeat", "meter_id"])
        oof_scores = result.labelled_oof_scores.set_index(["repeat", "meter_id"])
        for model in ("logistic_probability", "forest_probability"):
            np.testing.assert_allclose(
                all_scores.loc[oof_scores.index, model].to_numpy(),
                oof_scores[model].to_numpy(),
            )
        self.assertEqual(
            result.all_meter_scores.loc[
                result.all_meter_scores.meter_id.isin(labels.meter_id),
                "is_labelled_oof",
            ].sum(),
            len(labels),
        )


if __name__ == "__main__":
    unittest.main()
