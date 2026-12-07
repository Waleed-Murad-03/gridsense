from __future__ import annotations

import unittest

import pandas as pd

from evaluate import (
    evaluate_models,
    forward_check,
    ranked_inspection_review,
    select_inspection_candidates,
    temporal_holdout_evaluation,
    top_false_positives,
)


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.features = pd.DataFrame(
            {
                "meter_id": [f"M{i}" for i in range(6)],
                "category": ["household"] * 6,
                "no_consumption": [False, False, True, False, False, False],
            }
        )
        self.unsupervised = pd.DataFrame(
            {
                "meter_id": self.features.meter_id,
                "category": self.features.category,
                "baseline_rank": [0.95, 0.8, 0.7, 0.4, 0.2, 0.1],
                "iforest_rank": [0.9, 0.7, 0.8, 0.5, 0.3, 0.1],
                "lof_rank": [0.9, 0.8, 0.7, 0.4, 0.3, 0.1],
                "baseline_reasons": ["step_stat:+2.0σ"] * 6,
            }
        )
        self.labels = pd.DataFrame(
            {
                "meter_id": ["M0", "M1", "M2", "M3"],
                "outcome": ["confirmed", "confirmed", "no_issue", "false_positive"],
                "inspected_on": [
                    "2024-07-01",
                    "2024-06-01",
                    "2024-07-02",
                    "2024-07-03",
                ],
            }
        )
        self.supervised = pd.concat(
            [
                pd.DataFrame(
                    {
                        "meter_id": self.features.meter_id,
                        "category": self.features.category,
                        "repeat": repeat,
                        "logistic_probability": [0.9, 0.8, 0.7, 0.4, 0.2, 0.1],
                        "forest_probability": [0.8, 0.7, 0.6, 0.5, 0.3, 0.1],
                    }
                )
                for repeat in range(2)
            ],
            ignore_index=True,
        )
        self.blend = self.supervised[["meter_id", "category", "repeat"]].copy()
        self.blend["score"] = [0.95, 0.85, 0.75, 0.45, 0.25, 0.1] * 2

    def test_metrics_use_all_oof_rows_per_repeat_and_all_600_assumption(self) -> None:
        result = evaluate_models(
            self.features,
            self.unsupervised,
            self.supervised,
            self.blend,
            self.labels,
            k_values=(2, 3),
        )
        self.assertEqual(len(result.labelled_per_repeat), 12)
        self.assertTrue((result.labelled_per_repeat.pr_auc.between(0, 1)).all())
        self.assertEqual(result.labelled_summary.model.nunique(), 6)
        self.assertEqual(result.positive_rank_summary.meter_id.nunique(), 2)
        self.assertEqual(len(result.all600_per_repeat), 24)

    def test_forward_check_and_false_positive_report_include_required_fields(self) -> None:
        forward = forward_check(
            self.unsupervised,
            self.labels,
            cutoff="2024-06-30",
            k_values=(2, 3),
        )
        self.assertEqual(forward.confirmed_in_top_k.tolist(), [1, 1])
        self.assertEqual(forward.future_confirmed.tolist(), [1, 1])
        self.assertEqual(forward.recall_at_k.tolist(), [1.0, 1.0])
        ranked = self.unsupervised[["meter_id", "baseline_reasons"]].copy()
        ranked["category"] = self.features.category
        ranked["score"] = self.unsupervised.baseline_rank
        ranked["rank"] = ranked.score.rank(method="first", ascending=False).astype(int)
        false_positives = top_false_positives(
            ranked, self.features, self.labels, limit=3
        )
        self.assertEqual(false_positives.meter_id.tolist(), ["M2", "M3"])
        review = ranked_inspection_review(ranked, self.features, self.labels)
        self.assertEqual(
            review.loc[review.review_status.eq("unverified_alert"), "meter_id"].tolist(),
            ["M4", "M5"],
        )
        self.assertIn("no_consumption", false_positives)
        self.assertIn("baseline_reasons", false_positives)

    def test_temporal_holdout_uses_only_future_inspections(self) -> None:
        scores = pd.DataFrame(
            {
                "meter_id": self.features.meter_id,
                "rank_score": [0.95, 0.8, 0.7, 0.4, 0.2, 0.1],
            }
        )
        result = temporal_holdout_evaluation(
            scores,
            self.labels,
            cutoff="2024-06-30",
            score_columns={"ranker": "rank_score"},
            k_values=(2, 3),
        )
        row = result.iloc[0]
        self.assertEqual(row.training_inspected, 1)
        self.assertEqual(row.training_confirmed, 1)
        self.assertEqual(row.holdout_inspected, 3)
        self.assertEqual(row.holdout_confirmed, 1)
        self.assertEqual(row.future_confirmed_in_top_2, 1)
        self.assertAlmostEqual(row.holdout_pr_auc, 1.0)

    def test_inspection_candidates_mix_top_ranked_and_reproducible_random_meters(self) -> None:
        ranked = pd.DataFrame(
            {
                "meter_id": [f"M{i}" for i in range(12)],
                "score": [1.0 - i / 12 for i in range(12)],
                "rank": list(range(1, 13)),
            }
        )
        selected = select_inspection_candidates(
            ranked, k_values=(6,), random_count=2, seed=42
        )

        self.assertEqual(len(selected), 6)
        top = selected.loc[selected.selection_method.eq("top_ranked")]
        random = selected.loc[
            selected.selection_method.eq("random_exploration")
        ]
        self.assertEqual(top.meter_id.tolist(), ["M0", "M1", "M2", "M3"])
        self.assertEqual(len(random), 2)
        self.assertTrue(set(random.meter_id).isdisjoint(set(top.meter_id)))
        self.assertEqual(
            selected.meter_id.tolist(),
            select_inspection_candidates(
                ranked, k_values=(6,), random_count=2, seed=42
            ).meter_id.tolist(),
        )


if __name__ == "__main__":
    unittest.main()
