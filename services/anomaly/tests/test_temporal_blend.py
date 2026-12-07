from datetime import date

import pandas as pd

from temporal_blend import BlendFold, select_temporal_blend


def make_folds(*, higher_uninspected=0, delayed=False):
    folds = []
    for month in range(1, 5):
        prefix = f"{month}/"
        meter_ids = [f"{prefix}{i}" for i in range(30)]
        worse = [0.6] * 5 + [0.9] * 5 + [0.1] * 20
        better = [0.9] * 5 + [0.6] * 5 + [0.99] * higher_uninspected + [0.1] * (20 - higher_uninspected)
        ranks = pd.DataFrame({0.0: worse, 0.25: better, 0.5: better, 0.75: better}, index=meter_ids)
        inspected = pd.DataFrame({
            "meter_id": meter_ids[:10], "label": [1] * 5 + [0] * 5,
            "created_at": "2025-07-01T00:00:00Z" if delayed else None,
            "source": "persisted_feedback" if delayed else "legacy_csv",
        })
        cutoff = date(2025, month, 1)
        end = date(2025, month + 1, 1)
        folds.append(BlendFold(cutoff, end, ranks, inspected))
    return folds


def test_smallest_weight_wins_when_later_windows_support_it():
    selection = select_temporal_blend(make_folds(), date(2025, 5, 1), samples=12)
    assert selection["selected_weight"] == 0.25
    assert [row["inner_windows"] for row in selection["outer_decisions"]] == [2, 3]


def test_higher_average_precision_cannot_cost_confirmed_top_k_hits():
    selection = select_temporal_blend(make_folds(higher_uninspected=20), date(2025, 5, 1), samples=12)
    assert selection["selected_weight"] == 0.0
    assert selection["trials"][1]["average_precision"] > selection["trials"][0]["average_precision"]
    assert selection["trials"][1]["confirmed_hits"][20] == 0


def test_configured_capacity_controls_selection_and_tracks_custom_k():
    folds = make_folds(higher_uninspected=12)
    ready = date(2025, 5, 1)
    default = select_temporal_blend(folds, ready, samples=12)
    at_twelve = select_temporal_blend(folds, ready, inspection_capacity=12, samples=12)
    at_seventeen = select_temporal_blend(folds, ready, inspection_capacity=17, samples=12)

    assert default["selected_weight"] == 0.25
    assert default["outer_evidence"]["confirmed_hits"][12] == 0
    assert default["outer_evidence"]["zero_weight_hits"][12] == 10
    assert at_twelve["selected_weight"] == 0.0
    assert at_twelve["trials"][1]["confirmed_hits"][12] == 0
    assert at_seventeen["selected_weight"] == 0.25
    assert at_seventeen["outer_evidence"]["confirmed_hits"][17] == 10
    assert at_seventeen["inspection_capacity"] == 17


def test_insufficient_or_late_evidence_leaves_zero_weight():
    assert select_temporal_blend(make_folds()[:3], date(2025, 5, 1), samples=12)["selected_weight"] == 0.0
    assert select_temporal_blend(make_folds(delayed=True), date(2025, 5, 1), samples=12)["selected_weight"] == 0.0
