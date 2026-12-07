"""Unit tests for src/evaluation.py."""

from __future__ import annotations

from src.evaluation import evaluate_ranker, load_val_examples
from src.ml_ranker import LEGACY_CITY_ALIASES, MLRanker


def test_evaluation_harness_on_val_slice() -> None:
    examples = load_val_examples()[:150]
    assert len(examples) == 150

    legacy_metrics = evaluate_ranker(
        MLRanker(city_aliases=LEGACY_CITY_ALIASES),
        examples,
        name="legacy-slice",
    )
    updated_metrics = evaluate_ranker(
        MLRanker(),
        examples,
        name="updated-slice",
    )

    assert 0.0 <= legacy_metrics.city_precision_at_5 <= 1.0
    assert updated_metrics.city_precision_at_1 == 1.0
    assert updated_metrics.city_precision_at_5 == 1.0
    assert updated_metrics.city_precision_at_5 >= legacy_metrics.city_precision_at_5
    assert updated_metrics.avg_latency_ms >= 0.0
