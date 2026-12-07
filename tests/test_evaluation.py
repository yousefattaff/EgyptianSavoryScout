"""Unit tests for src/evaluation.py."""

from __future__ import annotations

from src.evaluation import evaluate_nationwide, evaluate_ranker, load_val_examples
from src.ml_ranker import MLRanker


def test_evaluation_harnesses_on_real_catalog() -> None:
    ranker = MLRanker()
    examples = load_val_examples()[:150]
    assert len(examples) == 150

    val_metrics = evaluate_ranker(ranker, examples, name="42.9k-slice")
    assert val_metrics.city_precision_at_1 >= 0.99
    assert val_metrics.city_precision_at_5 >= 0.99
    assert val_metrics.avg_latency_ms >= 0.0

    nationwide_metrics = evaluate_nationwide(ranker)
    assert nationwide_metrics.non_empty_rate == 1.0
    assert nationwide_metrics.city_precision_at_1 == 1.0
    assert nationwide_metrics.city_precision_at_5 == 1.0
    assert nationwide_metrics.cuisine_hit_at_5 >= 0.9
