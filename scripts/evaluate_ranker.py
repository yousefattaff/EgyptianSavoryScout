"""scripts/evaluate_ranker.py - Run reproducible benchmarks on val.jsonl and nationwide Egypt queries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import (  # noqa: E402
    EvalMetrics,
    NationwideMetrics,
    evaluate_nationwide,
    run_ablation,
)
from src.ml_ranker import MLRanker  # noqa: E402


def _format_val_markdown(results: list[EvalMetrics]) -> str:
    first = results[0]
    header = (
        f"### 1. Validation Split Benchmark (`{first.total_queries}` queries in `data/restaurants/val.jsonl`)\n\n"
        f"({first.location_queries} city/area queries, {first.area_queries} area queries, "
        f"{first.cuisine_queries} cuisine queries, {first.joint_constrained_queries} constrained queries)\n\n"
    )
    table = [
        "| Variant | City P@1 | City P@5 | Area P@1 | Area Hit@5 | Cuisine P@1 | All-Constraints@1 | Latency (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        table.append(
            f"| {r.name} | {r.city_precision_at_1:.1%} | {r.city_precision_at_5:.1%} | "
            f"{r.area_precision_at_1:.1%} | {r.area_hit_at_5:.1%} | "
            f"{r.cuisine_precision_at_1:.1%} | {r.all_constraints_match_at_1:.1%} | "
            f"{r.avg_latency_ms:.2f} |"
        )
    return header + "\n".join(table)


def _format_nationwide_markdown(results: list[NationwideMetrics]) -> str:
    first = results[0]
    header = (
        f"\n\n### 2. Nationwide & Bilingual Real-Egypt Benchmark ({first.total_queries} queries across "
        f"16 cities, incl. {first.bilingual_queries} Arabic/Franco-Arab)\n\n"
    )
    table = [
        "| Variant | Non-Empty | City P@1 | City P@5 | Cuisine Hit@5 | Latency (ms) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        table.append(
            f"| {r.name} | {r.non_empty_rate:.1%} | {r.city_precision_at_1:.1%} | "
            f"{r.city_precision_at_5:.1%} | {r.cuisine_hit_at_5:.1%} | {r.avg_latency_ms:.2f} |"
        )
    return header + "\n".join(table)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Savory Scout 42.9k MLRanker")
    parser.add_argument("--json", action="store_true", help="Output metrics as JSON")
    args = parser.parse_args()

    val_results = run_ablation()
    ranker = MLRanker()
    nationwide_results = [
        evaluate_nationwide(ranker, name="TF-IDF only (no city filter)", apply_city_filter=False),
        evaluate_nationwide(
            ranker,
            name="Updated 42.9k MLRanker (city-indexed + bilingual)",
            apply_city_filter=True,
        ),
    ]

    if args.json:
        print(
            json.dumps(
                {
                    "val_ablation": [r.to_dict() for r in val_results],
                    "nationwide_bilingual": [r.to_dict() for r in nationwide_results],
                },
                indent=2,
            )
        )
    else:
        print(_format_val_markdown(val_results) + _format_nationwide_markdown(nationwide_results))


if __name__ == "__main__":
    main()
