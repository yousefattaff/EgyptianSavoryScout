"""scripts/evaluate_ranker.py - Run reproducible evaluation ablation on data/restaurants/val.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import EvalMetrics, run_ablation  # noqa: E402


def _format_markdown(results: list[EvalMetrics]) -> str:
    """Format ablation results as a readable Markdown table."""
    first = results[0]
    header = (
        f"Evaluated on {first.total_queries} queries from `data/restaurants/val.jsonl` "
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Savory Scout MLRanker on val.jsonl")
    parser.add_argument("--json", action="store_true", help="Output metrics as JSON")
    args = parser.parse_args()

    results = run_ablation()
    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
    else:
        print(_format_markdown(results))


if __name__ == "__main__":
    main()
