"""src/evaluation.py - Reproducible evaluation harness on data/restaurants/val.jsonl."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from config import cfg
from src.ml_ranker import LEGACY_CITY_ALIASES, MLRanker


@dataclass(frozen=True)
class QueryConstraints:
    """Ground-truth constraints extracted from a validation instruction."""

    instruction: str
    expected_city: str | None
    expected_area: str | None
    expected_cuisine: str | None


@dataclass(frozen=True)
class EvalMetrics:
    """Aggregate ranker quality and latency metrics over validation queries."""

    name: str
    total_queries: int
    location_queries: int
    area_queries: int
    cuisine_queries: int
    joint_constrained_queries: int
    city_precision_at_1: float
    city_precision_at_5: float
    area_precision_at_1: float
    area_hit_at_5: float
    area_precision_at_5: float
    cuisine_precision_at_1: float
    cuisine_precision_at_5: float
    all_constraints_match_at_1: float
    all_constraints_hit_at_5: float
    avg_latency_ms: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_val_examples(val_path: Path | None = None) -> list[dict]:
    """Load validation examples from JSONL with UTF-8 encoding."""
    path = val_path or cfg.paths.val_jsonl
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def build_area_to_city_map(restaurants: list[dict]) -> dict[str, str]:
    """Build normalized area -> canonical city lookup from the restaurant catalog."""
    mapping: dict[str, str] = {}
    for rest in restaurants:
        area = (rest.get("area") or "").strip().lower()
        city = (rest.get("city") or "").strip().lower()
        if area and city and area not in mapping:
            mapping[area] = city
    return mapping


def _find_longest_match(text: str, terms: list[str]) -> str | None:
    """Return the longest whole-word match from terms present in lowercase text."""
    for term in sorted(terms, key=len, reverse=True):
        if re.search(rf"\b{re.escape(term)}\b", text):
            return term
    return None


def extract_query_constraints(
    instruction: str,
    *,
    cities: list[str],
    area_to_city: dict[str, str],
    cuisines: list[str],
) -> QueryConstraints:
    """Extract canonical city, area, and cuisine constraints explicitly named in instruction."""
    q = instruction.lower()

    matched_area = _find_longest_match(q, list(area_to_city.keys()))
    matched_city = _find_longest_match(q, cities)
    if matched_city is None:
        if re.search(r"\b(?:wust el balad|downtown)\b", q):
            matched_city = "cairo"
            if matched_area is None:
                matched_area = "downtown"
        elif re.search(r"\balex\b", q):
            matched_city = "alexandria"
        elif re.search(r"\bsharm\b", q):
            matched_city = "sharm el sheikh"

    expected_city = matched_city or (area_to_city[matched_area] if matched_area else None)
    matched_cuisine = _find_longest_match(q, cuisines)

    return QueryConstraints(
        instruction=instruction,
        expected_city=expected_city,
        expected_area=matched_area,
        expected_cuisine=matched_cuisine,
    )


def _deduplicate_top(candidates: list[dict], limit: int = 5) -> list[dict]:
    """Match SingleModelRecommender deduplication by (name, location)."""
    deduped: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for rest in candidates:
        key = (
            (rest.get("name") or "").strip().lower(),
            (rest.get("location") or "").strip().lower(),
        )
        if key not in seen:
            seen.add(key)
            deduped.append(rest)
        if len(deduped) >= limit:
            break
    return deduped


def _matches_constraints(rest: dict, c: QueryConstraints) -> bool:
    """Check whether candidate satisfies every explicit constraint in c."""
    if c.expected_city and (rest.get("city") or "").strip().lower() != c.expected_city:
        return False
    if c.expected_area and (rest.get("area") or "").strip().lower() != c.expected_area:
        return False
    if c.expected_cuisine and (rest.get("cuisine") or "").strip().lower() != c.expected_cuisine:
        return False
    return True


def evaluate_ranker(
    ranker: MLRanker,
    val_examples: list[dict] | None = None,
    *,
    name: str = "MLRanker",
    apply_city_filter: bool = True,
    top_k: int = 5,
) -> EvalMetrics:
    """Evaluate MLRanker over val.jsonl queries using constraint Precision@k, Hit@k, and latency."""
    examples = val_examples if val_examples is not None else load_val_examples()
    restaurants = ranker.restaurants
    area_to_city = build_area_to_city_map(restaurants)
    cities = sorted({(r.get("city") or "").strip().lower() for r in restaurants if r.get("city")})
    cuisines = sorted(
        {(r.get("cuisine") or "").strip().lower() for r in restaurants if r.get("cuisine")}
    )

    city_p1_scores: list[float] = []
    city_pk_scores: list[float] = []
    area_p1_scores: list[float] = []
    area_hitk_scores: list[float] = []
    area_pk_scores: list[float] = []
    cuisine_p1_scores: list[float] = []
    cuisine_pk_scores: list[float] = []
    joint_p1_scores: list[float] = []
    joint_hitk_scores: list[float] = []
    latencies_ms: list[float] = []

    for row in examples:
        instruction = row["instruction"]
        constraints = extract_query_constraints(
            instruction,
            cities=cities,
            area_to_city=area_to_city,
            cuisines=cuisines,
        )

        t0 = time.perf_counter()
        ranked = ranker.rank(instruction, apply_city_filter=apply_city_filter)
        top_results = _deduplicate_top(ranked, limit=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        top1 = top_results[0] if top_results else {}

        if constraints.expected_city:
            city_p1_scores.append(
                1.0
                if (top1.get("city") or "").strip().lower() == constraints.expected_city
                else 0.0
            )
            hits = sum(
                1
                for r in top_results
                if (r.get("city") or "").strip().lower() == constraints.expected_city
            )
            city_pk_scores.append(hits / len(top_results) if top_results else 0.0)

        if constraints.expected_area:
            area_p1_scores.append(
                1.0
                if (top1.get("area") or "").strip().lower() == constraints.expected_area
                else 0.0
            )
            hits = sum(
                1
                for r in top_results
                if (r.get("area") or "").strip().lower() == constraints.expected_area
            )
            area_hitk_scores.append(1.0 if hits > 0 else 0.0)
            area_pk_scores.append(hits / len(top_results) if top_results else 0.0)

        if constraints.expected_cuisine:
            cuisine_p1_scores.append(
                1.0
                if (top1.get("cuisine") or "").strip().lower() == constraints.expected_cuisine
                else 0.0
            )
            hits = sum(
                1
                for r in top_results
                if (r.get("cuisine") or "").strip().lower() == constraints.expected_cuisine
            )
            cuisine_pk_scores.append(hits / len(top_results) if top_results else 0.0)

        if constraints.expected_city or constraints.expected_area or constraints.expected_cuisine:
            joint_p1_scores.append(
                1.0 if top_results and _matches_constraints(top1, constraints) else 0.0
            )
            joint_hitk_scores.append(
                1.0 if any(_matches_constraints(r, constraints) for r in top_results) else 0.0
            )

    def _avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return EvalMetrics(
        name=name,
        total_queries=len(examples),
        location_queries=len(city_p1_scores),
        area_queries=len(area_p1_scores),
        cuisine_queries=len(cuisine_p1_scores),
        joint_constrained_queries=len(joint_p1_scores),
        city_precision_at_1=_avg(city_p1_scores),
        city_precision_at_5=_avg(city_pk_scores),
        area_precision_at_1=_avg(area_p1_scores),
        area_hit_at_5=_avg(area_hitk_scores),
        area_precision_at_5=_avg(area_pk_scores),
        cuisine_precision_at_1=_avg(cuisine_p1_scores),
        cuisine_precision_at_5=_avg(cuisine_pk_scores),
        all_constraints_match_at_1=_avg(joint_p1_scores),
        all_constraints_hit_at_5=_avg(joint_hitk_scores),
        avg_latency_ms=round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
    )


def run_ablation(val_examples: list[dict] | None = None) -> list[EvalMetrics]:
    """Compare TF-IDF only, Legacy v1 Aliases (1k vocab), and Updated v2 MLRanker (5k vocab)."""
    examples = val_examples if val_examples is not None else load_val_examples()

    v1_no_filter = MLRanker(city_aliases=LEGACY_CITY_ALIASES)
    v1_no_filter.vectorizer = TfidfVectorizer(
        max_features=1000, ngram_range=(1, 2), sublinear_tf=True
    )
    v1_no_filter._fit_restaurants(v1_no_filter.restaurants)

    v1_legacy = MLRanker(city_aliases=LEGACY_CITY_ALIASES)
    v1_legacy.vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2), sublinear_tf=True)
    v1_legacy._fit_restaurants(v1_legacy.restaurants)

    v2_updated = MLRanker()

    return [
        evaluate_ranker(
            v1_no_filter,
            examples,
            name="TF-IDF only (no city filter, v1 1k vocab)",
            apply_city_filter=False,
        ),
        evaluate_ranker(
            v1_legacy,
            examples,
            name="Legacy CITY_ALIASES (v1 — 13/25 areas)",
            apply_city_filter=True,
        ),
        evaluate_ranker(
            v2_updated,
            examples,
            name="Updated MLRanker (v2 — all 25 areas + 5k vocab)",
            apply_city_filter=True,
        ),
    ]
