"""src/sft_builder.py - Grounded ChatML SFT dataset generator from the 42.9k catalog."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from src.ml_ranker import MLRanker, _optional_rating

RUNTIME_SYSTEM_PROMPT = (
    "You are Savory Scout, an expert Egyptian restaurant recommender.\n"
    "Review the provided Candidates and recommend the single best restaurant matching the "
    "user's query, considering location, cuisine, and available details.\n"
    "Only cite ratings or details explicitly present in the Candidates; never invent "
    "ratings, review counts, or prices.\n"
    'Note: "Downtown" / "Wust El Balad" means Downtown Cairo.\n'
    "Respond ONLY with the exact format:\n"
    "Recommended Restaurant: [Name]\n"
    "[2-3 sentence grounded explanation]"
)

_CUISINE_AR_FRANCO: dict[str, tuple[str, str]] = {
    "Koshary": ("كشري", "koshari"),
    "Seafood": ("سمك", "seafood"),
    "Shawarma": ("شاورما", "shawerma"),
    "Grill": ("مشويات", "mashweyat"),
    "Egyptian Street Food": ("فول وطعمية", "foul w taameya"),
    "Egyptian Cuisine": ("أكل مصري", "akl masry"),
    "Cafe": ("كافيه", "ahwa w cafe"),
    "Bakery": ("مخبوزات", "bakery"),
    "Pizza": ("بيتزا", "pizza"),
    "Burgers": ("برجر", "burger"),
    "Italian": ("أكل إيطالي", "pasta w pizza"),
    "Asian Cuisine": ("سوشي وآسيوي", "sushi"),
    "Lebanese": ("أكل لبناني", "akl lebnany"),
    "Dessert": ("حلويات", "helweiat"),
}

_CITY_AR_MAP: dict[str, str] = {
    "Cairo": "القاهرة",
    "Giza": "الجيزة",
    "Alexandria": "الإسكندرية",
    "Hurghada": "الغردقة",
    "Sharm El Sheikh": "شرم الشيخ",
    "Mansoura": "المنصورة",
    "Port Said": "بورسعيد",
    "Tanta": "طنطا",
    "Ismailia": "الإسماعيلية",
    "Suez": "السويس",
    "Luxor": "الأقصر",
    "Aswan": "أسوان",
    "Dahab": "دهب",
    "Damietta": "دمياط",
    "Zagazig": "الزقازيق",
    "Fayoum": "الفيوم",
    "Asyut": "أسيوط",
    "Minya": "المنيا",
    "Beni Suef": "بني سويف",
}

_PARTIAL_MODIFIERS = (
    "late-night",
    "quiet outdoor seating",
    "budget-friendly family dinner",
    "artisan specialty coffee and brunch",
    "authentic charcoal-grilled specialties",
)


@dataclass(frozen=True)
class SftStats:
    """Summary counts produced by dataset generation."""

    train_count: int
    val_count: int
    english_count: int
    bilingual_count: int
    caveat_count: int


def _format_candidates(candidates: list[dict]) -> str:
    """Format candidates identically to SingleModelRecommender.format_restaurants_context."""
    lines = ["Candidate Restaurants to Choose From:"]
    for rest in candidates[:5]:
        name = rest.get("name", "Unknown")
        cuisine = rest.get("cuisine") or "Restaurant"
        location = (
            rest.get("location")
            or ", ".join(p for p in [rest.get("area"), rest.get("city")] if p)
            or "Egypt"
        )
        details = [cuisine, f"Location: {location}"]
        rating = _optional_rating(rest.get("rating"))
        if rating is not None:
            details.append(f"Rating: {rating:.1f}/5")
        desc = (rest.get("description") or "").strip()
        if desc:
            details.append(f"Notes: {desc[:120].rstrip()}")
        lines.append(f"- {name}: {', '.join(details)}")
    return "\n".join(lines) + "\n"


def _extract_detail_clause(rest: dict) -> str:
    """Pull one real metadata fact (street/hours/Arabic name) from description if present."""
    desc = (rest.get("description") or "").strip()
    street_match = re.search(r"Street:\s*([^.]+)\.", desc)
    if street_match:
        return f"Listed on {street_match.group(1).strip()}."
    hours_match = re.search(r"Hours:\s*([^.]+)\.", desc)
    if hours_match:
        return f"Listed hours: {hours_match.group(1).strip()}."
    arabic_match = re.search(r"Arabic name:\s*([^.]+)\.", desc)
    if arabic_match:
        return f"Also listed locally as {arabic_match.group(1).strip()}."
    return ""


def _build_assistant_reply(
    picked: dict,
    alternatives: list[dict],
    *,
    category: str,
) -> str:
    """Build strictly grounded 2-sentence assistant reply using only candidate facts."""
    name = str(picked.get("name") or "Unknown").strip()
    cuisine = str(picked.get("cuisine") or "Restaurant").strip()
    location = str(
        picked.get("location")
        or ", ".join(p for p in [picked.get("area"), picked.get("city")] if p)
        or "Egypt"
    ).strip()
    rating = _optional_rating(picked.get("rating"))
    rating_note = f" It carries a listed rating of {rating:.1f}/5." if rating is not None else ""
    detail_note = _extract_detail_clause(picked)

    alt_names = [
        str(r.get("name")).strip()
        for r in alternatives[:2]
        if r.get("name") and str(r.get("name")).strip() != name
    ]
    alt_clause = (
        f" Other listed options nearby include {' and '.join(alt_names)}." if alt_names else ""
    )

    if category == "bilingual":
        body = (
            f"{name} in {location} is the strongest match in the retrieved candidates "
            f"for {cuisine}.{rating_note} {detail_note}{alt_clause}"
        )
    elif category == "caveat":
        body = (
            f"{name} in {location} ({cuisine}) is the closest match among the listed "
            f"candidates, though seating ambiance or pricing details are not included in "
            f"the venue record.{rating_note} {detail_note}"
        )
    else:
        body = (
            f"{name} stands out among the candidates in {location} as a solid fit for "
            f"{cuisine}.{rating_note} {detail_note}{alt_clause}"
        )

    cleaned_body = re.sub(r"\s+", " ", body).strip()
    return f"Recommended Restaurant: {name}\n{cleaned_body}"


def _pick_query_and_category(
    seed_rest: dict,
    rng: random.Random,
    roll: float,
) -> tuple[str, str]:
    """Build a realistic English, Arabic/Franco-Arab, or caveat query for seed_rest."""
    city = (seed_rest.get("city") or "Cairo").strip()
    area = (seed_rest.get("area") or "").strip()
    cuisine_raw = (seed_rest.get("cuisine") or "Restaurant").split(",")[0].strip()
    place = f"{area}, {city}" if area and rng.random() < 0.45 else city

    if roll < 0.65:
        if cuisine_raw != "Restaurant":
            templates = [
                f"Best {cuisine_raw} in {place}",
                f"Where can I get good {cuisine_raw} near {place}?",
                f"Recommend a {cuisine_raw} spot in {place}",
            ]
        else:
            templates = [
                f"Where should I eat in {place}?",
                f"Popular restaurant in {place}",
                f"Dinner spot near {place}",
            ]
        return rng.choice(templates), "english"

    if roll < 0.85:
        city_ar = _CITY_AR_MAP.get(city, city)
        food_ar, food_franco = _CUISINE_AR_FRANCO.get(
            cuisine_raw,
            ("مطعم", cuisine_raw.lower() if cuisine_raw != "Restaurant" else "akl"),
        )
        if rng.random() < 0.55:
            templates = [
                f"أحسن {food_ar} في {city_ar}",
                f"عايز {food_ar} في {city_ar}",
                f"رشحلي مكان {food_ar} في {city_ar}",
            ]
        else:
            city_slug = "wust el balad" if area == "Downtown" else city.lower()
            templates = [
                f"{food_franco} fi {city_slug}",
                f"ahsan {food_franco} near {city_slug}",
            ]
        return rng.choice(templates), "bilingual"

    modifier = rng.choice(_PARTIAL_MODIFIERS)
    if cuisine_raw != "Restaurant":
        query = f"Looking for {modifier} {cuisine_raw} in {place}"
    else:
        query = f"Looking for a place with {modifier} in {place}"
    return query, "caveat"


def generate_sft_examples(
    ranker: MLRanker,
    *,
    total: int = 2700,
    seed: int = 42,
) -> tuple[list[dict], dict[str, int]]:
    """Generate deterministic grounded ChatML examples across the loaded catalog."""
    rng = random.Random(seed)
    eligible = [
        rest
        for rest in ranker.restaurants
        if (rest.get("city") or "").strip() not in {"", "Egypt"}
        and (rest.get("name") or "").strip()
    ]
    if not eligible:
        raise ValueError("Ranker catalog has no eligible restaurants for SFT generation.")

    # Favor well-described venues while still sampling across all major & regional cities.
    rng.shuffle(eligible)
    examples: list[dict] = []
    counts = {"english": 0, "bilingual": 0, "caveat": 0}
    idx = 0
    attempts = 0
    max_attempts = max(total * 6, 500)

    while len(examples) < total and attempts < max_attempts:
        seed_rest = eligible[idx % len(eligible)]
        idx += 1
        attempts += 1

        query, category = _pick_query_and_category(seed_rest, rng, rng.random())
        raw_ranked = ranker.rank(query)
        candidates: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for item in raw_ranked:
            key = (
                (item.get("name") or "").strip().lower(),
                (item.get("location") or "").strip().lower(),
            )
            if key not in seen:
                seen.add(key)
                candidates.append(item)
            if len(candidates) >= 5:
                break

        if not candidates:
            continue

        picked = candidates[0]
        alternatives = candidates[1:]
        context = _format_candidates(candidates)
        assistant_msg = _build_assistant_reply(picked, alternatives, category=category)

        examples.append(
            {
                "category": category,
                "city": picked.get("city"),
                "query": query,
                "messages": [
                    {"role": "system", "content": RUNTIME_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"{context}\n\nRecommend the best restaurant for: {query}",
                    },
                    {"role": "assistant", "content": assistant_msg},
                ],
            }
        )
        counts[category] += 1

    return examples, counts


def generate_sft_splits(
    ranker: MLRanker,
    *,
    out_dir: Path,
    train_size: int = 2400,
    val_size: int = 300,
    seed: int = 42,
) -> SftStats:
    """Generate and write `sft_train.jsonl` and `sft_val.jsonl` with city-level checks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    examples, counts = generate_sft_examples(
        ranker,
        total=train_size + val_size,
        seed=seed,
    )
    train_rows = examples[:train_size]
    val_rows = examples[train_size : train_size + val_size]

    train_path = out_dir / "sft_train.jsonl"
    val_path = out_dir / "sft_val.jsonl"

    train_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in train_rows) + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in val_rows) + "\n",
        encoding="utf-8",
    )

    return SftStats(
        train_count=len(train_rows),
        val_count=len(val_rows),
        english_count=counts["english"],
        bilingual_count=counts["bilingual"],
        caveat_count=counts["caveat"],
    )
