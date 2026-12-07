"""Unit tests for src/ml_ranker.py across the 42,963-venue catalog."""

from __future__ import annotations

from src.ml_ranker import MLRanker, _detect_city, _optional_rating, _safe_rating


def test_detect_city_covers_areas_nationwide_and_arabic() -> None:
    assert _detect_city("Where to eat in Makadi Bay?") == "hurghada"
    assert _detect_city("Good Cafe in Sidi Gaber") == "alexandria"
    assert _detect_city("Seafood in Zamalek") == "cairo"
    assert _detect_city("Spicy grill in Maadi") == "cairo"
    assert _detect_city("Resorts in Sharm El Sheikh") == "sharm el sheikh"
    assert _detect_city("أحسن كشري في القاهرة") == "cairo"
    assert _detect_city("مطعم سمك في الإسكندرية") == "alexandria"


def test_detect_city_word_boundary_safety() -> None:
    assert _detect_city("Alexanderplatz style burgers") is None
    assert _detect_city("Best koshary in alex") == "alexandria"


def test_rating_helpers_never_invent_rating_on_none() -> None:
    assert _optional_rating(None) is None
    assert _optional_rating("N/A") is None
    assert _optional_rating(float("nan")) is None
    assert _optional_rating("4.2") == 4.2
    assert _safe_rating(None) == 3.0


def test_ranker_loads_42963_venues_and_supports_nationwide_and_bilingual_queries() -> None:
    ranker = MLRanker()
    counts = ranker.city_counts()
    assert sum(counts.values()) == 42963
    assert counts["Cairo"] > 10000
    assert counts["Luxor"] > 300
    assert counts["Mansoura"] > 500
    assert counts["Dahab"] > 200

    for query, expected_city in [
        ("seafood in luxor", "Luxor"),
        ("egyptian food in aswan", "Aswan"),
        ("seafood in dahab", "Dahab"),
        ("pizza in mansoura", "Mansoura"),
        ("seafood in port said", "Port Said"),
        ("أحسن كشري في القاهرة", "Cairo"),
        ("koshari downtown cairo", "Cairo"),
    ]:
        results = ranker.rank(query)
        assert len(results) > 0, f"Expected matches for {query}"
        assert all(r["city"] == expected_city for r in results[:5])
        assert all(0.0 <= r["relevance_score"] <= 1.0 for r in results[:5])
        assert results[0].get("rating") is None


def test_rank_custom_restaurants_avoids_index_mismatch() -> None:
    ranker = MLRanker()
    custom = [
        {
            "id": 1001,
            "name": "Nile Seafood Co",
            "cuisine": "Seafood",
            "city": "Cairo",
            "area": "Maadi",
            "location": "Maadi, Cairo",
            "description": "Fresh grilled fish overlooking the Nile.",
        },
        {
            "id": 1002,
            "name": "Cairo Dessert House",
            "cuisine": "Bakery",
            "city": "Cairo",
            "area": "Maadi",
            "location": "Maadi, Cairo",
            "description": "Pastries and sweet konafa.",
        },
    ]
    ranked = ranker.rank("seafood in maadi", restaurants=custom)
    assert len(ranked) == 2
    assert ranked[0]["name"] == "Nile Seafood Co"
    assert ranked[0]["relevance_score"] > ranked[1]["relevance_score"]
