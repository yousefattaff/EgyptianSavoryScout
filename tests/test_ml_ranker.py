"""Unit tests for src/ml_ranker.py."""

from __future__ import annotations

from src.ml_ranker import MLRanker, _detect_city, _safe_rating


def test_detect_city_covers_dataset_areas_and_longest_match() -> None:
    assert _detect_city("Where to eat in Makadi Bay?") == "hurghada"
    assert _detect_city("Good Cafe in Sidi Gaber") == "alexandria"
    assert _detect_city("Breakfast in Gleem") == "alexandria"
    assert _detect_city("Dinner near Nasr City") == "cairo"
    assert _detect_city("Seafood in Zamalek") == "cairo"
    assert _detect_city("Spicy grill in Maadi") == "cairo"
    assert _detect_city("Cafe in Heliopolis") == "cairo"
    assert _detect_city("Burgers on Sheraton Road") == "hurghada"
    assert _detect_city("Best Italian in Stanley") == "alexandria"
    assert _detect_city("Resorts in Sharm El Sheikh") == "sharm el sheikh"
    assert _detect_city("Downtown koshary") == "cairo"


def test_detect_city_word_boundary_safety() -> None:
    # 'alex' must not match 'alexander' inside unrelated words.
    assert _detect_city("Alexanderplatz style burgers") is None
    assert _detect_city("Best koshary in alex") == "alexandria"


def test_safe_rating_handles_invalid_and_bounds() -> None:
    assert _safe_rating(None) == 3.0
    assert _safe_rating("N/A") == 3.0
    assert _safe_rating(float("nan")) == 3.0
    assert _safe_rating(True) == 3.0
    assert _safe_rating("4.2") == 4.2
    assert _safe_rating(9.5) == 5.0
    assert _safe_rating(-1.0) == 0.0


def test_ranker_hard_city_filter_and_counts() -> None:
    ranker = MLRanker()
    counts = ranker.city_counts()
    assert set(counts.keys()) == {
        "Alexandria",
        "Cairo",
        "Giza",
        "Hurghada",
        "Sharm El Sheikh",
    }
    assert sum(counts.values()) == 1000
    assert len(ranker.supported_cities()) == 5

    cairo_results = ranker.rank("best koshary in zamalek")
    assert len(cairo_results) > 0
    assert all(r["city"] == "Cairo" for r in cairo_results)

    luxor_results = ranker.rank("seafood in luxor")
    assert luxor_results == []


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
            "rating": 3.0,
            "description": "Fresh grilled fish overlooking the Nile.",
        },
        {
            "id": 1002,
            "name": "Cairo Dessert House",
            "cuisine": "Bakery",
            "city": "Cairo",
            "area": "Maadi",
            "location": "Maadi, Cairo",
            "rating": 3.2,
            "description": "Pastries and sweet konafa.",
        },
    ]
    ranked = ranker.rank("seafood in maadi", restaurants=custom)
    assert len(ranked) == 2
    assert ranked[0]["name"] == "Nile Seafood Co"
    assert ranked[0]["relevance_score"] > ranked[1]["relevance_score"]
