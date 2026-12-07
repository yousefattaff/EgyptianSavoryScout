"""Unit tests for src/ensemble.py."""

from __future__ import annotations

from unittest.mock import patch

from src.ensemble import SingleModelRecommender
from src.ml_ranker import MLRanker


def test_empty_query_returns_low_confidence() -> None:
    recommender = SingleModelRecommender(MLRanker())
    res = recommender.recommend("   ")
    assert res["ml_ranked"] == []
    assert res["confidence"] == "low"
    assert res["explanation_source"] == "none"
    assert res["error"] == "Empty query"


def test_zero_candidate_city_skips_llm_and_lists_covered_cities() -> None:
    recommender = SingleModelRecommender(MLRanker())
    with (
        patch.object(recommender.ranker, "rank", return_value=[]),
        patch("src.ensemble.chat_local") as mock_chat,
    ):
        res = recommender.recommend("seafood in atlantis")

    mock_chat.assert_not_called()
    assert res["ml_ranked"] == []
    assert res["confidence"] == "low"
    assert res["explanation_source"] == "none"
    assert res["error"] is None
    assert "Cairo" in res["final_recommendation"]


def test_rating_free_fallback_never_invents_fake_rating() -> None:
    recommender = SingleModelRecommender(MLRanker())
    res = recommender.recommend("seafood in luxor")
    assert len(res["ml_ranked"]) == 5
    assert all(r["city"] == "Luxor" for r in res["ml_ranked"])
    assert res["explanation_source"] == "ranker_fallback"
    assert res["confidence"] == "medium"
    assert res["error"] is None
    assert "/5" not in res["final_recommendation"]
    assert "N/A" not in res["final_recommendation"]


def test_context_omits_rating_when_none() -> None:
    recommender = SingleModelRecommender(MLRanker())
    ctx = recommender.format_restaurants_context(
        [
            {
                "name": "Sea Bride",
                "cuisine": "Seafood",
                "location": "Mashraba, Dahab",
                "description": "Sea Bride — Seafood in Mashraba, Dahab.",
            }
        ]
    )
    assert "Sea Bride" in ctx
    assert "/5" not in ctx
    assert "Rating:" not in ctx


def test_mocked_local_llm_promotes_match_and_preserves_other_branches() -> None:
    custom = [
        {
            "id": 1,
            "name": "Indira",
            "cuisine": "Asian Cuisine",
            "city": "Cairo",
            "area": "Nasr City",
            "location": "Nasr City, Cairo",
            "description": "Indian food in Nasr City.",
        },
        {
            "id": 2,
            "name": "Indira",
            "cuisine": "Asian Cuisine",
            "city": "Cairo",
            "area": "Zamalek",
            "location": "Zamalek, Cairo",
            "description": "Indian dining in Zamalek.",
        },
        {
            "id": 3,
            "name": "Abou Tarek",
            "cuisine": "Koshary",
            "city": "Cairo",
            "area": "Downtown",
            "location": "Downtown, Cairo",
            "description": "Classic Cairo koshary.",
        },
    ]
    recommender = SingleModelRecommender(MLRanker(restaurants=custom))

    llm_output = (
        "Recommended Restaurant: Abou Tarek\n"
        "Abou Tarek in Downtown Cairo is a strong pick for classic koshary."
    )
    with patch("src.ensemble.chat_local", return_value=llm_output):
        res = recommender.recommend("best food in cairo")

    assert res["confidence"] == "high"
    assert res["explanation_source"] == "local_llm"
    assert res["ml_ranked"][0]["name"] == "Abou Tarek"
    assert not res["final_recommendation"].startswith("Recommended Restaurant:")
    assert len(res["ml_ranked"]) == 3


def test_hallucinated_llm_restaurant_downgrades_confidence_to_medium() -> None:
    recommender = SingleModelRecommender(MLRanker())
    hallucinated = (
        "Recommended Restaurant: Nonexistent Nile Palace\n"
        "Visit Nonexistent Nile Palace for unforgettable dishes."
    )
    with patch("src.ensemble.chat_local", return_value=hallucinated):
        res = recommender.recommend("koshary in downtown cairo")

    assert res["confidence"] == "medium"
    assert res["explanation_source"] == "local_llm"
    assert len(res["ml_ranked"]) == 5
