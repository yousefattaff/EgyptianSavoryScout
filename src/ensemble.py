"""src/ensemble.py - Recommender pipeline for Savory Scout.

Pipeline:
Query -> City-Aware TF-IDF Ranker -> Fine-tuned Local Model (or Deterministic Fallback)
"""

from __future__ import annotations

import json
import re

from loguru import logger

from config import cfg
from src.llm import LocalModelUnavailableError, chat_local
from src.ml_ranker import MLRanker, _detect_city, _safe_rating


class SingleModelRecommender:
    """Recommender combining TF-IDF ranking with an optional fine-tuned local LLM explainer."""

    def __init__(self, ranker: MLRanker | None = None) -> None:
        self.ranker = ranker or MLRanker()
        self.restaurants = self.ranker.restaurants
        logger.info(f"Initialized recommender with {len(self.restaurants)} restaurants")

    def load_restaurants(self) -> list[dict]:
        """Load restaurant data from JSON with UTF-8 encoding."""
        restaurants_file = cfg.paths.restaurants_data
        if not restaurants_file.exists():
            logger.warning(f"Restaurant data not found at {restaurants_file}")
            return []

        try:
            data = json.loads(restaurants_file.read_text(encoding="utf-8"))
            restaurants = data if isinstance(data, list) else data.get("restaurants", [])
            logger.info(f"Loaded {len(restaurants)} restaurants")
            return restaurants
        except Exception as e:
            logger.error(f"Error loading restaurants: {e}")
            return []

    def format_restaurants_context(self, restaurants: list[dict], limit: int = 5) -> str:
        """Format candidate restaurant rows for local LLM prompt context."""
        if not restaurants:
            return "No restaurants available."

        lines = ["Candidate Restaurants to Choose From:"]
        for rest in restaurants[:limit]:
            rating = rest.get("rating", "N/A")
            cuisine = rest.get("cuisine", "N/A")
            location = rest.get("location", "N/A")
            name = rest.get("name", "Unknown")
            lines.append(f"- {name}: {cuisine} cuisine, Location: {location}, Rating: {rating}/5")

        return "\n".join(lines) + "\n"

    def _build_ranker_fallback(self, query: str, candidates: list[dict]) -> str:
        """Build deterministic explanation grounded in the top TF-IDF candidate."""
        top = candidates[0]
        name = top.get("name", "Top Match")
        cuisine = top.get("cuisine") or "Egyptian"
        location = (
            top.get("location")
            or ", ".join(p for p in [top.get("area"), top.get("city")] if p)
            or "Egypt"
        )
        rating = f"{_safe_rating(top.get('rating')):.1f}"

        alt_names = [
            str(r.get("name")) for r in candidates[1:4] if r.get("name") and r.get("name") != name
        ]
        if alt_names:
            alt_text = f" Strong alternatives include {', '.join(alt_names)}."
        else:
            alt_text = ""

        return (
            f"Top ranked match for '{query}': {name} ({cuisine} in {location}, "
            f"rated {rating}/5 based on TF-IDF relevance and rating).{alt_text}"
        )

    def recommend(self, query: str) -> dict:
        """Generate a grounded restaurant recommendation response matching the API contract."""
        if not query or not query.strip():
            return {
                "query": query,
                "ml_ranked": [],
                "mistral_recommendation": None,
                "groq_recommendation": None,
                "final_recommendation": "Please enter a food preference or location.",
                "confidence": "low",
                "explanation_source": "none",
                "error": "Empty query",
            }

        if not self.restaurants:
            return {
                "query": query,
                "ml_ranked": [],
                "mistral_recommendation": None,
                "groq_recommendation": None,
                "final_recommendation": "No restaurant data available.",
                "confidence": "low",
                "explanation_source": "none",
                "error": "No restaurants in database",
            }

        logger.info(f"Processing query: {query}")

        raw_candidates = self.ranker.rank(query, self.restaurants)
        candidates: list[dict] = []
        seen: set[tuple[str, str]] = set()
        limit = cfg.recommender.top_recommendations
        for r in raw_candidates:
            key = (
                (r.get("name") or "").strip().lower(),
                (r.get("location") or "").strip().lower(),
            )
            if key not in seen:
                seen.add(key)
                candidates.append(r)
            if len(candidates) >= limit:
                break

        # Guard against hallucinating when a city filter leaves zero candidates.
        if not candidates:
            target_city = _detect_city(query, self.ranker.city_aliases)
            covered = ", ".join(self.ranker.supported_cities())
            city_phrase = f" in {target_city.title()}" if target_city else ""
            return {
                "query": query,
                "ml_ranked": [],
                "mistral_recommendation": None,
                "groq_recommendation": None,
                "final_recommendation": (
                    f"No restaurants found matching your request{city_phrase}. "
                    f"Currently covered cities: {covered}."
                ),
                "confidence": "low",
                "explanation_source": "none",
                "error": None,
            }

        restaurants_context = self.format_restaurants_context(candidates, limit=limit)
        system_prompt = (
            "You are Savory Scout, an expert Egyptian restaurant recommender.\n"
            "Review the provided Candidates and recommend the single best restaurant matching the "
            "user's query, considering location, cuisine, and rating.\n"
            'Note: "Downtown" / "Wust El Balad" means Downtown Cairo.\n'
            "Respond ONLY with the exact format:\n"
            "Recommended Restaurant: [Name]\n"
            "[2-3 sentence enthusiastic explanation]"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"{restaurants_context}\n\nRecommend the best restaurant for: {query}",
            },
        ]

        try:
            logger.info("Calling fine-tuned model for recommendation")
            recommendation = chat_local(
                messages,
                temperature=cfg.recommender.temperature,
                max_tokens=200,
            )

            top_restaurant = self._find_mentioned_restaurant(recommendation, candidates)

            if top_restaurant is not None:
                top_key = (
                    (top_restaurant.get("name") or "").strip().lower(),
                    (top_restaurant.get("location") or "").strip().lower(),
                )
                ml_ranked = [top_restaurant] + [
                    r
                    for r in candidates
                    if (
                        (r.get("name") or "").strip().lower(),
                        (r.get("location") or "").strip().lower(),
                    )
                    != top_key
                ]
            else:
                ml_ranked = list(candidates)

            final_text = recommendation
            if recommendation.startswith("Recommended Restaurant:"):
                parts = recommendation.split("\n", 1)
                if len(parts) > 1:
                    final_text = parts[1].strip()

            response = {
                "query": query,
                "ml_ranked": ml_ranked,
                "mistral_recommendation": None,
                "groq_recommendation": None,
                "final_recommendation": final_text,
                "confidence": "high" if top_restaurant is not None else "medium",
                "explanation_source": "local_llm",
                "error": None,
            }
            logger.info(f"Recommendation generated with confidence: {response['confidence']}")
            return response

        except LocalModelUnavailableError as e:
            logger.info(f"Local LLM unavailable ({e}); using ranker fallback explanation")
            return {
                "query": query,
                "ml_ranked": list(candidates),
                "mistral_recommendation": None,
                "groq_recommendation": None,
                "final_recommendation": self._build_ranker_fallback(query, candidates),
                "confidence": "medium",
                "explanation_source": "ranker_fallback",
                "error": None,
            }
        except Exception as e:
            logger.error(f"Recommendation generation error: {e}")
            return {
                "query": query,
                "ml_ranked": list(candidates),
                "mistral_recommendation": None,
                "groq_recommendation": None,
                "final_recommendation": self._build_ranker_fallback(query, candidates),
                "confidence": "low",
                "explanation_source": "ranker_fallback",
                "error": str(e),
            }

    def _find_mentioned_restaurant(
        self,
        recommendation: str,
        candidates: list[dict],
    ) -> dict | None:
        """Identify which candidate restaurant the LLM named, or return None if ungrounded."""
        if not recommendation or not candidates:
            return None

        sorted_candidates = sorted(
            candidates,
            key=lambda x: len((x.get("name") or "").strip()),
            reverse=True,
        )

        if recommendation.startswith("Recommended Restaurant:"):
            name_line = recommendation.split("\n", 1)[0]
            name = name_line.replace("Recommended Restaurant:", "").strip().lower()
            for r in sorted_candidates:
                cand_name = (r.get("name") or "").strip().lower()
                if cand_name and cand_name == name:
                    return r
            for r in sorted_candidates:
                cand_name = (r.get("name") or "").strip().lower()
                if cand_name and re.search(rf"\b{re.escape(cand_name)}\b", name):
                    return r

        recommendation_lower = recommendation.lower()
        for rest in sorted_candidates:
            rest_name = (rest.get("name") or "").strip().lower()
            if rest_name and re.search(rf"\b{re.escape(rest_name)}\b", recommendation_lower):
                return rest

        return None


# Keep backwards compatibility with old ensemble name
MultiModalEnsemble = SingleModelRecommender
