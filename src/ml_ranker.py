"""src/ml_ranker.py - ML model for ranking restaurants by user preferences.

Uses TF-IDF similarity with word-boundary city/area filtering and rating-weighted scoring.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from loguru import logger
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import cfg

# Original v1 aliases preserved so evaluation ablations can measure v1 vs v2 cleanly.
LEGACY_CITY_ALIASES: dict[str, list[str]] = {
    "cairo": ["cairo", "wust el balad", "downtown"],
    "alexandria": ["alexandria", "alex"],
    "giza": ["giza", "6th of october", "sheikh zayed", "haram", "dokki", "mohandessin"],
    "hurghada": ["hurghada", "el gouna", "sahl hasheesh"],
    "sharm el sheikh": [
        "sharm el sheikh",
        "sharm",
        "naama bay",
        "sharks bay",
        "nabq",
        "hadaba",
        "old market",
    ],
    "luxor": ["luxor"],
    "aswan": ["aswan"],
    "dahab": ["dahab"],
    "marsa alam": ["marsa alam"],
}

# Expanded v2 aliases covering all 25 areas in data/restaurants/restaurants.json
# plus major Egyptian cities and neighborhoods.
CITY_ALIASES: dict[str, list[str]] = {
    "cairo": [
        "cairo",
        "downtown",
        "wust el balad",
        "heliopolis",
        "maadi",
        "nasr city",
        "zamalek",
        "new cairo",
        "tagamoa",
        "fifth settlement",
        "garden city",
    ],
    "alexandria": [
        "alexandria",
        "alex",
        "gleem",
        "montaza",
        "sidi gaber",
        "smouha",
        "stanley",
        "san stefano",
        "miami",
    ],
    "giza": [
        "giza",
        "6th of october",
        "sheikh zayed",
        "haram",
        "dokki",
        "mohandessin",
        "agouza",
        "october",
    ],
    "hurghada": [
        "hurghada",
        "dahar",
        "el gouna",
        "makadi bay",
        "sahl hasheesh",
        "sheraton road",
    ],
    "sharm el sheikh": [
        "sharm el sheikh",
        "sharm",
        "naama bay",
        "sharks bay",
        "nabq",
        "hadaba",
        "old market",
    ],
    # Recognized Egyptian cities not yet populated in restaurants.json
    # so queries return an honest empty result instead of off-city guesses.
    "luxor": ["luxor"],
    "aswan": ["aswan"],
    "dahab": ["dahab"],
    "marsa alam": ["marsa alam"],
    "port said": ["port said"],
    "ismailia": ["ismailia"],
    "suez": ["suez"],
    "mansoura": ["mansoura"],
    "tanta": ["tanta"],
    "fayoum": ["fayoum"],
}


def _sorted_alias_pairs(city_aliases: dict[str, list[str]]) -> list[tuple[str, str]]:
    """Return (alias, canonical_city) pairs ordered longest-alias-first."""
    pairs = [
        (alias.lower(), canonical.lower())
        for canonical, aliases in city_aliases.items()
        for alias in aliases
    ]
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def _detect_city(
    query: str,
    city_aliases: dict[str, list[str]] | None = None,
) -> str | None:
    """Detect a mentioned Egyptian city or area using longest-alias-first word boundaries."""
    q = query.lower()
    aliases = city_aliases or CITY_ALIASES
    for alias, canonical in _sorted_alias_pairs(aliases):
        if re.search(rf"\b{re.escape(alias)}\b", q):
            return canonical
    return None


def _restaurant_matches_city(
    rest: dict,
    target_city: str,
    city_aliases: dict[str, list[str]] | None = None,
) -> bool:
    """Return True when the restaurant belongs to target_city via exact or word-boundary match."""
    rest_city = (rest.get("city") or "").strip().lower()
    if rest_city == target_city.lower():
        return True

    aliases = (city_aliases or CITY_ALIASES).get(target_city, [target_city])
    fields = (
        rest_city,
        (rest.get("area") or "").strip().lower(),
        (rest.get("location") or "").strip().lower(),
    )
    patterns = [re.compile(rf"\b{re.escape(alias.lower())}\b") for alias in aliases]
    return any(pattern.search(field) for field in fields if field for pattern in patterns)


def _safe_rating(value: object, default: float = 3.0) -> float:
    """Convert rating inputs safely to a bounded [0.0, 5.0] float."""
    if value is None or isinstance(value, bool):
        return default
    try:
        rating = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(rating) or math.isinf(rating):
        return default
    return max(0.0, min(5.0, rating))


def _restaurant_to_text(rest: dict) -> str:
    """Build weighted text representation for TF-IDF vectorization."""
    name = rest.get("name", "")
    cuisine = rest.get("cuisine", "")
    city = rest.get("city", "")
    area = rest.get("area", "")
    location = rest.get("location", "")
    desc = rest.get("description", "")
    return f"{name} {cuisine} {cuisine} {city} {city} {city} {area} {area} {area} {location} {desc}"


class MLRanker:
    """ML-based restaurant ranker using TF-IDF similarity with word-boundary city filtering."""

    def __init__(
        self,
        restaurants_file: Path | None = None,
        restaurants: list[dict] | None = None,
        city_aliases: dict[str, list[str]] | None = None,
    ) -> None:
        self.restaurants_file = restaurants_file or cfg.paths.restaurants_data
        self.city_aliases = city_aliases or CITY_ALIASES
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.restaurants: list[dict] = []
        self.restaurant_vectors = None
        if restaurants is not None:
            self._fit_restaurants(restaurants)
        else:
            self._load_and_fit()

    def _fit_restaurants(self, restaurants: list[dict]) -> None:
        """Store restaurants and fit TF-IDF vectors."""
        self.restaurants = list(restaurants)
        if not self.restaurants:
            self.restaurant_vectors = None
            logger.warning("No restaurants loaded")
            return

        texts = [_restaurant_to_text(rest) for rest in self.restaurants]
        self.restaurant_vectors = self.vectorizer.fit_transform(texts)
        logger.info(
            f"Loaded and fitted {len(self.restaurants)} restaurants "
            f"(vocab size: {len(self.vectorizer.vocabulary_)})"
        )

    def _load_and_fit(self) -> None:
        """Load restaurants from disk with UTF-8 encoding and fit vectorizer."""
        if not self.restaurants_file.exists():
            logger.warning(f"Restaurant data not found at {self.restaurants_file}")
            return

        try:
            data = json.loads(self.restaurants_file.read_text(encoding="utf-8"))
            loaded = data if isinstance(data, list) else data.get("restaurants", [])
            self._fit_restaurants(loaded)
        except Exception as e:
            logger.error(f"Error loading restaurants: {e}")

    def supported_cities(self) -> list[str]:
        """Return sorted list of unique canonical cities loaded in the corpus."""
        cities = {
            (rest.get("city") or "").strip()
            for rest in self.restaurants
            if (rest.get("city") or "").strip()
        }
        return sorted(cities)

    def city_counts(self) -> dict[str, int]:
        """Return count of restaurants per loaded city sorted alphabetically."""
        counts = Counter(
            (rest.get("city") or "").strip()
            for rest in self.restaurants
            if (rest.get("city") or "").strip()
        )
        return dict(sorted(counts.items()))

    def rank(
        self,
        query: str,
        restaurants: list[dict] | None = None,
        *,
        apply_city_filter: bool = True,
    ) -> list[dict]:
        """Rank restaurants by TF-IDF similarity and normalized rating with optional city filter."""
        using_corpus = restaurants is None or restaurants is self.restaurants
        target_list = self.restaurants if restaurants is None else restaurants

        if not target_list or self.restaurant_vectors is None:
            logger.warning("No restaurants to rank")
            return list(target_list)

        try:
            target_city = _detect_city(query, self.city_aliases) if apply_city_filter else None
            if target_city:
                logger.info(f"City filter active: '{target_city}'")

            query_vector = self.vectorizer.transform([query])
            if using_corpus:
                candidate_vectors = self.restaurant_vectors
            else:
                candidate_vectors = self.vectorizer.transform(
                    [_restaurant_to_text(rest) for rest in target_list]
                )

            similarities = cosine_similarity(query_vector, candidate_vectors)[0]

            scored: list[dict] = []
            for i, rest in enumerate(target_list):
                if target_city and not _restaurant_matches_city(
                    rest, target_city, self.city_aliases
                ):
                    continue

                rest_copy = rest.copy()
                sim = float(similarities[i]) if i < len(similarities) else 0.0
                rating = _safe_rating(rest.get("rating"), default=3.0)
                rest_copy["relevance_score"] = sim * 0.9 + (rating / 5.0) * 0.1
                scored.append(rest_copy)

            scored.sort(key=lambda x: x["relevance_score"], reverse=True)

            if target_city:
                logger.info(f"Found {len(scored)} restaurants in '{target_city}'")

            return scored
        except Exception as e:
            logger.error(f"Error ranking restaurants: {e}")
            return list(target_list)
