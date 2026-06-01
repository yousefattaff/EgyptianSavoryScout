"""
src/ml_ranker.py - ML model for ranking restaurants by user preferences

Uses TF-IDF similarity with hard city filtering and rating-weighted scoring.
"""
import json
import re
from pathlib import Path
from loguru import logger
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(str(Path(__file__).parent.parent))
from config import cfg

# Known Egyptian cities and their aliases for hard filtering
CITY_ALIASES = {
    "cairo":       ["cairo", "wust el balad", "downtown"],
    "alexandria":  ["alexandria", "alex"],
    "giza":        ["giza", "6th of october", "sheikh zayed", "haram", "dokki", "mohandessin"],
    "hurghada":    ["hurghada", "el gouna", "sahl hasheesh"],
    "sharm el sheikh": ["sharm el sheikh", "sharm", "naama bay", "sharks bay", "nabq", "hadaba", "old market"],
    "luxor":       ["luxor"],
    "aswan":       ["aswan"],
    "dahab":       ["dahab"],
    "marsa alam":  ["marsa alam"],
}


def _detect_city(query: str) -> str | None:
    """Detect if the user's query mentions a specific city. Returns canonical city name or None."""
    q = query.lower()
    for canonical, aliases in CITY_ALIASES.items():
        for alias in aliases:
            # Match whole word / phrase
            if re.search(r'\b' + re.escape(alias) + r'\b', q):
                return canonical
    return None


class MLRanker:
    """ML-based restaurant ranker using TF-IDF similarity with city filtering"""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.restaurants = []
        self.restaurant_vectors = None
        self._load_and_fit()

    def _load_and_fit(self):
        """Load restaurants and fit vectorizer"""
        restaurants_file = cfg.paths.restaurants_data
        if not restaurants_file.exists():
            logger.warning(f"Restaurant data not found at {restaurants_file}")
            return

        try:
            data = json.loads(restaurants_file.read_text())
            self.restaurants = data if isinstance(data, list) else data.get("restaurants", [])

            if not self.restaurants:
                logger.warning("No restaurants loaded")
                return

            # Create rich text representations — repeat city/area/cuisine so they carry more weight
            texts = []
            for rest in self.restaurants:
                name = rest.get('name', '')
                cuisine = rest.get('cuisine', '')
                city = rest.get('city', '')
                area = rest.get('area', '')
                location = rest.get('location', '')
                desc = rest.get('description', '')
                # Repeat location keywords 3x so TF-IDF treats them as very important
                text = f"{name} {cuisine} {cuisine} {city} {city} {city} {area} {area} {area} {location} {desc}"
                texts.append(text)

            # Fit vectorizer and transform
            self.restaurant_vectors = self.vectorizer.fit_transform(texts)
            logger.info(f"Loaded and fitted {len(self.restaurants)} restaurants (vocab size: {len(self.vectorizer.vocabulary_)})")
        except Exception as e:
            logger.error(f"Error loading restaurants: {e}")

    def rank(self, query: str, restaurants: list[dict] = None) -> list[dict]:
        """
        Rank restaurants by similarity to user query.
        Applies hard city filter when a city is mentioned.

        Args:
            query: User preference query
            restaurants: List of restaurants to rank (uses loaded if None)

        Returns:
            Sorted list of restaurants by relevance score
        """
        if restaurants is None:
            restaurants = self.restaurants

        if not restaurants or self.restaurant_vectors is None:
            logger.warning("No restaurants to rank")
            return restaurants

        try:
            # --- Hard city filter ---
            target_city = _detect_city(query)
            if target_city:
                logger.info(f"City filter active: '{target_city}'")

            # Transform query
            query_vector = self.vectorizer.transform([query])

            # Calculate similarity scores against ALL restaurants (to use correct indices)
            similarities = cosine_similarity(query_vector, self.restaurant_vectors)[0]

            # Add scores to restaurants and optionally filter
            scored = []
            for i, rest in enumerate(restaurants):
                # Hard city filter: skip restaurants outside the target city
                if target_city:
                    rest_city = (rest.get('city') or '').lower()
                    rest_area = (rest.get('area') or '').lower()
                    rest_location = (rest.get('location') or '').lower()
                    city_aliases = CITY_ALIASES.get(target_city, [target_city])
                    match = any(alias in rest_city or alias in rest_area or alias in rest_location
                                for alias in city_aliases)
                    if not match:
                        continue

                rest_copy = rest.copy()
                sim = float(similarities[i]) if i < len(similarities) else 0.0
                # Blend: 90% TF-IDF similarity + 10% normalized rating (0–1 scale)
                rating = float(rest.get('rating', 3.0))
                rest_copy['relevance_score'] = sim * 0.9 + (rating / 5.0) * 0.1
                scored.append(rest_copy)

            # Sort by combined score
            scored.sort(key=lambda x: x['relevance_score'], reverse=True)

            if target_city:
                logger.info(f"Found {len(scored)} restaurants in '{target_city}'")

            return scored
        except Exception as e:
            logger.error(f"Error ranking restaurants: {e}")
            return restaurants
