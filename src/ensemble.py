"""
src/ensemble.py - Single fine-tuned model recommender for Savory Scout

Simple pipeline:
Query → Fine-tuned Local Model → Complete Recommendation Response
"""
import json
from pathlib import Path
from loguru import logger
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import cfg
from src.llm import chat_local
from src.ml_ranker import MLRanker


class SingleModelRecommender:
    """
    Simplified recommender using only the fine-tuned local model.
    The model handles all reasoning, recommendation generation, and response formatting.
    """

    def __init__(self):
        self.restaurants = self.load_restaurants()
        self.ranker = MLRanker()
        logger.info(f"Initialized recommender with {len(self.restaurants)} restaurants")

    def load_restaurants(self) -> list[dict]:
        """Load restaurant data from JSON"""
        restaurants_file = cfg.paths.restaurants_data
        if not restaurants_file.exists():
            logger.warning(f"Restaurant data not found at {restaurants_file}")
            return []

        try:
            data = json.loads(restaurants_file.read_text())
            restaurants = data if isinstance(data, list) else data.get("restaurants", [])
            logger.info(f"Loaded {len(restaurants)} restaurants")
            return restaurants
        except Exception as e:
            logger.error(f"Error loading restaurants: {e}")
            return []

    def format_restaurants_context(self, restaurants: list[dict], limit: int = 5) -> str:
        """Format restaurant data for model context - explicitly include ratings, location, and cuisine."""
        if not restaurants:
            return "No restaurants available."

        context = "Candidate Restaurants to Choose From:\n"
        for i, rest in enumerate(restaurants[:limit]):
            rating = rest.get('rating', 'N/A')
            cuisine = rest.get('cuisine', 'N/A')
            location = rest.get('location', 'N/A')
            name = rest.get('name', 'Unknown')
            context += f"- {name}: {cuisine} cuisine, Location: {location}, Rating: {rating}/5\n"

        return context

    def recommend(self, query: str) -> dict:
        """
        Generate restaurant recommendation using fine-tuned local model.

        Args:
            query: User's restaurant preference query

        Returns:
            dict with recommendation response matching frontend contract
        """
        if not query or not query.strip():
            return {
                "query": query,
                "ml_ranked": [],
                "mistral_recommendation": None,
                "groq_recommendation": None,
                "final_recommendation": "Please enter a food preference or location.",
                "confidence": "low",
                "error": "Empty query"
            }

        if not self.restaurants:
            return {
                "query": query,
                "ml_ranked": [],
                "mistral_recommendation": None,
                "groq_recommendation": None,
                "final_recommendation": "No restaurant data available.",
                "confidence": "low",
                "error": "No restaurants in database"
            }

        try:
            logger.info(f"Processing query: {query}")

            # Rank candidates using MLRanker (handles city filtering internally)
            raw_candidates = self.ranker.rank(query, self.restaurants)
            
            # Deduplicate candidates by name+location combo
            candidates = []
            seen = set()
            for r in raw_candidates:
                key = (r.get("name", ""), r.get("location", ""))
                if key not in seen:
                    seen.add(key)
                    candidates.append(r)
                if len(candidates) >= 5:
                    break

            # Format restaurant context for the model
            restaurants_context = self.format_restaurants_context(candidates)

            # Create system prompt
            system_prompt = """You are Savory Scout, an expert Egyptian restaurant recommender.
Review the provided Candidates and recommend the single best restaurant matching the user's query, considering location, cuisine, and rating.
Note: "Downtown" / "Wust El Balad" means Downtown Cairo.
Respond ONLY with the exact format:
Recommended Restaurant: [Name]
[2-3 sentence enthusiastic explanation]"""

            # Create messages for the model
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"{restaurants_context}\n\nRecommend the best restaurant for: {query}"}
            ]

            # Get recommendation from model
            logger.info("Calling fine-tuned model for recommendation")
            recommendation = chat_local(messages, temperature=0.7, max_tokens=200)

            # Extract top restaurant from the candidates
            top_restaurant = self._find_mentioned_restaurant(recommendation, candidates)

            # Populate alternates for the frontend
            ml_ranked = []
            if top_restaurant:
                ml_ranked.append(top_restaurant)
                for r in candidates:
                    if r.get("name") != top_restaurant.get("name"):
                        ml_ranked.append(r)
            else:
                ml_ranked = candidates

            # Clean up recommendation text (remove the prefix)
            final_text = recommendation
            if recommendation.startswith("Recommended Restaurant:"):
                parts = recommendation.split('\n', 1)
                if len(parts) > 1:
                    final_text = parts[1].strip()

            # Build response matching frontend contract
            response = {
                "query": query,
                "ml_ranked": ml_ranked,
                "mistral_recommendation": None,
                "groq_recommendation": None,
                "final_recommendation": final_text,
                "confidence": "high" if top_restaurant else "medium",
                "error": None
            }

            logger.info(f"Recommendation generated with confidence: {response['confidence']}")
            return response

        except Exception as e:
            logger.error(f"Recommendation error: {e}")
            return {
                "query": query,
                "ml_ranked": [],
                "mistral_recommendation": None,
                "groq_recommendation": None,
                "final_recommendation": "Unable to generate recommendation. Please try again.",
                "confidence": "low",
                "error": str(e)
            }

    def _find_mentioned_restaurant(self, recommendation: str, candidates: list[dict]) -> dict | None:
        """
        Try to find which restaurant was mentioned in the recommendation from the candidates.
        Returns the restaurant dict if found, None otherwise.
        """
        if not recommendation or not candidates:
            return None

        # 1. Try to parse exact name from our requested format
        if recommendation.startswith("Recommended Restaurant:"):
            name_line = recommendation.split("\n")[0]
            name = name_line.replace("Recommended Restaurant:", "").strip().lower()
            for r in candidates:
                if r.get("name", "").lower() == name:
                    return r
            # If not exact match, fall back to substring match within candidates
            for r in candidates:
                if r.get("name", "").lower() in name:
                    return r

        # 2. Fallback: Search for candidate names in the full recommendation text
        recommendation_lower = recommendation.lower()
        
        # Sort candidates by name length descending so we match "Koshary Abou Tarek" before "Koshary"
        sorted_candidates = sorted(candidates, key=lambda x: len(x.get("name", "")), reverse=True)
        
        for rest in sorted_candidates:
            rest_name = rest.get("name", "").lower()
            if rest_name and rest_name in recommendation_lower:
                return rest

        # If no match found among candidates, fallback to the top-ranked candidate
        return candidates[0]


# Keep backwards compatibility with old ensemble name
MultiModalEnsemble = SingleModelRecommender
