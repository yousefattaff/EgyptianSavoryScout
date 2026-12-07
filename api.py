"""FastAPI wrapper for Savory Scout restaurant recommender."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel

from config import cfg
from src.ensemble import SingleModelRecommender
from src.llm import is_local_model_configured, reset_model

# Reset model cache on startup
reset_model()

app = FastAPI(
    title="Savory Scout API",
    description="City-aware Egyptian restaurant ranker with optional fine-tuned local explainer",
    version="2.0.0",
)

cors_origins = cfg.server.cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials="*" not in cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

recommender = SingleModelRecommender()


class RecommendRequest(BaseModel):
    query: str


class Restaurant(BaseModel):
    name: str
    id: str | int | None = None
    rating: float | str | None = None
    cuisine: str | None = None
    category: str | None = None
    city: str | None = None
    area: str | None = None
    location: str | None = None
    description: str | None = None
    relevance_score: float | None = None
    longitude: float | None = None
    latitude: float | None = None


class RecommendResponse(BaseModel):
    query: str
    ml_ranked: list[Restaurant]
    mistral_recommendation: str | None
    groq_recommendation: str | None
    final_recommendation: str
    confidence: str  # "high" | "medium" | "low"
    explanation_source: str = "local_llm"  # "local_llm" | "ranker_fallback" | "none"
    error: str | None = None


@app.get("/health")
async def health_check() -> dict[str, object]:
    """Health check endpoint with dataset and optional local model status."""
    supported = recommender.ranker.supported_cities()
    return {
        "status": "ok",
        "service": "Savory Scout API",
        "restaurants_loaded": len(recommender.restaurants),
        "supported_cities_count": len(supported),
        "supported_cities": supported,
        "local_model_configured": is_local_model_configured(),
    }


@app.get("/cities")
async def list_cities() -> dict[str, object]:
    """Return covered Egyptian cities and restaurant counts."""
    return {
        "cities": recommender.ranker.city_counts(),
        "total_restaurants": len(recommender.restaurants),
    }


@app.post("/recommend")
def recommend(request: RecommendRequest) -> RecommendResponse:
    """Get ranked restaurant recommendations and an explanation (sync for threadpool)."""
    try:
        if not request.query or not request.query.strip():
            return RecommendResponse(
                query=request.query,
                ml_ranked=[],
                mistral_recommendation=None,
                groq_recommendation=None,
                final_recommendation="Please enter a food preference or location.",
                confidence="low",
                explanation_source="none",
                error="Empty query",
            )

        logger.info(f"Processing recommendation request: {request.query}")
        result = recommender.recommend(request.query)

        ml_ranked_restaurants = [
            Restaurant(
                id=r.get("id"),
                name=r.get("name", ""),
                rating=r.get("rating"),
                cuisine=r.get("cuisine"),
                category=r.get("category"),
                city=r.get("city"),
                area=r.get("area"),
                location=r.get("location"),
                description=r.get("description"),
                relevance_score=r.get("relevance_score"),
                longitude=r.get("longitude"),
                latitude=r.get("latitude"),
            )
            for r in result.get("ml_ranked", [])
        ]

        response = RecommendResponse(
            query=request.query,
            ml_ranked=ml_ranked_restaurants,
            mistral_recommendation=result.get("mistral_recommendation"),
            groq_recommendation=result.get("groq_recommendation"),
            final_recommendation=result.get("final_recommendation", ""),
            confidence=result.get("confidence", "medium"),
            explanation_source=result.get("explanation_source", "local_llm"),
            error=result.get("error"),
        )
        logger.info(
            f"Recommendation sent: {response.confidence} confidence ({response.explanation_source})"
        )
        return response

    except Exception as e:
        logger.error(f"Recommendation error: {e}")
        return RecommendResponse(
            query=request.query,
            ml_ranked=[],
            mistral_recommendation=None,
            groq_recommendation=None,
            final_recommendation="Unable to generate recommendation. Please try again.",
            confidence="low",
            explanation_source="none",
            error=str(e),
        )


@app.get("/")
async def root() -> dict[str, object]:
    """Root endpoint returning API metadata."""
    return {
        "service": "Savory Scout API",
        "version": "2.0.0",
        "endpoints": {
            "health": "/health",
            "cities": "/cities",
            "recommend": "POST /recommend",
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
