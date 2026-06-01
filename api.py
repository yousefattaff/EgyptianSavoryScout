"""
FastAPI wrapper for Savory Scout single-model recommender
Serves the React frontend with restaurant recommendations from fine-tuned local model
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from loguru import logger
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from config import cfg
from src.ensemble import SingleModelRecommender
from src.llm import reset_model

# Reset model cache on startup
reset_model()

# Initialize FastAPI app
app = FastAPI(
    title="Savory Scout API",
    description="Fine-tuned local model restaurant recommendation engine",
    version="2.0.0"
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize recommender
recommender = SingleModelRecommender()

# Request/Response models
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
    error: str | None = None

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "ok", "service": "Savory Scout API"}

@app.post("/recommend")
async def recommend(request: RecommendRequest) -> RecommendResponse:
    """
    Get restaurant recommendation using fine-tuned local model

    Args:
        request: RecommendRequest with query string

    Returns:
        RecommendResponse with recommendation from local model
    """
    try:
        if not request.query or not request.query.strip():
            return RecommendResponse(
                query=request.query,
                ml_ranked=[],
                mistral_recommendation=None,
                groq_recommendation=None,
                final_recommendation="Please enter a food preference or location.",
                confidence="low",
                error="Empty query"
            )

        logger.info(f"Processing recommendation request: {request.query}")

        # Get recommendation from single model
        result = recommender.recommend(request.query)

        # Transform ml_ranked to Restaurant objects
        ml_ranked_restaurants = [
            Restaurant(
                name=r.get("name", ""),
                rating=r.get("rating"),
                cuisine=r.get("cuisine"),
                location=r.get("location"),
                description=r.get("description"),
                relevance_score=r.get("relevance_score"),
                city=r.get("city"),
                area=r.get("area"),
            )
            for r in result.get("ml_ranked", [])
        ]

        # Build response
        response = RecommendResponse(
            query=request.query,
            ml_ranked=ml_ranked_restaurants,
            mistral_recommendation=result.get("mistral_recommendation"),
            groq_recommendation=result.get("groq_recommendation"),
            final_recommendation=result.get("final_recommendation", ""),
            confidence=result.get("confidence", "medium"),
            error=result.get("error")
        )

        logger.info(f"Recommendation sent: {response.confidence} confidence")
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
            error=str(e)
        )

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "Savory Scout API",
        "version": "2.0.0",
        "endpoints": {
            "health": "/health",
            "recommend": "POST /recommend"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
