"""API integration tests for api.py using FastAPI TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_root_and_health_endpoints() -> None:
    root_res = client.get("/")
    assert root_res.status_code == 200
    root_json = root_res.json()
    assert root_json["service"] == "Savory Scout API"
    assert root_json["endpoints"]["cities"] == "/cities"

    health_res = client.get("/health")
    assert health_res.status_code == 200
    health_json = health_res.json()
    assert health_json["status"] == "ok"
    assert health_json["restaurants_loaded"] == 1000
    assert health_json["local_model_configured"] is False
    assert "Cairo" in health_json["supported_cities"]


def test_cities_endpoint() -> None:
    res = client.get("/cities")
    assert res.status_code == 200
    data = res.json()
    assert data["total_restaurants"] == 1000
    assert sum(data["cities"].values()) == 1000
    assert set(data["cities"].keys()) == {
        "Alexandria",
        "Cairo",
        "Giza",
        "Hurghada",
        "Sharm El Sheikh",
    }


def test_recommend_cairo_query_uses_ranker_fallback_and_populates_coords() -> None:
    res = client.post("/recommend", json={"query": "best koshary in downtown cairo"})
    assert res.status_code == 200
    body = res.json()
    assert body["error"] is None
    assert body["explanation_source"] == "ranker_fallback"
    assert body["confidence"] == "medium"
    assert len(body["ml_ranked"]) == 5
    first = body["ml_ranked"][0]
    assert first["city"] == "Cairo"
    assert first["id"] is not None
    assert first["latitude"] is not None
    assert first["longitude"] is not None


def test_recommend_unsupported_city_returns_empty_honest_response() -> None:
    res = client.post("/recommend", json={"query": "seafood in luxor"})
    assert res.status_code == 200
    body = res.json()
    assert body["error"] is None
    assert body["ml_ranked"] == []
    assert body["confidence"] == "low"
    assert body["explanation_source"] == "none"
    assert "Cairo" in body["final_recommendation"]


def test_recommend_empty_query() -> None:
    res = client.post("/recommend", json={"query": ""})
    assert res.status_code == 200
    body = res.json()
    assert body["confidence"] == "low"
    assert body["error"] == "Empty query"
