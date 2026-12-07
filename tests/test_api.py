"""API integration tests for api.py against the 42,963-venue catalog."""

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
    assert health_json["restaurants_loaded"] == 42963
    assert health_json["local_model_configured"] is False
    assert "Cairo" in health_json["supported_cities"]
    assert "Luxor" in health_json["supported_cities"]


def test_cities_endpoint_reports_nationwide_total() -> None:
    res = client.get("/cities")
    assert res.status_code == 200
    data = res.json()
    assert data["total_restaurants"] == 42963
    assert sum(data["cities"].values()) == 42963
    for expected in ("Cairo", "Giza", "Alexandria", "Luxor", "Mansoura", "Dahab"):
        assert expected in data["cities"]


def test_recommend_cairo_and_luxor_real_venues() -> None:
    cairo_res = client.post("/recommend", json={"query": "best koshary in downtown cairo"})
    assert cairo_res.status_code == 200
    cairo = cairo_res.json()
    assert cairo["error"] is None
    assert cairo["explanation_source"] == "ranker_fallback"
    assert len(cairo["ml_ranked"]) == 5
    first = cairo["ml_ranked"][0]
    assert first["city"] == "Cairo"
    assert first["latitude"] is not None
    assert first["longitude"] is not None
    assert "/5" not in cairo["final_recommendation"]

    luxor_res = client.post("/recommend", json={"query": "seafood in luxor"})
    assert luxor_res.status_code == 200
    luxor = luxor_res.json()
    assert luxor["error"] is None
    assert luxor["explanation_source"] == "ranker_fallback"
    assert len(luxor["ml_ranked"]) == 5
    assert all(r["city"] == "Luxor" for r in luxor["ml_ranked"])


def test_recommend_empty_query() -> None:
    res = client.post("/recommend", json={"query": ""})
    assert res.status_code == 200
    body = res.json()
    assert body["confidence"] == "low"
    assert body["error"] == "Empty query"
