"""Unit tests for etl transform, merge, and city normalization."""

from __future__ import annotations

import json

from etl.merge import append_missing, merge_records
from etl.normalize import normalize_catalog, normalize_city_and_area
from etl.overture import record_from_overture
from etl.transform import transform_element


def test_transform_uses_english_name_cuisine_and_area() -> None:
    element = {
        "type": "node",
        "id": 33756452,
        "lat": 28.4941,
        "lon": 34.5182,
        "tags": {
            "amenity": "restaurant",
            "name": "عروسة البحر",
            "name:en": "Sea Bride",
            "name:ar": "عروسة البحر",
            "cuisine": "seafood",
            "addr:suburb": "Mashraba",
            "addr:city": "Dahab",
        },
    }

    record = transform_element(element, "Dahab")

    assert record is not None
    assert record["name"] == "Sea Bride"
    assert record["cuisine"] == "Seafood"
    assert record["city"] == "Dahab"
    assert record["area"] == "Mashraba"
    assert record["source"] == "openstreetmap"
    assert record["osm_id"] == 33756452
    assert "عروسة البحر" in record["description"]
    assert "rating" not in record


def test_dokki_address_is_classified_as_giza() -> None:
    element = {
        "type": "node",
        "id": 10,
        "lat": 30.038,
        "lon": 31.212,
        "tags": {
            "amenity": "cafe",
            "name": "Example Cafe",
            "addr:suburb": "Dokki",
            "addr:city": "Cairo",
        },
    }

    record = transform_element(element, "Cairo")
    assert record is not None
    assert record["city"] == "Giza"
    assert record["area"] == "Dokki"
    assert record["cuisine"] == "Cafe"


def test_bakery_shop_is_kept() -> None:
    element = {
        "type": "node",
        "id": 77,
        "lat": 30.05,
        "lon": 31.24,
        "tags": {"shop": "bakery", "name": "El Abd", "addr:city": "Cairo"},
    }

    record = transform_element(element, "Cairo")
    assert record is not None
    assert record["cuisine"] == "Bakery"
    assert record["city"] == "Cairo"


def test_overture_dokki_spelling_maps_to_giza() -> None:
    record = record_from_overture(
        {
            "id": "abc",
            "name": "Test Cafe",
            "basic_category": "cafe",
            "taxonomy": "cafe",
            "locality": "الدقى",
            "address": "",
            "country": "EG",
            "latitude": 30.038,
            "longitude": 31.212,
        }
    )

    assert record is not None
    assert record["city"] == "Giza"
    assert record["area"] == "Dokki"
    assert record["source"] == "overture"


def test_append_missing_keeps_existing_and_skips_same_spot() -> None:
    existing = [
        {
            "id": 1,
            "name": "Sea Bride",
            "city": "Dahab",
            "latitude": 28.49,
            "longitude": 34.51,
            "source": "openstreetmap",
        }
    ]
    incoming = [
        {
            "name": "Sea Bride",
            "city": "Dahab",
            "latitude": 28.4901,
            "longitude": 34.5101,
            "source": "overture",
            "overture_id": "a",
        },
        {
            "name": "New Place",
            "city": "Minya",
            "latitude": 28.1,
            "longitude": 30.75,
            "source": "overture",
            "overture_id": "b",
        },
    ]

    merged, report = append_missing(existing, incoming)

    assert report["added"] == 1
    assert report["total"] == 2
    assert merged[0]["source"] == "openstreetmap"
    assert merged[1]["name"] == "New Place"


def test_merge_replaces_same_name_and_city_and_keeps_the_rest() -> None:
    existing = [
        {
            "id": 1,
            "name": "Sea Bride",
            "city": "Dahab",
            "cuisine": "Grill",
            "description": "synthetic",
        },
        {"id": 2, "name": "Only Synthetic", "city": "Cairo", "cuisine": "Cafe"},
    ]
    incoming = [
        {
            "name": "Sea Bride",
            "city": "Dahab",
            "cuisine": "Seafood",
            "area": "Mashraba",
            "location": "Mashraba, Dahab",
            "latitude": 28.49,
            "longitude": 34.51,
            "description": "real",
            "source": "openstreetmap",
            "osm_type": "node",
            "osm_id": 5,
        }
    ]

    merged, report = merge_records(existing, incoming)

    assert report["replaced"] == 1
    assert report["added"] == 1
    assert report["total"] == 2
    names = {record["name"]: record for record in merged}
    assert names["Only Synthetic"]["id"] == 2
    assert names["Sea Bride"]["source"] == "openstreetmap"
    json.dumps(merged)


def test_city_normalizer_collapses_noisy_arabic_and_typos() -> None:
    assert normalize_city_and_area("مدينة العاشر من رمضان", "") == ("10th of Ramadan", "")
    assert normalize_city_and_area("المحلة الكبرى قسم 1", "") == ("El Mahalla El Kubra", "")
    assert normalize_city_and_area("Kahire", "") == ("Cairo", "")
    assert normalize_city_and_area("El Obour Ciity", "") == ("Obour", "")
    assert normalize_city_and_area("Sharm Al Shiekh", "") == ("Sharm El Sheikh", "")
    assert normalize_city_and_area("Sīdī ‘Abd ar Raḩmān", "") == (
        "El Alamein",
        "Sidi Abdelrahman",
    )
    assert normalize_city_and_area("Râs el-Barr", "") == ("Ras El Bar", "")

    cleaned, stats = normalize_catalog(
        [
            {"name": "Spot 1", "cuisine": "Cafe", "city": "Kahire", "area": ""},
            {"name": "Spot 2", "cuisine": "Grill", "city": "المحلة الكبرى قسم 1", "area": ""},
        ]
    )
    assert cleaned[0]["city"] == "Cairo"
    assert cleaned[1]["city"] == "El Mahalla El Kubra"
    assert stats["clean_unique_cities"] == 2
