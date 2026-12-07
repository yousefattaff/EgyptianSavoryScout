"""Fetch restaurant, cafe, and fast-food venues from the public Overpass API.

OpenStreetMap data is © OpenStreetMap contributors, licensed under ODbL.
https://www.openstreetmap.org/copyright
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

USER_AGENT = "EgyptianSavoryScout/1.0 (public restaurant dataset refresh)"
ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
)


def curl_bin() -> str:
    return "curl.exe" if os.name == "nt" else "curl"


def query_for(bbox: tuple[float, float, float, float]) -> str:
    south, west, north, east = bbox
    box = f"{south},{west},{north},{east}"
    return (
        "[out:json][timeout:90];\n"
        "(\n"
        f'  nwr["amenity"="restaurant"]({box});\n'
        f'  nwr["amenity"="cafe"]({box});\n'
        f'  nwr["amenity"="fast_food"]({box});\n'
        ");\n"
        "out center;\n"
    )


def _quadrants(bbox: tuple[float, float, float, float]) -> list[tuple[float, float, float, float]]:
    south, west, north, east = bbox
    mid_lat = (south + north) / 2
    mid_lon = (west + east) / 2
    return [
        (south, west, mid_lat, mid_lon),
        (south, mid_lon, mid_lat, east),
        (mid_lat, west, north, mid_lon),
        (mid_lat, mid_lon, north, east),
    ]


def _post(query: str, destination: Path) -> dict:
    query_path = destination.with_suffix(".overpassql")
    query_path.write_text(query, encoding="utf-8")
    errors: list[str] = []
    for endpoint in ENDPOINTS:
        partial = destination.with_suffix(".part.json")
        command = [
            curl_bin(),
            "-sS",
            "--fail-with-body",
            "--max-time",
            "150",
            "--retry",
            "1",
            "-A",
            USER_AGENT,
            "-X",
            "POST",
            endpoint,
            "--data-binary",
            f"@{query_path}",
            "-o",
            str(partial),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0 or not partial.exists() or partial.stat().st_size == 0:
            errors.append(completed.stderr.strip() or f"{endpoint} failed")
            partial.unlink(missing_ok=True)
            time.sleep(3)
            continue
        try:
            payload = json.loads(partial.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{endpoint} returned non-JSON: {exc}")
            partial.unlink(missing_ok=True)
            continue
        remark = str(payload.get("remark", ""))
        if (
            payload.get("elements") is None
            or "timed out" in remark.casefold()
            or "runtime error" in remark.casefold()
        ):
            errors.append(remark or f"{endpoint} returned no elements")
            partial.unlink(missing_ok=True)
            time.sleep(5)
            continue
        partial.replace(destination)
        query_path.unlink(missing_ok=True)
        return payload
    query_path.unlink(missing_ok=True)
    raise RuntimeError("; ".join(errors) or "Overpass request failed")


def fetch_query(query: str, cache_path: Path, refresh: bool = False) -> dict:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    payload = _post(query, cache_path)
    time.sleep(2)
    return payload


EGYPT_GOVERNORATES = """
[out:json][timeout:90];
rel["boundary"="administrative"]["admin_level"="4"]["ISO3166-2"~"^EG-"];
out tags bb;
"""


def food_shop_query(relation_id: int) -> str:
    area_id = 3_600_000_000 + int(relation_id)
    return (
        "[out:json][timeout:120];\n"
        f"area({area_id})->.searchArea;\n"
        "(\n"
        '  nwr["shop"="bakery"](area.searchArea);\n'
        '  nwr["shop"="pastry"](area.searchArea);\n'
        '  nwr["shop"="confectionery"](area.searchArea);\n'
        '  nwr["amenity"="ice_cream"](area.searchArea);\n'
        '  nwr["amenity"="food_court"](area.searchArea);\n'
        ");\n"
        "out center;\n"
    )


def governorate_query(relation_id: int) -> str:
    area_id = 3_600_000_000 + int(relation_id)
    return (
        "[out:json][timeout:120];\n"
        f"area({area_id})->.searchArea;\n"
        "(\n"
        '  nwr["amenity"="restaurant"](area.searchArea);\n'
        '  nwr["amenity"="cafe"](area.searchArea);\n'
        '  nwr["amenity"="fast_food"](area.searchArea);\n'
        ");\n"
        "out center;\n"
    )


def fetch_bbox(
    bbox: tuple[float, float, float, float],
    cache_path: Path,
    refresh: bool = False,
    depth: int = 0,
) -> list[dict]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached.get("elements", [])

    try:
        payload = _post(query_for(bbox), cache_path)
        time.sleep(2)
        return payload.get("elements", [])
    except RuntimeError as exc:
        if depth >= 2:
            print(f"  skipped box {bbox}: {exc}")
            return []
        print(f"  splitting {bbox} after: {exc}")
        elements: list[dict] = []
        seen: set[tuple[str, int]] = set()
        for index, child in enumerate(_quadrants(bbox)):
            child_cache = cache_path.with_name(f"{cache_path.stem}-q{depth}{index}.json")
            for element in fetch_bbox(child, child_cache, refresh=refresh, depth=depth + 1):
                identity = (element.get("type"), element.get("id"))
                if identity in seen:
                    continue
                seen.add(identity)
                elements.append(element)
        cache_path.write_text(
            json.dumps({"elements": elements}, ensure_ascii=False),
            encoding="utf-8",
        )
        return elements
