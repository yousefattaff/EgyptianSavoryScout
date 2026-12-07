"""ETL entry point.

    python -m etl.pipeline --country
    python -m etl.pipeline --cities Dahab Luxor
    python -m etl.pipeline --refresh
    python -m etl.pipeline --normalize-input path/to/restaurants.json

Raw Overpass responses are cached under data/raw/osm, which is gitignored.
The merged catalog is written compressed to data/restaurants/restaurants.json.gz.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from config import cfg
from etl.cities import boxes_for
from etl.merge import append_missing, merge_records
from etl.normalize import normalize_catalog
from etl.overpass import (
    EGYPT_GOVERNORATES,
    fetch_bbox,
    fetch_query,
    food_shop_query,
    governorate_query,
)
from etl.overture import collect as collect_overture
from etl.transform import transform_element

RAW_DIR = cfg.paths.data / "raw" / "osm"
GZ_CATALOG_PATH = cfg.paths.restaurants / "restaurants.json.gz"
REPORT_PATH = cfg.paths.restaurants / "etl_report.json"


def _load_existing() -> list[dict]:
    for candidate in (cfg.paths.restaurants_data, GZ_CATALOG_PATH):
        if candidate.exists():
            if candidate.suffix == ".gz":
                with gzip.open(candidate, "rt", encoding="utf-8") as fh:
                    data = json.load(fh)
            else:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else data.get("restaurants", [])
    return []


def _write_json(path: Path, records: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_gz(path: Path, records: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    temporary.write_bytes(gzip.compress(payload, compresslevel=6))
    temporary.replace(path)


GOVERNORATE_LABELS = {
    "cairo": "Cairo",
    "al qahirah": "Cairo",
    "alexandria": "Alexandria",
    "al iskandariyah": "Alexandria",
    "giza": "Giza",
    "al jizah": "Giza",
    "qalyubia": "Qalyubia",
    "sharqia": "Sharqia",
    "ash sharqiyah": "Sharqia",
    "dakahlia": "Dakahlia",
    "beheira": "Beheira",
    "al buhayrah": "Beheira",
    "kafr el-sheikh": "Kafr El Sheikh",
    "kafr el sheikh": "Kafr El Sheikh",
    "gharbia": "Gharbia",
    "monufia": "Monufia",
    "al minufiyah": "Monufia",
    "damietta": "Damietta",
    "port said": "Port Said",
    "ismailia": "Ismailia",
    "suez": "Suez",
    "north sinai": "North Sinai",
    "south sinai": "South Sinai",
    "red sea": "Red Sea",
    "new valley": "New Valley",
    "al wadi al jadid": "New Valley",
    "matruh": "Matrouh",
    "matrouh": "Matrouh",
    "faiyum": "Fayoum",
    "fayoum": "Fayoum",
    "beni suef": "Beni Suef",
    "minya": "Minya",
    "al minya": "Minya",
    "asyut": "Asyut",
    "assiut": "Asyut",
    "sohag": "Sohag",
    "qena": "Qena",
    "luxor": "Luxor",
    "aswan": "Aswan",
}


def _governorate_label(tags: dict) -> str:
    raw = (tags.get("name:en") or tags.get("name") or "Egypt").strip()
    return GOVERNORATE_LABELS.get(raw.casefold(), raw)


def _keep_elements(
    elements: list[dict],
    search_city: str,
    records: list[dict],
    seen: set[tuple[str, int]],
) -> int:
    kept = 0
    for element in elements:
        identity = (element.get("type"), element.get("id"))
        if identity in seen:
            continue
        seen.add(identity)
        record = transform_element(element, search_city)
        if record is None:
            continue
        records.append(record)
        kept += 1
    return kept


def collect_country(refresh: bool) -> list[dict]:
    relations = fetch_query(
        EGYPT_GOVERNORATES, RAW_DIR / "egypt-governorates.json", refresh=refresh
    )
    records: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for relation in relations.get("elements", []):
        if relation.get("type") != "relation":
            continue
        label = _governorate_label(relation.get("tags") or {})
        slug = re.sub(r"[^a-z0-9]+", "-", label.casefold()).strip("-")
        cache = RAW_DIR / f"gov-{slug}-{relation.get('id')}.json"
        print(f"Fetching governorate {label}")
        try:
            payload = fetch_query(governorate_query(relation["id"]), cache, refresh=refresh)
            elements = payload.get("elements", [])
        except RuntimeError as exc:
            print(f"  area query failed, using the governorate box: {exc}")
            bounds = relation.get("bounds") or {}
            try:
                bbox = (
                    float(bounds["minlat"]),
                    float(bounds["minlon"]),
                    float(bounds["maxlat"]),
                    float(bounds["maxlon"]),
                )
            except (KeyError, TypeError, ValueError):
                print(f"  skipped {label}")
                continue
            elements = fetch_bbox(bbox, cache.with_name(f"{cache.stem}-bbox.json"), refresh=refresh)
        kept = _keep_elements(elements, label, records, seen)
        print(f"  {len(elements)} map objects, {kept} new named venues")
    return records


def collect_food_shops(refresh: bool = False) -> list[dict]:
    relations = fetch_query(EGYPT_GOVERNORATES, RAW_DIR / "egypt-governorates.json", refresh=False)
    records: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for relation in relations.get("elements", []):
        if relation.get("type") != "relation":
            continue
        label = _governorate_label(relation.get("tags") or {})
        slug = re.sub(r"[^a-z0-9]+", "-", label.casefold()).strip("-")
        cache = RAW_DIR / f"gov-shops-{slug}-{relation.get('id')}.json"
        print(f"Fetching bakeries and sweets in {label}")
        try:
            payload = fetch_query(food_shop_query(relation["id"]), cache, refresh=refresh)
        except RuntimeError as exc:
            print(f"  skipped {label}: {exc}")
            continue
        elements = payload.get("elements", [])
        kept = _keep_elements(elements, label, records, seen)
        print(f"  {len(elements)} map objects, {kept} new named venues")
    return records


def collect(city_names: list[str] | None, refresh: bool) -> list[dict]:
    records: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for box in boxes_for(city_names):
        cache = RAW_DIR / f"{box.slug}.json"
        print(f"Fetching {box.city}" + (f" / {box.default_area}" if box.default_area else ""))
        elements = fetch_bbox(box.bbox, cache, refresh=refresh)
        kept = 0
        for element in elements:
            identity = (element.get("type"), element.get("id"))
            if identity in seen:
                continue
            seen.add(identity)
            record = transform_element(element, box.city, box.default_area)
            if record is None:
                continue
            records.append(record)
            kept += 1
        print(f"  {len(elements)} map objects, {kept} named venues")
    return records


def normalize_existing_file(
    input_path: Path,
    *,
    write_json: bool = False,
) -> dict:
    """Clean an existing restaurants.json/.json.gz catalog offline without hitting APIs."""
    if input_path.suffix == ".gz":
        with gzip.open(input_path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = json.loads(input_path.read_text(encoding="utf-8"))
    records = data if isinstance(data, list) else data.get("restaurants", [])
    cleaned, norm_stats = normalize_catalog(records)
    _write_gz(GZ_CATALOG_PATH, cleaned)
    if write_json:
        _write_json(cfg.paths.restaurants_data, cleaned)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "OpenStreetMap plus Overture Maps places (canonicalized)",
        "license": "ODbL for OpenStreetMap; Overture places under their source licenses",
        "total": len(cleaned),
        **norm_stats,
        "cities": dict(Counter(record["city"] for record in cleaned if record.get("city"))),
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Normalized {report['total']} venues: "
        f"{report['raw_unique_cities']} raw city strings -> {report['clean_unique_cities']} clean cities "
        f"({report['normalized_rows']} rows updated). Wrote {GZ_CATALOG_PATH}."
    )
    return report


def run(
    city_names: list[str] | None,
    refresh: bool,
    country: bool = False,
    overture: bool = False,
    more: bool = False,
    write_json: bool = False,
) -> dict:
    if overture or more:
        incoming = collect_overture(refresh)
        if more:
            incoming.extend(collect_food_shops(refresh))
        existing = _load_existing()
        merged, report = append_missing(existing, incoming)
        source_note = "OpenStreetMap plus Overture Maps places"
        license_note = "ODbL for OpenStreetMap; Overture places under their source licenses"
    else:
        incoming = collect_country(refresh) if country else collect(city_names, refresh)
        existing = _load_existing()
        merged, report = merge_records(existing, incoming)
        source_note = "OpenStreetMap via Overpass API"
        license_note = "ODbL — © OpenStreetMap contributors"

    cleaned, norm_stats = normalize_catalog(merged)
    _write_gz(GZ_CATALOG_PATH, cleaned)
    if write_json:
        _write_json(cfg.paths.restaurants_data, cleaned)

    report.update(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source": source_note,
            "license": license_note,
            **norm_stats,
            "cities": dict(Counter(record["city"] for record in cleaned if record.get("city"))),
            "real_only": sum(1 for record in cleaned if record.get("source")),
        }
    )
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Merged {report['added']} real venues, replaced {report['replaced']} "
        f"overlapping rows, total {report['total']} ({report['clean_unique_cities']} clean cities)."
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load and normalize real Egyptian restaurants from OpenStreetMap & Overture."
    )
    parser.add_argument(
        "--cities", nargs="*", help="Canonical city names to fetch. Defaults to every search box."
    )
    parser.add_argument("--country", action="store_true", help="Fetch every governorate in Egypt.")
    parser.add_argument(
        "--overture",
        action="store_true",
        help="Add restaurants from the Overture Maps places release.",
    )
    parser.add_argument(
        "--more",
        action="store_true",
        help="Add Overture places the first pull missed, plus mapped bakeries and sweet shops.",
    )
    parser.add_argument("--refresh", action="store_true", help="Ignore cached Overpass responses.")
    parser.add_argument(
        "--write-json", action="store_true", help="Also write uncompressed restaurants.json."
    )
    parser.add_argument(
        "--normalize-input",
        type=Path,
        help="Normalize an existing local restaurants.json/.json.gz file into restaurants.json.gz.",
    )
    args = parser.parse_args()
    if args.normalize_input:
        normalize_existing_file(args.normalize_input, write_json=args.write_json)
        return
    run(
        args.cities or None,
        args.refresh,
        country=args.country,
        overture=args.overture,
        more=args.more,
        write_json=args.write_json,
    )


if __name__ == "__main__":
    main()
