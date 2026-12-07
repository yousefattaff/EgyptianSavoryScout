"""Merge real venues into the existing restaurant list.

A real OpenStreetMap group replaces synthetic rows that share the same
normalized name and city. Untouched rows stay as they are.
"""

from __future__ import annotations

from etl.transform import normalize_name


def _key(record: dict) -> tuple[str, str]:
    return (normalize_name(record.get("name", "")), (record.get("city") or "").casefold())


def dedupe_incoming(records: list[dict]) -> list[dict]:
    kept: list[dict] = []
    seen_osm: set[tuple[str, int]] = set()
    seen_place: set[tuple[str, str, int, int]] = set()
    for record in records:
        osm_identity = (record.get("osm_type"), record.get("osm_id"))
        if osm_identity[1] is not None:
            if osm_identity in seen_osm:
                continue
            seen_osm.add(osm_identity)
        place = (
            *_key(record),
            round(float(record.get("latitude", 0)) * 500),
            round(float(record.get("longitude", 0)) * 500),
        )
        if place in seen_place:
            continue
        seen_place.add(place)
        kept.append(record)
    return kept


def _place_cell(record: dict) -> tuple[str, int, int] | None:
    try:
        latitude = float(record.get("latitude"))
        longitude = float(record.get("longitude"))
    except (TypeError, ValueError):
        return None
    return (normalize_name(record.get("name", "")), round(latitude * 500), round(longitude * 500))


def _next_id(existing: list[dict]) -> int:
    next_id = 1
    for record in existing:
        try:
            next_id = max(next_id, int(record.get("id", 0)) + 1)
        except (TypeError, ValueError):
            continue
    return next_id


def append_missing(existing: list[dict], incoming: list[dict]) -> tuple[list[dict], dict]:
    """Add venues that are not already stored at the same name and location."""
    incoming = dedupe_incoming(incoming)
    occupied = {cell for record in existing if (cell := _place_cell(record)) is not None}
    seen_ids = {record.get("overture_id") for record in existing if record.get("overture_id")}
    next_id = _next_id(existing)
    added = []
    skipped = 0
    for record in incoming:
        overture_id = record.get("overture_id")
        cell = _place_cell(record)
        if (overture_id and overture_id in seen_ids) or (cell is not None and cell in occupied):
            skipped += 1
            continue
        if cell is not None:
            occupied.add(cell)
        if overture_id:
            seen_ids.add(overture_id)
        added.append({**record, "id": next_id})
        next_id += 1
    merged = existing + added
    merged.sort(key=lambda record: int(record.get("id", 0)))
    report = {
        "existing": len(existing),
        "incoming": len(incoming),
        "replaced": 0,
        "skipped": skipped,
        "added": len(added),
        "total": len(merged),
    }
    return merged, report


def merge_records(existing: list[dict], incoming: list[dict]) -> tuple[list[dict], dict]:
    incoming = dedupe_incoming(incoming)
    incoming_keys = {_key(record) for record in incoming}
    incoming_osm = {
        (record.get("osm_type"), record.get("osm_id"))
        for record in incoming
        if record.get("osm_id") is not None
    }
    kept = [
        record
        for record in existing
        if _key(record) not in incoming_keys
        and (record.get("osm_type"), record.get("osm_id")) not in incoming_osm
    ]
    replaced = len(existing) - len(kept)

    next_id = 1
    for record in existing:
        try:
            next_id = max(next_id, int(record.get("id", 0)) + 1)
        except (TypeError, ValueError):
            continue

    added = []
    for record in incoming:
        added.append({**record, "id": next_id})
        next_id += 1

    merged = kept + added
    merged.sort(key=lambda record: int(record.get("id", 0)))
    report = {
        "existing": len(existing),
        "incoming": len(incoming),
        "replaced": replaced,
        "added": len(added),
        "total": len(merged),
    }
    return merged, report
