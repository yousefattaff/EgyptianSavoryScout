"""Pull Egyptian restaurants from the public Overture Maps places release.

The release combines mapped places from several open sources, including
places that are not in the OpenStreetMap extract. Data is used under the
licenses named on each record's source; see https://docs.overturemaps.org.
"""

from __future__ import annotations

from pathlib import Path

from etl.transform import (
    GENERIC_NAMES,
    classify_place,
    cuisine_label,
    normalize_name,
    place_from_coordinates,
    with_name_cuisine,
)

RELEASE = "2026-11-18.0"
PLACES_PATH = f"s3://overturemaps-us-west-2/release/{RELEASE}/theme=places/type=place/*"
RAW_PATH = Path("data/raw/overture/egypt_food.parquet")
EXTRA_PATH = Path("data/raw/overture/egypt_food_extra.parquet")

FOOD_FILTER = """
(
  basic_category IN ('restaurant', 'cafe', 'bakery', 'food_and_drink', 'casual_eatery', 'food_court')
  OR taxonomy.primary IN (
    'sandwich_shop', 'donut_shop', 'bagel_shop', 'gelato_shop', 'bubble_tea_shop',
    'food_court', 'food_and_drink', 'pastry_shop', 'dessert_shop'
  )
  OR taxonomy.primary ILIKE '%restaurant%'
  OR taxonomy.primary ILIKE '%cafe%'
  OR taxonomy.primary ILIKE '%coffee%'
  OR taxonomy.primary ILIKE '%bakery%'
  OR taxonomy.primary ILIKE '%pizza%'
  OR taxonomy.primary ILIKE '%ice_cream%'
  OR taxonomy.primary ILIKE '%juice%'
  OR taxonomy.primary ILIKE '%food_truck%'
  OR taxonomy.primary ILIKE '%dessert%'
  OR taxonomy.primary ILIKE '%tea_room%'
  OR taxonomy.primary ILIKE '%cafeteria%'
  OR taxonomy.primary ILIKE '%diner%'
  OR taxonomy.primary ILIKE '%buffet%'
)
"""


def connect():
    import duckdb

    connection = duckdb.connect()
    connection.execute("INSTALL httpfs; LOAD httpfs;")
    connection.execute("INSTALL spatial; LOAD spatial;")
    connection.execute("SET s3_region='us-west-2';")
    return connection


def extract_extra(refresh: bool = False) -> None:
    if EXTRA_PATH.exists() and not refresh:
        print(f"Using cached extra Overture extract {EXTRA_PATH}")
        return
    if not RAW_PATH.exists():
        extract(refresh)
    EXTRA_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading food places the first Overture extract missed")
    connection = connect()
    connection.execute(
        f"""
        COPY (
          SELECT
            id,
            names.primary AS name,
            basic_category,
            taxonomy.primary AS taxonomy,
            addresses[1].locality AS locality,
            addresses[1].freeform AS address,
            addresses[1].country AS country,
            ST_Y(geometry) AS latitude,
            ST_X(geometry) AS longitude
          FROM read_parquet('{PLACES_PATH}', hive_partitioning=1)
          WHERE bbox.xmin BETWEEN 24.7 AND 36.95
            AND bbox.ymin BETWEEN 22.0 AND 31.7
            AND names.primary IS NOT NULL
            AND (operating_status IS NULL OR operating_status <> 'permanently_closed')
            AND (addresses[1].country IS NULL OR addresses[1].country = 'EG')
            AND {FOOD_FILTER}
            AND id NOT IN (SELECT id FROM read_parquet('{RAW_PATH.as_posix()}'))
        ) TO '{EXTRA_PATH.as_posix()}' (FORMAT PARQUET);
        """
    )


def extract(refresh: bool = False) -> None:
    if RAW_PATH.exists() and not refresh:
        print(f"Using cached Overture extract {RAW_PATH}")
        return
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Egyptian food places from Overture {RELEASE}")
    connection = connect()
    connection.execute(
        f"""
        COPY (
          SELECT
            id,
            names.primary AS name,
            basic_category,
            taxonomy.primary AS taxonomy,
            addresses[1].locality AS locality,
            addresses[1].freeform AS address,
            addresses[1].country AS country,
            ST_Y(geometry) AS latitude,
            ST_X(geometry) AS longitude
          FROM read_parquet('{PLACES_PATH}', hive_partitioning=1)
          WHERE bbox.xmin BETWEEN 24.7 AND 36.95
            AND bbox.ymin BETWEEN 22.0 AND 31.7
            AND names.primary IS NOT NULL
            AND (operating_status IS NULL OR operating_status <> 'permanently_closed')
            AND (addresses[1].country IS NULL OR addresses[1].country = 'EG')
            AND {FOOD_FILTER}
        ) TO '{RAW_PATH.as_posix()}' (FORMAT PARQUET);
        """
    )


def load_rows() -> list[dict]:
    connection = connect()
    sources = [RAW_PATH.as_posix()]
    if EXTRA_PATH.exists():
        sources.append(EXTRA_PATH.as_posix())
    files = ", ".join(f"'{path}'" for path in sources)
    cursor = connection.execute(
        f"""
        SELECT id, name, basic_category, taxonomy, locality, address, country, latitude, longitude
        FROM read_parquet([{files}])
        """
    )
    columns = [item[0] for item in cursor.description]
    return [dict(zip(columns, row, strict=False)) for row in cursor.fetchall()]


def record_from_overture(row: dict) -> dict | None:
    name = str(row.get("name") or "").strip()
    if not name or normalize_name(name) in GENERIC_NAMES or len(name) < 2:
        return None
    try:
        latitude = float(row["latitude"])
        longitude = float(row["longitude"])
    except (TypeError, ValueError, KeyError):
        return None
    if not (22.0 <= latitude <= 31.7 and 24.7 <= longitude <= 36.95):
        return None

    locality = str(row.get("locality") or "").strip()
    taxonomy = str(row.get("taxonomy") or "").strip()
    if taxonomy.endswith("_restaurant"):
        taxonomy = taxonomy[: -len("_restaurant")]
    basic = str(row.get("basic_category") or "").strip()
    amenity = (
        "cafe" if basic == "cafe" or "cafe" in taxonomy or "coffee" in taxonomy else "restaurant"
    )
    tags = {
        "amenity": amenity,
        "name": name,
        "addr:city": locality,
        "addr:suburb": locality,
        "cuisine": taxonomy,
    }
    city, area = classify_place(tags, "Egypt", None)
    city, area = place_from_coordinates(city, area, latitude, longitude)
    if city in {"Egypt", ""}:
        city = locality or "Egypt"
    location = f"{area}, {city}" if area else city
    cuisine = with_name_cuisine(name, cuisine_label(taxonomy, amenity))
    address = str(row.get("address") or "").strip()
    description = f"{name} — {cuisine} in {location}."
    if address and address.casefold() not in description.casefold():
        description += f" Address: {address}."
    return {
        "name": name,
        "cuisine": cuisine,
        "city": city,
        "area": area,
        "location": location,
        "longitude": round(longitude, 6),
        "latitude": round(latitude, 6),
        "description": description,
        "source": "overture",
        "overture_id": row.get("id"),
    }


def collect(refresh: bool = False) -> list[dict]:
    extract(refresh)
    extract_extra(refresh)
    records = []
    seen: set[str] = set()
    for row in load_rows():
        record = record_from_overture(row)
        if record is None:
            continue
        overture_id = str(record.get("overture_id") or "")
        if overture_id and overture_id in seen:
            continue
        if overture_id:
            seen.add(overture_id)
        records.append(record)
    print(f"Overture named food venues: {len(records)}")
    return records
