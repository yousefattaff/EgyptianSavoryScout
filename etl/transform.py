"""Map an OpenStreetMap element onto a Savory Scout restaurant record."""

from __future__ import annotations

import re

from etl.cities import SEARCH_BOXES

# Area aliases the ranker already understands, plus the Arabic names OSM uses.
# Value is (canonical city, English area label).
AREA_TO_CITY: dict[str, tuple[str, str]] = {
    "dokki": ("Giza", "Dokki"),
    "الدقي": ("Giza", "Dokki"),
    "mohandessin": ("Giza", "Mohandessin"),
    "mohandiseen": ("Giza", "Mohandessin"),
    "المهندسين": ("Giza", "Mohandessin"),
    "haram": ("Giza", "Haram"),
    "al haram": ("Giza", "Haram"),
    "el haram": ("Giza", "Haram"),
    "الهرم": ("Giza", "Haram"),
    "sheikh zayed": ("Giza", "Sheikh Zayed"),
    "el sheikh zayed": ("Giza", "Sheikh Zayed"),
    "الشيخ زايد": ("Giza", "Sheikh Zayed"),
    "6th of october": ("Giza", "6th of October"),
    "6 october": ("Giza", "6th of October"),
    "october city": ("Giza", "6th of October"),
    "sixth of october": ("Giza", "6th of October"),
    "faisal": ("Giza", "Faisal"),
    "فيصل": ("Giza", "Faisal"),
    "agouza": ("Giza", "Agouza"),
    "العجوزة": ("Giza", "Agouza"),
    "imbaba": ("Giza", "Imbaba"),
    "إمبابة": ("Giza", "Imbaba"),
    "zamalek": ("Cairo", "Zamalek"),
    "الزمالك": ("Cairo", "Zamalek"),
    "downtown": ("Cairo", "Downtown"),
    "wust el balad": ("Cairo", "Downtown"),
    "وسط البلد": ("Cairo", "Downtown"),
    "garden city": ("Cairo", "Garden City"),
    "جاردن سيتي": ("Cairo", "Garden City"),
    "maadi": ("Cairo", "Maadi"),
    "المعادي": ("Cairo", "Maadi"),
    "heliopolis": ("Cairo", "Heliopolis"),
    "masr el gedida": ("Cairo", "Heliopolis"),
    "مصر الجديدة": ("Cairo", "Heliopolis"),
    "nasr city": ("Cairo", "Nasr City"),
    "مدينة نصر": ("Cairo", "Nasr City"),
    "new cairo": ("Cairo", "New Cairo"),
    "التجمع": ("Cairo", "New Cairo"),
    "rehab": ("Cairo", "Rehab"),
    "الرحاب": ("Cairo", "Rehab"),
    "madinaty": ("Cairo", "Madinaty"),
    "مدينتي": ("Cairo", "Madinaty"),
    "mokattam": ("Cairo", "Mokattam"),
    "المقطم": ("Cairo", "Mokattam"),
    "shubra": ("Cairo", "Shubra"),
    "شبرا": ("Cairo", "Shubra"),
    "gleem": ("Alexandria", "Gleem"),
    "جليم": ("Alexandria", "Gleem"),
    "stanley": ("Alexandria", "Stanley"),
    "ستانلي": ("Alexandria", "Stanley"),
    "sidi gaber": ("Alexandria", "Sidi Gaber"),
    "سيدي جابر": ("Alexandria", "Sidi Gaber"),
    "smouha": ("Alexandria", "Smouha"),
    "سموحة": ("Alexandria", "Smouha"),
    "montaza": ("Alexandria", "Montaza"),
    "المنتزه": ("Alexandria", "Montaza"),
    "miami": ("Alexandria", "Miami"),
    "san stefano": ("Alexandria", "San Stefano"),
    "louran": ("Alexandria", "Louran"),
    "hurghada": ("Hurghada", "Hurghada"),
    "الغردقة": ("Hurghada", "Hurghada"),
    "el gouna": ("Hurghada", "El Gouna"),
    "gouna": ("Hurghada", "El Gouna"),
    "الجونة": ("Hurghada", "El Gouna"),
    "sahl hasheesh": ("Hurghada", "Sahl Hasheesh"),
    "سهل حشيش": ("Hurghada", "Sahl Hasheesh"),
    "naama bay": ("Sharm El Sheikh", "Naama Bay"),
    "sharks bay": ("Sharm El Sheikh", "Sharks Bay"),
    "nabq": ("Sharm El Sheikh", "Nabq"),
    "hadaba": ("Sharm El Sheikh", "Hadaba"),
    "old market": ("Sharm El Sheikh", "Old Market"),
}

CITY_NAMES: dict[str, str] = {
    "cairo": "Cairo",
    "القاهرة": "Cairo",
    "القاهره": "Cairo",
    "alexandria": "Alexandria",
    "الاسكندرية": "Alexandria",
    "الإسكندرية": "Alexandria",
    "giza": "Giza",
    "الجيزة": "Giza",
    "الجيزه": "Giza",
    "hurghada": "Hurghada",
    "الغردقة": "Hurghada",
    "sharm el sheikh": "Sharm El Sheikh",
    "شرم الشيخ": "Sharm El Sheikh",
    "luxor": "Luxor",
    "الأقصر": "Luxor",
    "الاقصر": "Luxor",
    "aswan": "Aswan",
    "أسوان": "Aswan",
    "اسوان": "Aswan",
    "dahab": "Dahab",
    "دهب": "Dahab",
    "marsa alam": "Marsa Alam",
    "مرسى علم": "Marsa Alam",
    "port said": "Port Said",
    "بورسعيد": "Port Said",
    "ismailia": "Ismailia",
    "الإسماعيلية": "Ismailia",
    "suez": "Suez",
    "السويس": "Suez",
    "mansoura": "Mansoura",
    "المنصورة": "Mansoura",
    "tanta": "Tanta",
    "طنطا": "Tanta",
    "fayoum": "Fayoum",
    "faiyum": "Fayoum",
    "الفيوم": "Fayoum",
    "asyut": "Asyut",
    "assiut": "Asyut",
    "أسيوط": "Asyut",
    "sohag": "Sohag",
    "سوهاج": "Sohag",
    "qena": "Qena",
    "قنا": "Qena",
    "damietta": "Damietta",
    "دمياط": "Damietta",
    "marsa matruh": "Marsa Matruh",
    "mersa matruh": "Marsa Matruh",
    "مرسى مطروح": "Marsa Matruh",
    "minya": "Minya",
    "el minya": "Minya",
    "المنيا": "Minya",
    "beni suef": "Beni Suef",
    "بني سويف": "Beni Suef",
    "zagazig": "Zagazig",
    "الزقازيق": "Zagazig",
    "banha": "Banha",
    "benha": "Banha",
    "بنها": "Banha",
    "damanhur": "Damanhur",
    "دمنهور": "Damanhur",
    "kafr el sheikh": "Kafr El Sheikh",
    "kafr el-sheikh": "Kafr El Sheikh",
    "كفر الشيخ": "Kafr El Sheikh",
    "shibin el kom": "Shibin El Kom",
    "shebin el kom": "Shibin El Kom",
    "شبين الكوم": "Shibin El Kom",
    "arish": "Arish",
    "el arish": "Arish",
    "العريش": "Arish",
    "safaga": "Safaga",
    "سفاجا": "Safaga",
    "siwa": "Siwa",
    "سيوة": "Siwa",
    "edfu": "Edfu",
    "إدفو": "Edfu",
    "kom ombo": "Kom Ombo",
    "كوم أمبو": "Kom Ombo",
    "esna": "Esna",
    "nuweiba": "Nuweiba",
    "taba": "Taba",
    "el tor": "El Tor",
    "ain sokhna": "Ain Sokhna",
    "ain sukhna": "Ain Sokhna",
    "10th of ramadan": "10th of Ramadan",
    "obour": "Obour",
}

# Spellings OpenStreetMap uses for a governorate, mapped to the name people search.
CITY_CANON = {
    "aj jiza": "Giza",
    "giza governorate": "Giza",
    "جيزه": "Giza",
    "lake": "Beheira",
    "al ismailiya": "Ismailia",
    "الأسماعلية": "Ismailia",
    "gharbiyya governorate": "Gharbia",
    "bani sweif": "Beni Suef",
    "suhaj": "Sohag",
    "al qalyubiya": "Qalyubia",
    "dakahlia governorate": "Dakahlia",
    "al sharqia governorate": "Sharqia",
    "monufia governorate": "Monufia",
    "sharm al sheikh": "Sharm El Sheikh",
    "hurgada": "Hurghada",
    "portsaid": "Port Said",
    "الأسكندرية": "Alexandria",
    "الاسكدنرية": "Alexandria",
    "اسكندرية": "Alexandria",
}

PRESERVE_CITIES = set(CITY_NAMES.values()) | {city for city, _area in AREA_TO_CITY.values()}
ADMIN_LABELS = {
    "red sea",
    "south sinai",
    "north sinai",
    "matrouh",
    "new valley",
    "beheira",
    "gharbia",
    "sharqia",
    "dakahlia",
    "qalyubia",
    "monufia",
    "fayoum",
    "lake",
    "aj jiza",
    "gharbiyya governorate",
    "al sharqia governorate",
    "dakahlia governorate",
    "monufia governorate",
    "al qalyubiya",
    "al ismailiya",
    "bani sweif",
    "suhaj",
}

CUISINE_LABELS: dict[str, str] = {
    "egyptian": "Egyptian Cuisine",
    "koshary": "Koshary",
    "koshari": "Koshary",
    "seafood": "Seafood",
    "fish": "Seafood",
    "grill": "Grill",
    "bbq": "Grill",
    "barbecue": "Grill",
    "burger": "Burgers",
    "burgers": "Burgers",
    "shawarma": "Shawarma",
    "kebab": "Grill",
    "kofta": "Grill",
    "pizza": "Pizza",
    "italian": "Italian",
    "pasta": "Italian",
    "indian": "Indian",
    "lebanese": "Lebanese",
    "syrian": "Levantine",
    "chinese": "Asian Cuisine",
    "japanese": "Asian Cuisine",
    "sushi": "Asian Cuisine",
    "asian": "Asian Cuisine",
    "thai": "Asian Cuisine",
    "noodle": "Asian Cuisine",
    "ramen": "Asian Cuisine",
    "mediterranean": "Mediterranean",
    "greek": "Mediterranean",
    "coffee_shop": "Cafe",
    "coffee": "Cafe",
    "cafe": "Cafe",
    "sandwich": "Sandwiches",
    "fried_chicken": "Fried Chicken",
    "chicken": "Fried Chicken",
    "american": "American",
    "mexican": "Mexican",
    "french": "French",
    "steak": "Steakhouse",
    "steak_house": "Steakhouse",
    "breakfast": "Breakfast",
    "dessert": "Dessert",
    "ice_cream": "Ice Cream",
    "falafel": "Egyptian Street Food",
    "ful": "Egyptian Street Food",
    "street_food": "Egyptian Street Food",
    "regional": "Egyptian Cuisine",
    "international": "International",
    "turkish": "Turkish",
    "vegetarian": "Vegetarian",
    "vegan": "Vegan",
    "bakery": "Bakery",
    "pastry": "Bakery",
    "donut": "Dessert",
    "donut_shop": "Dessert",
    "bagel": "Bakery",
    "bagel_shop": "Bakery",
    "gelato": "Ice Cream",
    "gelato_shop": "Ice Cream",
    "bubble_tea": "Cafe",
    "bubble_tea_shop": "Cafe",
    "sandwich_shop": "Sandwiches",
    "food_and_drink": "Restaurant",
    "food_court": "Food Court",
    "middle_eastern": "Middle Eastern",
    "arab": "Middle Eastern",
    "arabic": "Middle Eastern",
}

AMENITY_LABELS = {
    "restaurant": "Restaurant",
    "cafe": "Cafe",
    "fast_food": "Fast Food",
    "ice_cream": "Ice Cream",
    "food_court": "Food Court",
}
SHOP_CUISINE = {
    "bakery": "bakery",
    "pastry": "bakery",
    "confectionery": "dessert",
}

# Food words that appear in the venue's own name. Used only to add a label
# the mapper did not put in the cuisine tag.
NAME_FOOD_WORDS = (
    ("koshary", "Koshary"),
    ("koshari", "Koshary"),
    ("seafood", "Seafood"),
    ("shawarma", "Shawarma"),
    ("falafel", "Egyptian Street Food"),
    ("taameya", "Egyptian Street Food"),
    ("ta'ameya", "Egyptian Street Food"),
    ("pizza", "Pizza"),
    ("burger", "Burgers"),
    ("sushi", "Asian Cuisine"),
    ("kebab", "Grill"),
    ("kofta", "Grill"),
    ("grill", "Grill"),
)

GENERIC_NAMES = {
    "restaurant",
    "cafe",
    "café",
    "coffee",
    "fast food",
    "food",
    "unnamed",
    "unknown",
    "yes",
    "none",
}

ADDRESS_KEYS = (
    "addr:suburb",
    "addr:neighbourhood",
    "addr:quarter",
    "addr:district",
    "addr:city",
    "addr:street",
)


def _clean(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "")).strip()


def _fold(value: str) -> str:
    return (
        value.replace("ى", "ي")
        .replace("ة", "ه")
        .replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
    )


def normalize_name(value: str) -> str:
    text = value.casefold().strip()
    text = text.replace("’", "'").replace("`", "'")
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _match_alias(blob: str) -> tuple[str, str] | None:
    lowered = blob.casefold()
    best: tuple[str, str] | None = None
    best_len = 0
    for alias, mapped in AREA_TO_CITY.items():
        if re.search(r"[\u0600-\u06FF]", alias):
            found = _fold(alias) in _fold(blob)
        else:
            found = re.search(rf"\b{re.escape(alias)}\b", lowered) is not None
        if found and len(alias) > best_len:
            best = mapped
            best_len = len(alias)
    return best


_FOLDED_CITIES = {_fold(key.casefold()): label for key, label in CITY_NAMES.items()}


def _city_from_tag(value: str) -> str | None:
    cleaned = _clean(value)
    if not cleaned:
        return None
    return _FOLDED_CITIES.get(_fold(cleaned.casefold()))


def cuisine_label(raw: str | None, amenity: str | None) -> str:
    tokens = [token.strip() for token in re.split(r"[;,|]", raw or "") if token.strip()]
    labels: list[str] = []
    for token in tokens:
        key = token.casefold().replace(" ", "_").replace("-", "_")
        if key in {"yes", "no", "mixed"}:
            continue
        label = CUISINE_LABELS.get(key)
        if label is None:
            label = token.replace("_", " ").replace("-", " ").strip().title()
        if label and label not in labels:
            labels.append(label)
    if labels:
        return ", ".join(labels)
    return AMENITY_LABELS.get(amenity or "", "Restaurant")


def with_name_cuisine(name: str, cuisine: str) -> str:
    labels = [label.strip() for label in cuisine.split(",") if label.strip()]
    lowered = name.casefold()
    for needle, label in NAME_FOOD_WORDS:
        if needle in lowered and label not in labels:
            labels.append(label)
    if len(labels) > 1:
        labels = [label for label in labels if label != "Restaurant"]
    return ", ".join(labels)


def classify_place(
    tags: dict,
    search_city: str,
    default_area: str | None,
) -> tuple[str, str]:
    address_bits = [_clean(tags.get(key)) for key in ADDRESS_KEYS]
    blob = " ".join(bit for bit in address_bits if bit)
    area_match = _match_alias(blob)
    if area_match:
        city, area = area_match
        if area.casefold() == city.casefold():
            area = ""
        return city, area

    raw_city = _clean(tags.get("addr:city"))
    tagged_city = _city_from_tag(raw_city)
    city = tagged_city or raw_city or search_city
    suburb = _clean(
        tags.get("addr:suburb")
        or tags.get("addr:neighbourhood")
        or tags.get("addr:quarter")
        or tags.get("addr:district")
        or ""
    )
    if suburb and suburb.casefold() != city.casefold() and _city_from_tag(suburb) != city:
        return city, suburb
    return city, default_area or ""


def _city_from_point(latitude: float, longitude: float) -> tuple[str, str | None] | None:
    matches = [
        box
        for box in SEARCH_BOXES
        if box.south <= latitude <= box.north and box.west <= longitude <= box.east
    ]
    if not matches:
        return None
    matches.sort(key=lambda box: (box.north - box.south) * (box.east - box.west))
    winner = matches[0]
    return winner.city, winner.default_area


def place_from_coordinates(
    city: str, area: str, latitude: float, longitude: float
) -> tuple[str, str]:
    canonical = CITY_CANON.get(city.casefold(), city)
    if canonical in PRESERVE_CITIES:
        city = canonical
    else:
        located = _city_from_point(latitude, longitude)
        if located:
            box_city, box_area = located
            if (
                not area
                and city
                and len(city) <= 40
                and city.casefold() not in ADMIN_LABELS
                and city.casefold() not in CITY_CANON
                and city.casefold() not in {box_city.casefold(), (box_area or "").casefold()}
            ):
                area = city
            city = box_city
            if not area and box_area:
                area = box_area
        else:
            city = canonical
    if area.casefold() == city.casefold():
        area = ""
    return city, area


def _coordinates(element: dict) -> tuple[float, float] | None:
    lat = element.get("lat")
    lon = element.get("lon")
    if lat is None or lon is None:
        center = element.get("center") or {}
        lat = center.get("lat")
        lon = center.get("lon")
    if lat is None or lon is None:
        return None
    return float(lat), float(lon)


def transform_element(
    element: dict,
    search_city: str,
    default_area: str | None = None,
) -> dict | None:
    tags = dict(element.get("tags") or {})
    if tags.get("amenity") not in AMENITY_LABELS:
        shop_cuisine = SHOP_CUISINE.get(tags.get("shop", ""))
        if shop_cuisine:
            tags["amenity"] = "cafe"
            tags["cuisine"] = tags.get("cuisine") or shop_cuisine
        else:
            return None

    english = _clean(tags.get("name:en"))
    local = _clean(tags.get("name"))
    arabic = _clean(tags.get("name:ar"))
    name = english or local or arabic
    if not name or normalize_name(name) in GENERIC_NAMES or len(name) < 2:
        return None

    coords = _coordinates(element)
    if coords is None:
        return None
    latitude, longitude = coords

    city, area = classify_place(tags, search_city, default_area)
    city, area = place_from_coordinates(city, area, latitude, longitude)
    location = f"{area}, {city}" if area else city
    cuisine = with_name_cuisine(name, cuisine_label(tags.get("cuisine"), tags.get("amenity")))
    street = _clean(tags.get("addr:street"))
    hours = _clean(tags.get("opening_hours"))[:180]

    sentences = [f"{name} — {cuisine} in {location}."]
    arabic_name = arabic or (local if english and local and local != english else "")
    if arabic_name and arabic_name != name:
        sentences.append(f"Arabic name: {arabic_name}.")
    if street:
        sentences.append(f"Street: {street}.")
    if hours:
        sentences.append(f"Hours: {hours}.")
    raw_cuisine = _clean(tags.get("cuisine"))
    if raw_cuisine and raw_cuisine.casefold() not in cuisine.casefold():
        sentences.append(f"Cuisine tags: {raw_cuisine}.")

    record = {
        "name": name,
        "cuisine": cuisine,
        "city": city,
        "area": area,
        "location": location,
        "longitude": round(longitude, 6),
        "latitude": round(latitude, 6),
        "description": " ".join(sentences),
        "source": "openstreetmap",
        "osm_type": element.get("type"),
        "osm_id": element.get("id"),
    }
    return record
