"""src/ml_ranker.py - ML model for ranking Egyptian restaurants by user preferences.

Scales to 42,963+ nationwide venues with O(1) pre-indexed city slicing,
bilingual (English, Arabic, Franco-Arab) query normalization, and honest rating-free scoring.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from loguru import logger
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import cfg, load_restaurant_catalog

# Original v1 aliases preserved for evaluation baselines.
LEGACY_CITY_ALIASES: dict[str, list[str]] = {
    "cairo": ["cairo", "wust el balad", "downtown"],
    "alexandria": ["alexandria", "alex"],
    "giza": ["giza", "6th of october", "sheikh zayed", "haram", "dokki", "mohandessin"],
    "hurghada": ["hurghada", "el gouna", "sahl hasheesh"],
    "sharm el sheikh": [
        "sharm el sheikh",
        "sharm",
        "naama bay",
        "sharks bay",
        "nabq",
        "hadaba",
        "old market",
    ],
    "luxor": ["luxor"],
    "aswan": ["aswan"],
    "dahab": ["dahab"],
    "marsa alam": ["marsa alam"],
}

# Bilingual Egyptian city and neighborhood aliases covering all 25 core areas + nationwide cities.
CITY_ALIASES: dict[str, list[str]] = {
    "cairo": [
        "cairo",
        "القاهرة",
        "القاهره",
        "downtown",
        "wust el balad",
        "وسط البلد",
        "heliopolis",
        "masr el gedida",
        "مصر الجديدة",
        "maadi",
        "المعادي",
        "nasr city",
        "مدينة نصر",
        "zamalek",
        "الزمالك",
        "new cairo",
        "القاهرة الجديدة",
        "tagamoa",
        "التجمع",
        "fifth settlement",
        "garden city",
        "جاردن سيتي",
        "rehab",
        "الرحاب",
        "madinaty",
        "مدينتي",
        "mokattam",
        "المقطم",
        "shubra",
        "شبرا",
        "helwan",
        "حلوان",
    ],
    "alexandria": [
        "alexandria",
        "alex",
        "الإسكندرية",
        "الاسكندرية",
        "gleem",
        "جليم",
        "montaza",
        "المنتزه",
        "sidi gaber",
        "سيدي جابر",
        "smouha",
        "سموحة",
        "stanley",
        "ستانلي",
        "san stefano",
        "miami",
        "louran",
    ],
    "giza": [
        "giza",
        "الجيزة",
        "6th of october",
        "6 october",
        "october",
        "السادس من اكتوبر",
        "sheikh zayed",
        "الشيخ زايد",
        "haram",
        "الهرم",
        "dokki",
        "الدقي",
        "mohandessin",
        "المهندسين",
        "agouza",
        "العجوزة",
        "faisal",
        "فيصل",
    ],
    "hurghada": [
        "hurghada",
        "الغردقة",
        "dahar",
        "el gouna",
        "gouna",
        "الجونة",
        "makadi bay",
        "sahl hasheesh",
        "سهل حشيش",
        "sheraton road",
    ],
    "sharm el sheikh": [
        "sharm el sheikh",
        "sharm el-sheikh",
        "sharm",
        "شرم الشيخ",
        "naama bay",
        "sharks bay",
        "nabq",
        "hadaba",
        "old market",
    ],
    "luxor": ["luxor", "الأقصر", "الاقصر"],
    "aswan": ["aswan", "أسوان", "اسوان"],
    "dahab": ["dahab", "دهب"],
    "marsa alam": ["marsa alam", "مرسى علم"],
    "port said": ["port said", "بورسعيد"],
    "ismailia": ["ismailia", "الإسماعيلية", "الاسماعيلية"],
    "suez": ["suez", "السويس"],
    "mansoura": ["mansoura", "el mansoura", "المنصورة"],
    "tanta": ["tanta", "طنطا"],
    "damietta": ["damietta", "دمياط"],
    "fayoum": ["fayoum", "faiyum", "el fayoum", "الفيوم"],
    "asyut": ["asyut", "assiut", "assuit", "أسيوط", "اسيوط"],
    "sohag": ["sohag", "سوهاج"],
    "qena": ["qena", "قنا"],
    "zagazig": ["zagazig", "الزقازيق"],
    "banha": ["banha", "benha", "بنها"],
    "damanhur": ["damanhur", "damanhour", "دمنهور"],
    "minya": ["minya", "المنيا"],
    "beni suef": ["beni suef", "بني سويف"],
    "kafr el sheikh": ["kafr el sheikh", "كفر الشيخ"],
    "el mahalla el kubra": ["el mahalla el kubra", "mahalla", "المحلة", "المحلة الكبرى"],
    "10th of ramadan": ["10th of ramadan", "العاشر من رمضان"],
    "obour": ["obour", "el obour", "العبور"],
    "el alamein": ["el alamein", "alamein", "العلمين", "مارينا", "north coast"],
    "marsa matruh": ["marsa matruh", "mersa matruh", "مرسى مطروح"],
    "ain sokhna": ["ain sokhna", "العين السخنة"],
}

# Arabic & Franco-Arab food terms expanded alongside the original query before TF-IDF scoring.
QUERY_EXPANSIONS: tuple[tuple[str, str], ...] = (
    ("koshari", "koshary"),
    ("كشري", "koshary"),
    ("wust el balad", "downtown"),
    ("طعميه", "falafel taameya egyptian street food"),
    ("فلافل", "falafel egyptian street food"),
    ("taameya", "falafel egyptian street food"),
    ("ta'ameya", "falafel egyptian street food"),
    ("foul", "ful egyptian street food"),
    ("فول", "ful egyptian street food"),
    ("سمك", "seafood fish"),
    ("سي فود", "seafood"),
    ("ماكولات بحريه", "seafood"),
    ("شاورما", "shawarma"),
    ("shawerma", "shawarma"),
    ("مشويات", "grill kebab kofta"),
    ("كباب", "grill kebab"),
    ("كفته", "grill kofta"),
    ("قهوه", "cafe coffee"),
    ("كافيه", "cafe coffee"),
    ("مخبز", "bakery"),
    ("مخبوزات", "bakery"),
    ("حلويات", "dessert bakery"),
    ("بيتزا", "pizza italian"),
    ("برجر", "burgers"),
    ("سوشي", "asian cuisine sushi"),
    ("شامي", "levantine lebanese"),
    ("سوري", "levantine lebanese"),
    ("مصري", "egyptian cuisine"),
)

CUISINE_INTENT_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("koshary", ("koshary", "koshari", "كشري")),
    ("koshari", ("koshary", "koshari", "كشري")),
    ("كشري", ("koshary", "koshari", "كشري")),
    ("seafood", ("seafood", "fish", "سمك")),
    ("fish", ("seafood", "fish", "سمك")),
    ("سمك", ("seafood", "fish", "سمك")),
    ("سي فود", ("seafood", "fish", "سمك")),
    ("ماكولات بحريه", ("seafood", "fish", "سمك")),
    ("shawarma", ("shawarma", "shawerma")),
    ("shawerma", ("shawarma", "shawerma")),
    ("شاورما", ("shawarma", "shawerma")),
    ("grill", ("grill", "kebab", "kofta", "bbq")),
    ("bbq", ("grill", "kebab", "kofta", "bbq")),
    ("kebab", ("grill", "kebab", "kofta", "bbq")),
    ("kofta", ("grill", "kebab", "kofta", "bbq")),
    ("مشويات", ("grill", "kebab", "kofta", "bbq")),
    ("كباب", ("grill", "kebab", "kofta", "bbq")),
    ("كفته", ("grill", "kebab", "kofta", "bbq")),
    ("falafel", ("falafel", "taameya", "ful", "street food")),
    ("taameya", ("falafel", "taameya", "ful", "street food")),
    ("ta'ameya", ("falafel", "taameya", "ful", "street food")),
    ("foul", ("falafel", "taameya", "ful", "street food")),
    ("street food", ("falafel", "taameya", "ful", "street food")),
    ("فول", ("falafel", "taameya", "ful", "street food")),
    ("طعميه", ("falafel", "taameya", "ful", "street food")),
    ("فلافل", ("falafel", "taameya", "ful", "street food")),
    ("egyptian", ("egyptian",)),
    ("مصري", ("egyptian",)),
    ("cafe", ("cafe", "coffee")),
    ("coffee", ("cafe", "coffee")),
    ("قهوه", ("cafe", "coffee")),
    ("كافيه", ("cafe", "coffee")),
    ("bakery", ("bakery", "pastry")),
    ("pastry", ("bakery", "pastry")),
    ("مخبز", ("bakery", "pastry")),
    ("مخبوزات", ("bakery", "pastry")),
    ("pizza", ("pizza",)),
    ("بيتزا", ("pizza",)),
    ("burgers", ("burger", "burgers")),
    ("burger", ("burger", "burgers")),
    ("برجر", ("burger", "burgers")),
    ("italian", ("italian", "pasta")),
    ("pasta", ("italian", "pasta")),
    ("asian", ("asian", "sushi", "chinese", "japanese", "thai")),
    ("sushi", ("asian", "sushi", "chinese", "japanese", "thai")),
    ("chinese", ("asian", "sushi", "chinese", "japanese", "thai")),
    ("japanese", ("asian", "sushi", "chinese", "japanese", "thai")),
    ("thai", ("asian", "sushi", "chinese", "japanese", "thai")),
    ("سوشي", ("asian", "sushi", "chinese", "japanese", "thai")),
    ("lebanese", ("lebanese", "levantine", "syrian")),
    ("levantine", ("lebanese", "levantine", "syrian")),
    ("syrian", ("lebanese", "levantine", "syrian")),
    ("شامي", ("lebanese", "levantine", "syrian")),
    ("سوري", ("lebanese", "levantine", "syrian")),
    ("indian", ("indian",)),
    ("mexican", ("mexican",)),
    ("steakhouse", ("steak", "steakhouse")),
    ("steak", ("steak", "steakhouse")),
    ("fried chicken", ("fried chicken", "chicken")),
    ("sandwiches", ("sandwich",)),
    ("sandwich", ("sandwich",)),
    ("dessert", ("dessert", "ice cream")),
    ("ice cream", ("dessert", "ice cream")),
    ("حلويات", ("dessert", "ice cream")),
    ("american", ("american", "diner")),
    ("diner", ("american", "diner")),
    ("mediterranean", ("mediterranean",)),
    ("european", ("european",)),
    ("international", ("international",)),
    ("fine dining", ("fine dining",)),
    ("casual dining", ("casual dining",)),
    ("latin american", ("latin american",)),
)

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def _fold_arabic(value: str) -> str:
    """Fold common Arabic orthographic variants so queries match consistently."""
    return (
        value.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )


def _detect_cuisine_intents(query: str) -> set[str]:
    """Return canonical food-intent tokens mentioned in English, Arabic, or Franco-Arab."""
    folded = _fold_arabic(query.lower())
    intents: set[str] = set()
    for trigger, expansions in CUISINE_INTENT_MAP:
        if _ARABIC_RE.search(trigger):
            matched = trigger in folded
        else:
            matched = re.search(rf"\b{re.escape(trigger)}\b", folded) is not None
        if matched:
            intents.update(expansions)
    return intents


def _expand_query(query: str) -> str:
    """Append canonical English cuisine tokens for Arabic and Franco-Arab food terms."""
    folded = _fold_arabic(query.lower())
    additions: list[str] = []
    for needle, expansion in QUERY_EXPANSIONS:
        if _ARABIC_RE.search(needle):
            matched = needle in folded
        else:
            matched = re.search(rf"\b{re.escape(needle)}\b", folded) is not None
        if matched:
            additions.append(expansion)
    if not additions:
        return query
    return f"{query} {' '.join(additions)}"


def _sorted_alias_pairs(
    city_aliases: dict[str, list[str]],
    extra_cities: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Return (alias, canonical_city) pairs ordered longest-alias-first."""
    pairs = [
        (_fold_arabic(alias.lower()), canonical.lower())
        for canonical, aliases in city_aliases.items()
        for alias in aliases
    ]
    seen_aliases = {alias for alias, _ in pairs}
    for city in extra_cities or []:
        cleaned = city.strip().lower()
        if len(cleaned) < 4:
            continue
        folded = _fold_arabic(cleaned)
        if folded not in seen_aliases:
            pairs.append((folded, cleaned))
            seen_aliases.add(folded)
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


def _detect_city(
    query: str,
    city_aliases: dict[str, list[str]] | None = None,
    extra_cities: list[str] | None = None,
) -> str | None:
    """Detect a mentioned Egyptian city or area using longest-alias-first matching."""
    q = _fold_arabic(query.lower())
    aliases = city_aliases or CITY_ALIASES
    for alias, canonical in _sorted_alias_pairs(aliases, extra_cities=extra_cities):
        if _ARABIC_RE.search(alias):
            # Allow Egyptian Arabic prepositions such as بالقاهرة or في الإسكندرية.
            if re.search(rf"(?:^|\s|ب|ل|و|ف){re.escape(alias)}(?=$|\s|[^\w\u0600-\u06FF])", q):
                return canonical
        elif re.search(rf"\b{re.escape(alias)}\b", q):
            return canonical
    return None


def _restaurant_matches_city(
    rest: dict,
    target_city: str,
    city_aliases: dict[str, list[str]] | None = None,
) -> bool:
    """Return True when the restaurant belongs to target_city via exact or word-boundary match."""
    rest_city = (rest.get("city") or "").strip().lower()
    if rest_city == target_city.lower():
        return True

    aliases = (city_aliases or CITY_ALIASES).get(target_city, [target_city])
    fields = (
        _fold_arabic(rest_city),
        _fold_arabic((rest.get("area") or "").strip().lower()),
        _fold_arabic((rest.get("location") or "").strip().lower()),
    )
    for alias in aliases:
        norm_alias = _fold_arabic(alias.lower())
        pattern = (
            re.compile(re.escape(norm_alias))
            if _ARABIC_RE.search(norm_alias)
            else re.compile(rf"\b{re.escape(norm_alias)}\b")
        )
        if any(pattern.search(field) for field in fields if field):
            return True
    return False


def _optional_rating(value: object) -> float | None:
    """Convert rating inputs to bounded [0.0, 5.0] float, or None when absent/invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        rating = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(rating) or math.isinf(rating):
        return None
    return max(0.0, min(5.0, rating))


def _safe_rating(value: object, default: float = 3.0) -> float:
    """Convert rating inputs safely to a bounded [0.0, 5.0] float."""
    parsed = _optional_rating(value)
    return default if parsed is None else parsed


def _metadata_tiebreaker(rest: dict) -> float:
    """Small deterministic [0.0, 0.05] quality bonus for unrated real OSM/Overture rows."""
    bonus = 0.0
    cuisine = (rest.get("cuisine") or "").strip().lower()
    if cuisine and cuisine != "restaurant":
        bonus += 0.025
    if (rest.get("area") or "").strip():
        bonus += 0.015
    desc = rest.get("description") or ""
    if "Street:" in desc or "Address:" in desc or "Hours:" in desc:
        bonus += 0.01
    return bonus


def _cuisine_blob(rest: dict) -> str:
    """Lowercase cuisine + name + description text used for intent matching."""
    return f"{rest.get('cuisine', '')} {rest.get('name', '')} {rest.get('description', '')}".lower()


def _score_candidate(rest: dict, sim: float, blob: str, intents: set[str]) -> float:
    """Compute bounded [0.0, 1.0] relevance score blending TF-IDF, cuisine intent, and metadata."""
    rating = _optional_rating(rest.get("rating"))
    if intents:
        cuisine_hit = 1.0 if any(tok in blob for tok in intents) else 0.0
        if rating is not None:
            raw = sim * 0.45 + cuisine_hit * 0.45 + (rating / 5.0) * 0.10
        else:
            raw = sim * 0.50 + cuisine_hit * 0.45 + _metadata_tiebreaker(rest)
    elif rating is not None:
        raw = sim * 0.90 + (rating / 5.0) * 0.10
    else:
        raw = sim * 0.95 + _metadata_tiebreaker(rest)
    return min(1.0, max(0.0, raw))


def _restaurant_to_text(rest: dict) -> str:
    """Build weighted text representation prioritizing cuisine and name over city repetition."""
    name = rest.get("name", "")
    cuisine = rest.get("cuisine", "")
    city = rest.get("city", "")
    area = rest.get("area", "")
    location = rest.get("location", "")
    desc = rest.get("description", "")
    return (
        f"{name} {name} {cuisine} {cuisine} {cuisine} {cuisine} "
        f"{city} {area} {area} {location} {desc}"
    )


class MLRanker:
    """TF-IDF restaurant ranker with O(1) city-index slicing and honest rating-free scoring."""

    def __init__(
        self,
        restaurants_file: Path | None = None,
        restaurants: list[dict] | None = None,
        city_aliases: dict[str, list[str]] | None = None,
    ) -> None:
        self.restaurants_file = restaurants_file or cfg.paths.resolve_restaurants_path()
        self.city_aliases = city_aliases or CITY_ALIASES
        self.vectorizer = TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.restaurants: list[dict] = []
        self.restaurant_vectors = None
        self.city_names: list[str] = []
        self._city_index: dict[str, list[int]] = {}
        self._cuisine_blobs: list[str] = []
        if restaurants is not None:
            self._fit_restaurants(restaurants)
        else:
            self._load_and_fit()

    def _fit_restaurants(self, restaurants: list[dict]) -> None:
        """Store restaurants, fit TF-IDF matrix, and build pre-indexed city buckets."""
        self.restaurants = list(restaurants)
        self._city_index = {}
        self.city_names = []
        self._cuisine_blobs = []
        if not self.restaurants:
            self.restaurant_vectors = None
            logger.warning("No restaurants loaded")
            return

        texts = []
        for idx, rest in enumerate(self.restaurants):
            texts.append(_restaurant_to_text(rest))
            self._cuisine_blobs.append(_cuisine_blob(rest))
            canon_city = (rest.get("city") or "").strip().lower()
            if canon_city:
                self._city_index.setdefault(canon_city, []).append(idx)

        self.city_names = sorted(
            {(rest.get("city") or "").strip() for rest in self.restaurants if rest.get("city")},
            key=len,
            reverse=True,
        )
        self.restaurant_vectors = self.vectorizer.fit_transform(texts)
        logger.info(
            f"Loaded and fitted {len(self.restaurants)} restaurants across "
            f"{len(self._city_index)} cities (vocab size: {len(self.vectorizer.vocabulary_)})"
        )

    def _load_and_fit(self) -> None:
        """Load restaurants from compressed or plain JSON and fit vectorizer."""
        if not self.restaurants_file.exists():
            logger.warning(f"Restaurant data not found at {self.restaurants_file}")
            return

        try:
            loaded = load_restaurant_catalog(self.restaurants_file)
            self._fit_restaurants(loaded)
        except Exception as e:
            logger.error(f"Error loading restaurants: {e}")

    def supported_cities(self) -> list[str]:
        """Return sorted list of unique canonical cities loaded in the corpus."""
        cities = {
            (rest.get("city") or "").strip()
            for rest in self.restaurants
            if (rest.get("city") or "").strip()
        }
        return sorted(cities)

    def city_counts(self) -> dict[str, int]:
        """Return count of restaurants per loaded city sorted descending by count."""
        counts = Counter(
            (rest.get("city") or "").strip()
            for rest in self.restaurants
            if (rest.get("city") or "").strip()
        )
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    def rank(
        self,
        query: str,
        restaurants: list[dict] | None = None,
        *,
        apply_city_filter: bool = True,
    ) -> list[dict]:
        """Rank restaurants by TF-IDF similarity with O(1) city-bucket slicing."""
        using_corpus = restaurants is None or restaurants is self.restaurants
        target_list = self.restaurants if restaurants is None else restaurants

        if not target_list or self.restaurant_vectors is None:
            logger.warning("No restaurants to rank")
            return list(target_list)

        try:
            target_city = (
                _detect_city(query, self.city_aliases, extra_cities=self.city_names)
                if apply_city_filter
                else None
            )
            expanded_query = _expand_query(query)
            intents = _detect_cuisine_intents(query)
            query_vector = self.vectorizer.transform([expanded_query])

            if using_corpus and target_city:
                indices = self._city_index.get(target_city, [])
                if not indices:
                    return []
                subset_vectors = self.restaurant_vectors[indices]
                similarities = cosine_similarity(query_vector, subset_vectors)[0]
                scored: list[dict] = []
                for pos, corp_idx in enumerate(indices):
                    rest = self.restaurants[corp_idx]
                    rest_copy = rest.copy()
                    sim = float(similarities[pos])
                    rest_copy["relevance_score"] = _score_candidate(
                        rest, sim, self._cuisine_blobs[corp_idx], intents
                    )
                    scored.append(rest_copy)
                scored.sort(key=lambda x: x["relevance_score"], reverse=True)
                return scored

            if using_corpus:
                candidate_vectors = self.restaurant_vectors
                blobs = self._cuisine_blobs
            else:
                candidate_vectors = self.vectorizer.transform(
                    [_restaurant_to_text(rest) for rest in target_list]
                )
                blobs = [_cuisine_blob(rest) for rest in target_list]

            similarities = cosine_similarity(query_vector, candidate_vectors)[0]
            scored = []
            for i, rest in enumerate(target_list):
                if target_city and not _restaurant_matches_city(
                    rest, target_city, self.city_aliases
                ):
                    continue

                rest_copy = rest.copy()
                sim = float(similarities[i]) if i < len(similarities) else 0.0
                rest_copy["relevance_score"] = _score_candidate(rest, sim, blobs[i], intents)
                scored.append(rest_copy)

            scored.sort(key=lambda x: x["relevance_score"], reverse=True)
            return scored
        except Exception as e:
            logger.error(f"Error ranking restaurants: {e}")
            return list(target_list)
