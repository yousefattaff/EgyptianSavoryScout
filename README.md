# EgyptianSavoryScout (Akl Masr)

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](api.py)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](ui/package.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Akl Masr / Savory Scout** is a nationwide Egyptian restaurant recommender indexing **42,963 real venues** (`35,234` unique names across **203 normalized cities** from OpenStreetMap + Overture Maps) with a bilingual city-indexed TF-IDF ranker and an optional locally fine-tuned Transformers explainer behind a FastAPI API and React (TanStack Start) UI.

<p align="center">
  <img src="ui/src/assets/hero-food.jpg" alt="Egyptian food spread — koshary, ful, and grilled dishes" width="760">
</p>

## Key Capabilities

- **42,963 Real Nationwide Venues (`3.05 MB` Gzipped Catalog):** Replaced the initial 1,000-row synthetic catalog via an OpenStreetMap Overpass + Overture Maps ETL (`etl/`) covering Cairo (`13,721`), Giza (`5,840`), Alexandria (`5,345`), Hurghada (`1,446`), Mansoura (`1,069`), Port Said (`896`), Sharm El Sheikh (`790`), Tanta (`784`), Luxor (`413`), Aswan (`347`), Dahab (`327`), and `190+` additional Egyptian cities.
- **City Canonicalizer (`etl/normalize.py`):** Collapsed `644` noisy bilingual OSM/Overture city strings (typos, governorate prefixes like `مدينة`/`مركز`, section numbers) into **203 clean canonical cities** while preserving neighborhoods in `area`.
- **Sub-45ms Bilingual Retrieval:** Pre-indexes TF-IDF matrices (`20,000` word/bigram features) by city bucket and expands **Arabic & Franco-Arab** food terms (`كشري` / `koshari`, `فول وطعمية` / `taameya`, `سمك` / `seafood`, `شاورما` / `shawerma`, `وسط البلد`) alongside explicit cuisine-intent scoring.
- **Zero Fake Ratings & Grounded Fallback:** Real OSM/Overture rows carry `rating: None`. Unconfigured CPU deployments return deterministic metadata-grounded recommendations (`explanation_source: "ranker_fallback"`) with **zero fabricated `/5` ratings or review counts**, while an optional local `AutoModelForCausalLM` checkpoint (`LOCAL_MODEL_PATH`) upgrades explanations smoothly.
- **Grounded SFT Fine-Tuning Pipeline (`scripts/build_sft_dataset.py` + `docs/FINETUNING.md`):** Generates **2,400 train + 300 validation** ChatML examples grounded strictly in retrieved top-5 candidates without hallucinated ratings.

---

## Architecture

```mermaid
flowchart LR
    ETL["OSM Overpass + Overture ETL\n+ City Canonicalizer (644 -> 203)"] --> DATA[("restaurants.json.gz\n42,963 venues · 3.05 MB")]
    U[EN / AR / Franco Query] --> UI[React + TanStack Start UI]
    UI -->|POST /recommend| API[FastAPI Sync Threadpool]
    API --> R["MLRanker\nBilingual Expand + O(1) City Slice\nTF-IDF 20k + Cuisine Intent"]
    DATA --> R
    R -->|0 candidates| EMPTY["Honest Empty Response\nconfidence: low"]
    R -->|Top 5 deduplicated| CHECK{"LOCAL_MODEL_PATH\nconfigured?"}
    CHECK -->|Yes| LLM["Local Transformers\nAutoModelForCausalLM"]
    CHECK -->|No| FB["Deterministic Fallback\nZero Fake Ratings"]
    LLM --> PARSE["Grounded Parser\nhigh vs medium confidence"]
    PARSE --> API
    FB --> API
    EMPTY --> API
    API -->|JSON + coordinates| UI
```

---

## Measured Benchmarks (42,963 Real Venues)

Reproduced directly via `uv run python scripts/evaluate_ranker.py`:

### 1. Validation Split (`780` queries in `data/restaurants/val.jsonl`)

(`597` city/area queries, `260` area queries, `537` cuisine queries, `725` constrained queries)

| Variant | City P@1 | City P@5 | Area P@1 | Area Hit@5 | Cuisine P@1 | All-Constraints@1 | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF only (no city filter, 1k vocab) | 71.4% | 70.0% | 28.5% | 35.8% | 68.2% | 53.5% | 98.38 |
| **Updated 42.9k `MLRanker` (city-indexed + 20k vocab)** | **100.0%** | **100.0%** | **39.2%** | **59.2%** | **81.6%** | **68.0%** | **41.65** |

*Note:* Area P@1 (`39.2%`) and Area Hit@5 (`59.2%`) reflect partial neighborhood tagging in real OSM/Overture venues (`8,988/42,963` rows have populated `area` tags) rather than synthetic per-suburb templates.

### 2. Nationwide & Bilingual Real-Egypt Suite (`30` queries across `16` cities, incl. `6` Arabic/Franco-Arab)

| Variant | Non-Empty | City P@1 | City P@5 | Cuisine Hit@5 | Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| TF-IDF only (no city filter) | 100.0% | 73.3% | 69.3% | 100.0% | 121.34 |
| **Updated 42.9k `MLRanker` (city-indexed + bilingual)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **21.67** |

O(1) pre-indexed city slicing eliminates cross-city leakage (`69.3%` → **`100.0%`** City P@5) while running **5.6× faster** (`121.34 ms` → **`21.67 ms`**).

---

## Quick Start

### 1. Install Backend Dependencies (Lightweight Mode)

```bash
uv sync --group dev
uv run uvicorn api:app --reload --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`.

### 2. Fine-Tune & Serve a Grounded Local Model (Optional)

Keep the `42,963` venue records in retrieval and fine-tune only format, bilingual phrasing, and honest rating-free grounding:

```bash
# 1. Generate 2,400 train + 300 val grounded ChatML examples from the 42.9k catalog
uv run python scripts/build_sft_dataset.py --train-size 2400 --val-size 300 --seed 42

# 2. Follow docs/FINETUNING.md for Unsloth QLoRA (Qwen2.5-1.5B-Instruct)
# 3. Install optional Transformers stack and point LOCAL_MODEL_PATH to the merged checkpoint
uv sync --extra local-llm --group dev
cp .env.example .env
# LOCAL_MODEL_PATH=./models/savory-scout-qwen2.5
```

See [docs/FINETUNING.md](docs/FINETUNING.md) for the complete training notebook snippet.

### 3. Refresh the Real Venue Catalog via ETL (Optional)

```bash
uv sync --extra etl --group dev
uv run python -m etl.pipeline --country
uv run python -m etl.pipeline --more
```

Data sources: OpenStreetMap (`ODbL`) via Overpass API and Overture Maps Places (requires `duckdb`).

### 4. Start the React UI

```bash
cd ui
npm install
cp .env.example .env   # set VITE_API_URL=http://localhost:8000
npm run dev
```

### 5. Docker Quick Start

```bash
cp .env.example .env
docker compose up --build -d
```

---

## API Reference

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | `GET` | Service metadata and endpoint directory |
| `/health` | `GET` | Readiness status, `restaurants_loaded` (`42,963`), `supported_cities_count` (`203`), `local_model_configured` |
| `/cities` | `GET` | City venue counts sorted descending (`total_restaurants: 42963`) |
| `/recommend` | `POST` | Ranked top-5 restaurants (`id`, `latitude`, `longitude`, `relevance_score`) + grounded explanation |

---

## Development & Verification

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv run python scripts/evaluate_ranker.py
```

---

## License

MIT License. See [LICENSE](LICENSE).
