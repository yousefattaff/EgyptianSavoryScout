# EgyptianSavoryScout (Akl Masr)

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](api.py)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](ui/package.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Akl Masr / Savory Scout** is a city-aware Egyptian restaurant recommender pairing a fast TF-IDF + word-boundary geography ranker with an optional locally fine-tuned Transformers explainer behind a FastAPI API and React (TanStack Start) UI.

<p align="center">
  <img src="ui/src/assets/hero-food.jpg" alt="Egyptian food spread — koshary, ful, and grilled dishes" width="760">
</p>

## Key Capabilities

- **Zero-Weight Out-of-the-Box API:** Runs immediately on CPU using deterministic ranker-grounded explanations (`explanation_source: "ranker_fallback"`) when `LOCAL_MODEL_PATH` is unset, while seamlessly upgrading to a local Hugging Face `AutoModelForCausalLM` explainer (`explanation_source: "local_llm"`) when configured.
- **Word-Boundary City & 25-Area Filtering:** Resolves all 25 areas across **Cairo, Alexandria, Giza, Hurghada, and Sharm El Sheikh** longest-alias-first with word-boundary regexes (preventing substring collisions such as `"alex"` inside `"alexander"`).
- **Honest Boundary Handling:** Queries targeting unpopulated Egyptian cities (such as Luxor or Aswan) short-circuit before LLM generation and return `ml_ranked: []`, `confidence: "low"`, and the covered cities list instead of hallucinating a pick.
- **Grounded Confidence Calibration:** Only marks `confidence: "high"` when the LLM explicitly names one of the ranked candidate restaurants; downgrades ungrounded outputs to `"medium"` and preserves ranked alternatives.
- **Reproducible Evaluation Harness:** `scripts/evaluate_ranker.py` benchmarks ranker accuracy and latency across all **780 queries** in `data/restaurants/val.jsonl`.

> **Dataset Transparency:** The bundled `data/restaurants/restaurants.json` contains **1,000 entries** across 48 Egyptian restaurant brands distributed over 25 areas in 5 cities, with ratings concentrated between `2.8` and `3.2`. Rating serves strictly as a `10%` tiebreaker (`0.9 × cosine_similarity + 0.1 × (rating / 5)`).

---

## Architecture

```mermaid
flowchart LR
    U[User query] --> UI[React + TanStack Start UI]
    UI -->|POST /recommend| API[FastAPI Threadpool]
    API --> R[MLRanker\nTF-IDF 5k + 25-area filter]
    DATA[(restaurants.json\n1,000 places)] --> R
    R -->|0 candidates\ne.g. Luxor| EMPTY[Honest empty response\nconfidence: low]
    R -->|Top 5 deduplicated| CHECK{LOCAL_MODEL_PATH\nconfigured?}
    CHECK -->|Yes| LLM[Local Transformers\nAutoModelForCausalLM]
    CHECK -->|No| FB[Deterministic\nRanker Fallback]
    LLM --> PARSE[Grounded Parser\nhigh vs medium confidence]
    PARSE --> API
    FB --> API
    EMPTY --> API
    API -->|JSON + coords| UI
```

---

## Measured Ranker Evaluation (`data/restaurants/val.jsonl`)

Reproduced directly via `uv run python scripts/evaluate_ranker.py` across all **780** validation queries (`597` city/area queries, `260` area queries, `310` cuisine queries, `687` total constrained queries):

| Variant | City P@1 | City P@5 | Area P@1 | Area Hit@5 | Cuisine P@1 | All-Constraints@1 | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF only (no city filter, v1 1k vocab) | 100.0% | 96.6% | 100.0% | 100.0% | 97.1% | 98.7% | 2.04 |
| Legacy `CITY_ALIASES` (v1 — 13/25 areas) | 100.0% | 99.1% | 100.0% | 100.0% | 97.1% | 98.7% | 8.08 |
| **Updated `MLRanker` (v2 — all 25 areas + 5k vocab)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **97.1%** | **98.7%** | **14.17** |

Adding full 25-area alias coverage eliminates off-city candidate leakage (`96.6%` → `99.1%` → **`100.0%`** City Precision@5) with **~14 ms** ranking latency on CPU.

---

## Quick Start

### 1. Install Backend Dependencies (Lightweight Mode)

Base dependencies (`FastAPI`, `scikit-learn`, `numpy`) install in seconds without multi-GB PyTorch wheels:

```bash
uv sync --group dev
```

*(Optional)* To run a fine-tuned local Transformers checkpoint on disk, also install the `local-llm` extra and set `LOCAL_MODEL_PATH` in `.env`:

```bash
uv sync --extra local-llm --group dev
cp .env.example .env
# Edit .env: LOCAL_MODEL_PATH=/path/to/your/model
```

### 2. Start the FastAPI Backend

```bash
uv run uvicorn api:app --reload --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`.

### 3. Start the React UI

```bash
cd ui
npm install
# Optional: connect UI to the live backend (otherwise uses in-browser sample data)
cp .env.example .env   # set VITE_API_URL=http://localhost:8000
npm run dev
```

### 4. Docker Quick Start

```bash
cp .env.example .env
docker compose up --build -d
```

---

## API Reference

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | `GET` | Service metadata and endpoint directory |
| `/health` | `GET` | Readiness status, `restaurants_loaded`, `supported_cities`, `local_model_configured` |
| `/cities` | `GET` | Canonical city breakdown and total restaurant count |
| `/recommend` | `POST` | Ranked top-5 restaurants (`id`, `latitude`, `longitude`, `relevance_score`) + grounded explanation |

Example request:

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"query":"best koshary in downtown cairo"}'
```

---

## Covered Geography

| Canonical City | Dataset Count | Supported Query Aliases & Neighborhoods |
| --- | --- | --- |
| **Alexandria** | 214 | `alexandria`, `alex`, `gleem`, `montaza`, `sidi gaber`, `smouha`, `stanley`, `san stefano`, `miami` |
| **Sharm El Sheikh** | 211 | `sharm el sheikh`, `sharm`, `naama bay`, `sharks bay`, `nabq`, `hadaba`, `old market` |
| **Cairo** | 198 | `cairo`, `downtown`, `wust el balad`, `heliopolis`, `maadi`, `nasr city`, `zamalek`, `new cairo`, `tagamoa`, `fifth settlement`, `garden city` |
| **Giza** | 193 | `giza`, `6th of october`, `sheikh zayed`, `haram`, `dokki`, `mohandessin`, `agouza`, `october` |
| **Hurghada** | 184 | `hurghada`, `dahar`, `el gouna`, `makadi bay`, `sahl hasheesh`, `sheraton road` |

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
