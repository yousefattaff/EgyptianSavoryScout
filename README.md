# EgyptianSavoryScout

> **Akl Masr / Savory Scout** is an AI-powered Egyptian restaurant finder. Describe
> what you are craving and where you want to eat; a TF-IDF ranker narrows the
> restaurant database, then a fine-tuned local language model writes the
> recommendation.

> **Project status:** V1. The training data and recommendation architecture are
> still being actively improved.

<p align="center">
  <img src="ui/src/assets/hero-food.jpg" alt="Egyptian food spread" width="760">
</p>

## What it does

- Searches a database of **1,000 restaurant entries** across Egypt.
- Uses TF-IDF and cosine similarity to rank candidates against a natural-language query.
- Applies a hard city filter when a supported city or area alias is present.
- Blends relevance with rating as a 90/10 ranking signal.
- Sends up to five deduplicated candidates to a fine-tuned local model.
- Returns a recommendation and confidence level through a FastAPI API.
- Provides a React/TanStack Start UI, with an in-browser mock fallback when
  `VITE_API_URL` is not configured.

## Architecture

```mermaid
flowchart LR
    U[User query] --> UI[React + TanStack Start UI]
    UI -->|POST /recommend| API[FastAPI]
    API --> R[MLRanker]
    DATA[(data/restaurants/restaurants.json)] --> R
    R -->|TF-IDF + cosine similarity\n90% similarity + 10% rating| C[Top 5 candidates]
    C --> L[Fine-tuned local model\nTransformers]
    Q[City aliases] --> R
    L --> P[Response parser]
    P --> API
    API -->|JSON response| UI
```

### Request flow

1. The UI sends `{ "query": "..." }` to `POST /recommend`.
2. `MLRanker` detects a city, if present, and excludes restaurants outside it.
3. Candidates are scored with TF-IDF/cosine similarity plus a normalized rating
   tiebreaker, sorted, and deduplicated.
4. The local model receives the top candidates and the original query.
5. The API parses the model output, aligns the selected restaurant to the first
   result, and returns the response consumed by the UI.

The model is loaded lazily from `LOCAL_MODEL_PATH` and cached in memory. The
backend resets that cache on startup.

## Repository layout

```text
EgyptianSavoryScout/
├── api.py                     # FastAPI application
├── config.py                  # Paths, environment values, and defaults
├── pyproject.toml             # Python project and uv configuration
├── requirements.txt           # pip-compatible runtime dependencies
├── src/
│   ├── ensemble.py            # Candidate ranking + local-model orchestration
│   ├── ml_ranker.py           # TF-IDF ranker and city filtering
│   └── llm.py                # Local Transformers model interface
├── data/restaurants/
│   ├── restaurants.json       # Restaurant database
│   ├── train.jsonl            # Training data
│   └── val.jsonl              # Validation data
└── ui/
    ├── src/components/        # Akl Masr interface
    ├── src/lib/api.ts         # Backend integration and mock fallback
    ├── src/routes/            # TanStack Router routes
    ├── .env.example           # Frontend environment template
    └── package.json            # Frontend scripts and dependencies
```

## Quick start

### 1. Install backend dependencies

From the repository root:

```powershell
pip install -r requirements.txt
```

The project requires Python 3.10 or newer (see `requires-python` in
`pyproject.toml`). It also includes `uv.lock` for uv-based environments.

### 2. Configure the local model

Create `.env` in the repository root:

```env
LOCAL_MODEL_PATH=C:\path\to\your\local\model
```

The path must point to a local Transformers-compatible model directory. The
loader expects model/tokenizer files on disk and loads the model with
`AutoModelForCausalLM`.

### 3. Start the backend

In terminal 1, from the repository root:

```powershell
uvicorn api:app --reload --port 8000
```

The API is available at `http://localhost:8000`. FastAPI's interactive
documentation is available at `http://localhost:8000/docs`.

### 4. Start the frontend

In terminal 2:

```powershell
cd ui
npm install
npm run dev
```

Open `http://localhost:5173`.

To connect the UI to the backend, copy `ui/.env.example` to `ui/.env` (or
create it) and set:

```env
VITE_API_URL=http://localhost:8000
```

When `VITE_API_URL` is unset, the UI uses the sample in-browser data in
`ui/src/lib/api.ts`; this is useful for previewing the interface without a
running model.

## Environment variables

### Backend `.env`

| Variable | Required | Description |
| --- | --- | --- |
| `LOCAL_MODEL_PATH` | Yes for real recommendations | Filesystem path to the local fine-tuned model. |

### Frontend `ui/.env`

| Variable | Required | Description |
| --- | --- | --- |
| `VITE_API_URL` | No | Base URL of the FastAPI service. If omitted, the UI uses its mock fallback. |

## City and geography support

When a query contains one of these aliases, the ranker applies a **hard filter**
to matching city, area, or location fields. Without a city mention, all cities
remain eligible.

| Query keyword or alias | Canonical filter |
| --- | --- |
| `cairo`, `downtown`, `wust el balad` | Cairo |
| `alexandria`, `alex` | Alexandria |
| `giza`, `dokki`, `mohandessin`, `haram`, `sheikh zayed`, `6th of october` | Giza |
| `hurghada`, `el gouna`, `sahl hasheesh` | Hurghada |
| `sharm`, `sharm el sheikh`, `naama bay`, `sharks bay`, `nabq`, `hadaba`, `old market` | Sharm El Sheikh |
| `luxor` | Luxor |
| `aswan` | Aswan |
| `dahab` | Dahab |
| `marsa alam` | Marsa Alam |

The bundled `data/restaurants/restaurants.json` currently contains entries only
for **Cairo, Alexandria, Giza, Hurghada, and Sharm El Sheikh**. Filtering to
Luxor, Aswan, Dahab, or Marsa Alam is supported by the ranker but returns no
candidates until data for those cities is added.

## API reference

### `GET /health`

Returns:

```json
{
  "status": "ok",
  "service": "Savory Scout API"
}
```

### `POST /recommend`

Request:

```json
{
  "query": "best koshary in downtown cairo"
}
```

Response shape:

```json
{
  "query": "best koshary in downtown cairo",
  "ml_ranked": [
    {
      "name": "string",
      "rating": 3.1,
      "cuisine": "string",
      "city": "string",
      "area": "string",
      "location": "string",
      "description": "string",
      "relevance_score": 0.94
    }
  ],
  "mistral_recommendation": null,
  "groq_recommendation": null,
  "final_recommendation": "string",
  "confidence": "high",
  "error": null
}
```

`ml_ranked` contains the candidates returned by the ranker. The first item is
the model-selected restaurant when the response parser can identify one.
`confidence` is `high`, `medium`, or `low`. An empty query returns a low
confidence response with an explanatory error instead of calling the model.

The root endpoint, `GET /`, returns service metadata and the available
endpoint names.

## Ranking and model notes

- The ranker uses a word and bigram TF-IDF vectorizer with sublinear term
  frequency and a maximum vocabulary of 1,000 features.
- Restaurant text emphasizes cuisine, city, area, and location by repeating
  those fields before vectorization.
- The combined score is `0.9 × cosine_similarity + 0.1 × (rating / 5)`.
- Restaurant candidates are deduplicated by name and location before model
  inference.
- The local model is called with temperature `0.7` and up to 200 new tokens.
- CPU inference can be slow on first load; a GPU or a quantized
  `llama.cpp`/GGUF workflow may be faster, but the current implementation uses
  Transformers and does not enable `torch.compile`.

Ratings in the underlying training data range from 2.8 to 3.2 and are
concentrated around 3.0. They are used as a 10% tiebreaker; text relevance
remains the primary ranking signal.

## Troubleshooting

### The model loads slowly

The first load reads the model weights from disk; 60–90 seconds on CPU is
normal. Keep the backend process running so the model remains cached between
requests.

### `LOCAL_MODEL_PATH not set in environment`

Create `.env` at the repository root and set `LOCAL_MODEL_PATH` to an existing
local Transformers model directory. Restart the backend after changing it.

### Results are from the browser mock

Set `VITE_API_URL=http://localhost:8000` in `ui/.env`, then restart the
frontend dev server. Confirm the backend responds at `/health`.

### Results are from the wrong city

Include a supported city or area explicitly, for example:

```text
koshary in cairo
```

The complete alias list is in the geography table above.

## Development commands

### Frontend

```powershell
cd ui
npm run lint
npm run build
```

### Backend smoke checks

```powershell
curl http://localhost:8000/health
```

For an end-to-end recommendation request:

```powershell
curl -X POST http://localhost:8000/recommend `
  -H "Content-Type: application/json" `
  -d '{"query":"koshary in downtown cairo"}'
```

## License

MIT License.
