# EgyptianSavoryScout — Egyptian Food Finder

AI-powered Egyptian restaurant recommender. Ask anything, get the best match from 1,000+ real spots across Cairo, Alexandria, Giza, Hurghada, Sharm El Sheikh, and beyond.

---

## Project Structure

```
ESS/
├── api.py                  # FastAPI server (POST /recommend)
├── config.py               # Paths, env keys, defaults
├── pyproject.toml          # Project config / uv
├── requirements.txt        # Python dependencies
│
├── src/
│   ├── ensemble.py         # SingleModelRecommender — query → ML rank → model → response
│   ├── ml_ranker.py        # TF-IDF ranker with hard city filtering + rating blending
│   └── llm.py              # Local model loader (transformers, HuggingFace)
│
├── data/
│   ├── restaurants/
│   │   └── restaurants.json  # Pre-compiled restaurant database with ratings
│   └── vectorstore/          # Chroma embeddings (if used)
│
└── ui/                       # React + TanStack Start frontend
    ├── src/
    │   ├── components/
    │   │   └── AklMasr.tsx   # Main UI component
    │   ├── lib/
    │   │   ├── api.ts        # Backend integration (POST /recommend)
    │   │   └── types.ts      # TypeScript response types
    │   └── routes/
    │       ├── index.tsx     # Home page
    │       └── __root.tsx    # Root layout
    ├── .env                  # VITE_API_URL (gitignored)
    ├── .env.example
    ├── package.json
    └── vite.config.ts
```

---

## Quick Start

**Terminal 1 — Backend**
```powershell
cd D:\edf
uvicorn api:app --reload --port 8000
```

**Terminal 2 — Frontend**
```powershell
cd D:\edf\ui
npm run dev
```

Open **http://localhost:5173**

---

## Environment Variables

### Backend — `.env` at project root
Create a `.env` file in the root directory:
```env
LOCAL_MODEL_PATH=/path/to/your/local/model   # path to the fine-tuned model folder (safetensors)
HF_TOKEN=hf_...                              # HuggingFace token (for model download if needed)
```

### Frontend — `ui/.env`
```env
VITE_API_URL=http://localhost:8000
```

---

## How It Works

```
User query
    │
    ▼
MLRanker (TF-IDF, vocab=1000)
  • Hard city filter  ← detects "cairo", "downtown", "alex", "sharm"…
  • Ranks matching restaurants by cosine similarity + 10% rating blend
  • Returns top 5 deduplicated candidates
    │
    ▼
Local Fine-tuned Model (transformers)
  • System prompt with candidate names, cuisine, location, rating
  • Outputs: "Recommended Restaurant: [Name]\n[2-3 sentence explanation]"
    │
    ▼
Response parser
  • Extracts restaurant name from model output
  • Aligns top card with model's choice
  • Sends ml_ranked[0..4] + final_recommendation to frontend
    │
    ▼
FastAPI → React UI
```

---

## API Contract

### `POST /recommend`
```json
// Request
{ "query": "best koshary in downtown cairo" }

// Response
{
  "query": "string",
  "ml_ranked": [
    {
      "name": "string",
      "cuisine": "string",
      "city": "string",
      "area": "string",
      "location": "string",
      "rating": 3.1,
      "review_count": 493,
      "relevance_score": 0.94,
      "description": "string"
    }
  ],
  "mistral_recommendation": null,
  "groq_recommendation": null,
  "final_recommendation": "string",
  "confidence": "high | medium | low",
  "error": null
}
```

### `GET /health`
```json
{ "status": "ok", "service": "Savory Scout API" }
```

---

## City / Geography Support

The ML ranker detects city keywords in the query and applies a **hard filter** — only restaurants in the matching city are ranked.

| Keyword(s) in query | Filters to |
|---|---|
| `cairo`, `downtown`, `wust el balad` | Cairo |
| `alexandria`, `alex` | Alexandria |
| `giza`, `dokki`, `mohandessin`, `haram`, `sheikh zayed`, `6th of october` | Giza |
| `hurghada`, `el gouna`, `sahl hasheesh` | Hurghada |
| `sharm`, `sharm el sheikh`, `naama bay`, `sharks bay`, `nabq`, `hadaba` | Sharm El Sheikh |
| `luxor` | Luxor |
| `aswan` | Aswan |
| *(no city mentioned)* | All cities |

---

The restaurant database is stored in `data/restaurants/restaurants.json`. It contains 1,000 restaurant entries (name, category, city, area, lat/lon) perfectly synced with user ratings.

> **Note on ratings**: Because ratings in the underlying training dataset are uniformly distributed across all restaurants, the range is naturally clamped around 2.77–3.17. Ratings are used as a 10% tiebreaker only; TF-IDF relevance drives the main ranking.

---

## Performance

| Component | Time |
|---|---|
| ML Ranker (city filter + TF-IDF) | ~15ms |
| Local model (first load) | 60–90s (loads weights from disk) |
| Local model (subsequent queries) | 20–60s on CPU |
| **Total (warm)** | **~30–60s on CPU** |

> For faster inference, a GPU or quantized GGUF model via `llama.cpp` is recommended. The current pipeline uses `transformers` on CPU without `torch.compile` (disabled to avoid initial compilation overhead).

---

## Setup from Scratch

```powershell
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Start backend
uvicorn api:app --reload --port 8000

# 3. Install and start frontend
cd ui
npm install
npm run dev
```

---

## Troubleshooting

**Model loads very slowly**
- First load reads all weights from disk (60–90s is normal on CPU)
- Keep the backend running between queries — the model stays in memory

**Wrong city results**
- Make sure the city name appears clearly in your query, e.g. `"koshary in cairo"` not just `"koshary"`
- Supported aliases listed in the City/Geography table above

**Frontend shows mock data**
- Check `VITE_API_URL=http://localhost:8000` is set in `ui/.env`
- Restart the dev server after editing `.env`

**Port conflict**
```powershell
# Backend on different port
uvicorn api:app --reload --port 8001
# then update ui/.env → VITE_API_URL=http://localhost:8001
```

---

## License
MIT License.
