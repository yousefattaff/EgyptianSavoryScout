"""config.py — single source of truth for every setting, path, and server option."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=False)
ROOT = Path(__file__).parent.resolve()

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
]


def load_restaurant_catalog(path: Path) -> list[dict]:
    """Load restaurant records from either `.json.gz` or plain `.json`."""
    if not path.exists():
        return []
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data.get("restaurants", [])


class Paths:
    root = ROOT
    data = ROOT / "data"
    restaurants = data / "restaurants"
    restaurants_data = restaurants / "restaurants.json"
    restaurants_gz = restaurants / "restaurants.json.gz"
    train_jsonl = restaurants / "train.jsonl"
    val_jsonl = restaurants / "val.jsonl"

    def __init__(self) -> None:
        self.restaurants.mkdir(parents=True, exist_ok=True)

    def resolve_restaurants_path(self) -> Path:
        """Return plain JSON path if present on disk, otherwise the compressed catalog."""
        if self.restaurants_data.exists():
            return self.restaurants_data
        return self.restaurants_gz


class Keys:
    @property
    def local_model_path(self) -> str:
        """Read LOCAL_MODEL_PATH dynamically so runtime env overrides take effect."""
        return os.getenv("LOCAL_MODEL_PATH", "").strip()


class ServerCfg:
    @property
    def cors_origins(self) -> list[str]:
        """Parse comma-separated CORS_ORIGINS or fall back to local frontend origins."""
        raw = os.getenv("CORS_ORIGINS", "").strip()
        if not raw:
            return list(DEFAULT_CORS_ORIGINS)
        origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
        return origins or list(DEFAULT_CORS_ORIGINS)


class RecommenderCfg:
    top_recommendations = 5
    temperature = 0.7


class Config:
    paths = Paths()
    keys = Keys()
    server = ServerCfg()
    recommender = RecommenderCfg()


cfg = Config()
