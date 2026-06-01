"""
config.py — single source of truth for every setting, path, and key.
Import anywhere:  from config import cfg
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).parent.resolve()


class Paths:
    root        = ROOT
    data        = ROOT / "data"
    restaurants = data / "restaurants"
    vectorstore = data / "vectorstore"
    restaurants_data = restaurants / "restaurants.json"
    train_jsonl   = restaurants / "train.jsonl"
    val_jsonl     = restaurants / "val.jsonl"

    def __init__(self):
        for d in [self.restaurants, self.vectorstore]:
            d.mkdir(parents=True, exist_ok=True)


class Keys:
    local_model_path = os.getenv("LOCAL_MODEL_PATH", "")


class RecommenderCfg:
    top_recommendations = 5
    temperature = 0.7


class Config:
    paths       = Paths()
    keys        = Keys()
    recommender = RecommenderCfg()


cfg = Config()
