"""scripts/build_sft_dataset.py - Generate grounded ChatML SFT splits from 42.9k venues."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import cfg  # noqa: E402
from src.ml_ranker import MLRanker  # noqa: E402
from src.sft_builder import generate_sft_splits  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build grounded ChatML SFT train/val JSONL files from the real restaurant catalog."
    )
    parser.add_argument("--train-size", type=int, default=2400)
    parser.add_argument("--val-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=cfg.paths.data / "sft")
    args = parser.parse_args()

    ranker = MLRanker()
    stats = generate_sft_splits(
        ranker,
        out_dir=args.out_dir,
        train_size=args.train_size,
        val_size=args.val_size,
        seed=args.seed,
    )
    print(
        f"Generated {stats.train_count} train + {stats.val_count} val grounded SFT examples in "
        f"{args.out_dir} (english={stats.english_count}, bilingual={stats.bilingual_count}, "
        f"caveat={stats.caveat_count})."
    )
    sample_line = (args.out_dir / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()[0]
    sample = json.loads(sample_line)
    print("Sample query:", sample["query"])
    print("Sample assistant:\n" + sample["messages"][2]["content"])


if __name__ == "__main__":
    main()
