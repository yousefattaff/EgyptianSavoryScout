"""Unit tests verifying grounded rating-free SFT generation."""

from __future__ import annotations

from src.ml_ranker import MLRanker
from src.sft_builder import generate_sft_examples


def test_generated_sft_examples_are_grounded_and_rating_free() -> None:
    ranker = MLRanker()
    examples, counts = generate_sft_examples(ranker, total=60, seed=7)

    assert len(examples) == 60
    assert counts["english"] > 0
    assert counts["bilingual"] > 0

    for row in examples:
        messages = row["messages"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant"]
        user_text = messages[1]["content"]
        assistant_text = messages[2]["content"]
        assert assistant_text.startswith("Recommended Restaurant: ")
        picked_name = assistant_text.splitlines()[0].replace("Recommended Restaurant: ", "").strip()
        assert f"- {picked_name}:" in user_text
        # OSM/Overture rows have rating=None, so no fake /5 scores or reviews may appear.
        assert "/5" not in user_text
        assert "/5" not in assistant_text
        assert "reviews" not in assistant_text.lower()
