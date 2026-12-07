"""Shared pytest fixtures for Savory Scout tests."""

import pytest

from src.llm import reset_model


@pytest.fixture(autouse=True)
def _isolate_local_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep local workstation LOCAL_MODEL_PATH out of unit and API tests."""
    monkeypatch.delenv("LOCAL_MODEL_PATH", raising=False)
    reset_model()
