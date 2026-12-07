"""src/llm.py - Fine-tuned local model interface for Savory Scout.

Uses transformers library to load and run an optional fine-tuned model locally
when LOCAL_MODEL_PATH is configured and the `local-llm` extra is installed.
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger

from config import cfg

_model = None
_tokenizer = None


class LocalModelUnavailableError(RuntimeError):
    """Raised when the optional local LLM is unconfigured or its dependencies are absent."""


def reset_model() -> None:
    """Reset the cached model and tokenizer."""
    global _model, _tokenizer
    _model = None
    _tokenizer = None


def is_local_model_configured() -> bool:
    """Return True when LOCAL_MODEL_PATH points to an existing local path."""
    model_path = cfg.keys.local_model_path
    return bool(model_path) and Path(model_path).exists()


def _format_plain_prompt(messages: list[dict]) -> str:
    """Fallback chat formatter when the tokenizer does not define a chat template."""
    prompt = ""
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "system":
            prompt += f"{content}\n\n"
        elif role == "user":
            prompt += f"User: {content}\n\nAssistant:"
    return prompt


def get_local_model():
    """Load fine-tuned model and tokenizer from disk."""
    global _model, _tokenizer

    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer

    model_path = cfg.keys.local_model_path
    if not model_path:
        raise LocalModelUnavailableError("LOCAL_MODEL_PATH not set in environment")
    if not Path(model_path).exists():
        raise LocalModelUnavailableError(f"Model path not found at {model_path}")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise LocalModelUnavailableError(
            "Optional local-llm dependencies (torch, transformers) are not installed. "
            "Install with: uv sync --extra local-llm"
        ) from exc

    try:
        logger.info(f"Loading model from {model_path} ...")

        try:
            _tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                fix_mistral_regex=True,
            )
        except TypeError:
            _tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
            )

        has_accelerator = torch.cuda.is_available() or (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model_kwargs: dict[str, object] = {
            "torch_dtype": dtype,
            "trust_remote_code": True,
            "_fast_init": False,
        }
        if has_accelerator:
            model_kwargs["device_map"] = "auto"

        _model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)

        logger.info("Model and tokenizer loaded successfully")
        return _model, _tokenizer

    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


def chat_local(messages: list[dict], temperature: float = 0.7, max_tokens: int = 300) -> str:
    """Generate response from fine-tuned local model."""
    model, tokenizer = get_local_model()

    import torch

    try:
        if getattr(tokenizer, "chat_template", None):
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = _format_plain_prompt(messages)

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        do_sample = temperature > 0
        generate_kwargs: dict[str, object] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "return_dict_in_generate": True,
        }
        if do_sample:
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = 0.95

        with torch.inference_mode():
            outputs = model.generate(**inputs, **generate_kwargs)

        input_length = inputs["input_ids"].shape[-1]
        generated_tokens = outputs.sequences[0][input_length:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return response.strip()

    except Exception as e:
        logger.error(f"Model generation error: {e}")
        raise
