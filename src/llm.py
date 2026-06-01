"""
src/llm.py - Fine-tuned local model interface for Savory Scout

Uses transformers library to load and run the fine-tuned model locally.
Model path is set via LOCAL_MODEL_PATH in .env
"""

from loguru import logger
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from config import cfg

_model = None
_tokenizer = None


def reset_model():
    """Reset the cached model and tokenizer"""
    global _model, _tokenizer
    _model = None
    _tokenizer = None


def get_local_model():
    """Load fine-tuned model and tokenizer from disk."""
    global _model, _tokenizer

    if _model is not None:
        return _model, _tokenizer

    model_path = cfg.keys.local_model_path
    if not model_path:
        raise RuntimeError("LOCAL_MODEL_PATH not set in environment")
    if not Path(model_path).exists():
        raise RuntimeError(f"Model path not found at {model_path}")

    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        logger.info(f"Loading model from {model_path} ...")

        # Load tokenizer with fix for Mistral regex issue
        _tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            fix_mistral_regex=True
        )

        # Load model - use safetensors if available, ignore GGUF
        _model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            _fast_init=False  # Avoid loading GGUF
        )

        # Skipping torch.compile on CPU as it is extremely slow on first inference
        # logger.info("Compiling model for optimized inference...")
        # _model = torch.compile(_model)

        logger.info("Model and tokenizer loaded successfully")
        return _model, _tokenizer

    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


def chat_local(messages: list[dict], temperature: float = 0.7, max_tokens: int = 300) -> str:
    """
    Generate response from fine-tuned local model.

    Args:
        messages: List of message dicts with 'role' and 'content'
        temperature: Sampling temperature (0.0-1.0)
        max_tokens: Maximum tokens to generate

    Returns:
        Generated text response
    """
    import torch

    model, tokenizer = get_local_model()

    try:
        # Build simple prompt without apply_chat_template to avoid echo
        prompt = ""
        for msg in messages:
            if msg["role"] == "system":
                prompt += f"{msg['content']}\n\n"
            elif msg["role"] == "user":
                prompt += f"User: {msg['content']}\n\nAssistant:"

        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        # Generate with inference mode optimization
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=0.95,
                do_sample=True,
                return_dict_in_generate=True,
            )

        # Decode - only get the new tokens generated (skip the input)
        input_length = inputs["input_ids"].shape[-1]
        generated_tokens = outputs.sequences[0][input_length:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return response.strip()

    except Exception as e:
        logger.error(f"Model generation error: {e}")
        raise
