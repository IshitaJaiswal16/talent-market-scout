import os
import time

from src.config import get_fallback_llm, get_llm


def structured_invoke(schema, messages, tries_per_model: int = 2):
    """Structured output with retry + backoff, then fallback model. Raises RuntimeError only if everything fails."""
    errors = []
    for factory in (get_llm, get_fallback_llm):
        llm = factory()
        if llm is None:
            continue
        for attempt in range(tries_per_model):
            try:
                out = llm.with_structured_output(schema).invoke(messages)
                if out is not None:
                    return out
                errors.append("empty output")
            except Exception as e:
                errors.append(f"{type(e).__name__}: {str(e)[:160]}")
            if attempt < tries_per_model - 1:
                time.sleep(float(os.getenv("LLM_RETRY_BACKOFF", "3")) * (attempt + 1))
    raise RuntimeError(f"structured output failed: {errors}")