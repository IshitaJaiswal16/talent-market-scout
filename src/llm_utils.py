from src.config import get_fallback_llm, get_llm


def structured_invoke(schema, messages, tries_per_model: int = 2):
    """Structured output with retry, then fallback model. Raises RuntimeError only if everything fails."""
    errors = []
    for factory in (get_llm, get_fallback_llm):
        llm = factory()
        if llm is None:
            continue
        for _ in range(tries_per_model):
            try:
                out = llm.with_structured_output(schema).invoke(messages)
                if out is not None:
                    return out
                errors.append("empty output")
            except Exception as e:
                errors.append(type(e).__name__)
    raise RuntimeError(f"structured output failed: {errors}")