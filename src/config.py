"""LLM factory. Provider and model come from .env so you can swap without code changes."""
import os
from dotenv import load_dotenv

load_dotenv()


def _build(provider: str, model: str | None = None):
    provider = provider.lower()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), max_retries=4)
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), max_retries=4)
    raise ValueError(f"Unknown LLM provider: {provider}")


def get_llm(model: str | None = None):
    return _build(os.getenv("LLM_PROVIDER", "gemini"), model)


def get_fallback_llm():
    """Optional second model, used only if the primary keeps failing. None if not configured."""
    provider = os.getenv("FALLBACK_PROVIDER", "").strip()
    return _build(provider, os.getenv("FALLBACK_MODEL") or None) if provider else None