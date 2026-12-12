"""LLM factory. Provider and model come from .env so you can swap without code changes."""
import os
from dotenv import load_dotenv

load_dotenv()


def get_llm(model: str | None = None, temperature: float = 0.0):
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            temperature=temperature,
            max_retries=4,
        )
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=temperature,
            max_retries=4,
        )
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
