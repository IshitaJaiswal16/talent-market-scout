"""Pydantic models used for structured LLM output."""
from pydantic import BaseModel, Field


class ClarityCheck(BaseModel):
    is_clear: bool = Field(description="True if role AND location are specific enough to search.")
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 targeted clarifying questions. Empty if is_clear is true.",
    )


class SearchPlan(BaseModel):
    titles: list[str] = Field(description="2-4 job title variants to search, most specific first.")
    location: str = Field(description="Location string for the jobs API, e.g. 'Bangalore' or 'Texas'.")
    country: str = Field(description="Adzuna country code, lowercase: gb us at au be br ca ch de es fr in it mx nl nz pl sg za")
    max_days_old: int = Field(default=30, description="Only postings newer than this many days.")
    target_postings: int = Field(default=100, description="How many postings to aim for in total.")
    assumptions: list[str] = Field(default_factory=list, description="Any assumptions made about the request.")
