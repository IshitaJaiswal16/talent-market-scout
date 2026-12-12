"""Pydantic models used for structured LLM output."""
from pydantic import BaseModel, Field
from typing import Literal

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

class PostingExtraction(BaseModel):
    id: str = Field(description="Copy the posting id exactly as given.")
    skills: list[str] = Field(default_factory=list, description="Concrete skills/tools/technologies named in the text, max 12.")
    remote: Literal["remote", "hybrid", "onsite", "unspecified"] = "unspecified"
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unspecified"] = "unspecified"
    stated_salary_min: float | None = Field(default=None, description="Only if a pay figure is written in the text.")
    stated_salary_max: float | None = None
    stated_salary_period: Literal["hour", "month", "year"] | None = None
    stated_currency: str | None = Field(default=None, description="ISO code if stated, e.g. INR, USD.")


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class Insight(BaseModel):
    text: str
    confidence: Confidence
    n_postings: int = Field(description="Number of postings the finding is based on.")
    category: Literal["demand", "employers", "compensation", "skills", "seniority", "remote"]


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    top_skills: list[str]


class BriefDraft(BaseModel):
    """The ONLY parts the LLM writes. Everything numeric in the final brief is computed in code."""
    summary: str = Field(description="2-3 sentences on the market for this role and location. Use ONLY numbers in the facts.")
    recommended_job_title: str
    top_skills: list[str] = Field(description="3-5 skills chosen ONLY from skills_available, most important first.")
    hiring_outlook: Outlook
    outlook_reason: str = Field(description="One sentence, max 30 words, citing signals. Use ONLY numbers in the facts.")


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    outlook_reason: str
    run_notes: list[str]
    evidence: dict