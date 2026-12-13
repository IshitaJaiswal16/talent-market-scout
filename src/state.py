"""Typed graph state. Every field is explained so you can defend it in the interview."""
import operator
from typing import Annotated, TypedDict


class HiringRequest(TypedDict, total=False):
    role: str
    location: str
    seniority: str   # optional
    remote: str      # optional: remote | on-site | hybrid
    currency: str    # optional


class AgentState(TypedDict, total=False):
    request: HiringRequest                                   # what the user asked (normalised by intake)
    clarifications: Annotated[list[dict], operator.add]      # [{question, answer}], APPENDED across rounds (reducer)
    clarify_rounds: int                                      # loop guard: how many times we paused
    needs_clarification: bool                                # set by check_clarity; drives the conditional edge
    pending_questions: list[str]                             # 1-3 questions shown to the user during the pause
    search_plan: dict                                        # SearchPlan (titles, location, country, days, target)
    postings: list[dict]                                     # deduped, normalised postings
    relevant_postings: list[dict]                            # postings that pass the title relevance filter
    extractions: Annotated[list[dict], operator.add]         # per-posting LLM extractions; reducer merges parallel Send batches
    stats: dict                                              # computed demand / pay / skills numbers (pure Python)
    brief: dict                                              # final MarketBrief (model_dump)
    review_plan: bool                                        # UI flag: pause so the user can approve/edit the search plan
    retry_count: int                                         # broaden attempts used (max 2) - Phase 2
    run_notes: Annotated[list[str], operator.add]            # assumptions, warnings, failures; surfaces in the brief
