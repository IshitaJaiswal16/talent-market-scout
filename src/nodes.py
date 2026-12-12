"""Graph nodes and routers. Nodes return PARTIAL state updates; reducers merge list fields."""
import json
import re
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from src.config import get_llm
from src.prompts import CLARITY_SYSTEM, FETCH_SYSTEM, PLAN_SYSTEM
from src.schemas import ClarityCheck, SearchPlan
from src.tools import search_jobs

MAX_CLARIFY_ROUNDS = 2


# ---------- Step 1: intake ----------
def intake(state):
    req = {k: v.strip() for k, v in state["request"].items() if isinstance(v, str) and v.strip()}
    return {
        "request": req,
        "clarify_rounds": 0,
        "retry_count": 0,
        "postings": [],
        "run_notes": [f"Request received: {req}"],
    }


# ---------- Step 2: clarity check + human-in-the-loop pause ----------
def check_clarity(state):
    # Loop guard is plain Python on purpose: never trust the LLM to stop asking.
    if state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS:
        return {
            "needs_clarification": False,
            "run_notes": ["Clarification limit reached; proceeding with stated assumptions."],
        }
    llm = get_llm().with_structured_output(ClarityCheck)
    payload = {"request": state["request"], "clarifications": state.get("clarifications", [])}
    result = llm.invoke([SystemMessage(CLARITY_SYSTEM), HumanMessage(json.dumps(payload))])
    questions = [q.strip() for q in result.questions if q.strip()][:3]
    needs = (not result.is_clear) and bool(questions)
    return {"needs_clarification": needs, "pending_questions": questions if needs else []}


def route_after_clarity(state) -> str:
    """Conditional edge #1: clarify or skip."""
    return "clarify" if state.get("needs_clarification") else "plan_search"


def clarify(state):
    """PAUSES the graph. On resume, LangGraph re-runs this node from the top and interrupt()
    returns the value passed via Command(resume=...). Keep code BEFORE interrupt() side-effect free."""
    questions = state["pending_questions"]
    answers = interrupt({"questions": questions})
    if isinstance(answers, str):
        answers = [answers]
    pairs = [{"question": q, "answer": str(a)} for q, a in zip(questions, answers)]
    return {
        "clarifications": pairs,                      # reducer appends
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        "needs_clarification": False,
        "pending_questions": [],
    }


# ---------- Step 3: plan + fetch ----------
def plan_search(state):
    llm = get_llm().with_structured_output(SearchPlan)
    payload = {"request": state["request"], "clarifications": state.get("clarifications", [])}
    plan = llm.invoke([SystemMessage(PLAN_SYSTEM), HumanMessage(json.dumps(payload))])
    return {
        "search_plan": plan.model_dump(),
        "run_notes": [f"Assumption: {a}" for a in plan.assumptions] + [f"Search plan: {plan.titles} in {plan.location} ({plan.country})"],
    }


def _dedupe(postings: list[dict]) -> list[dict]:
    """Dedupe by id, then by normalised (title, company, location) - same job reposted on several boards."""
    seen_ids, seen_keys, out = set(), set(), []
    for p in postings:
        key = tuple(re.sub(r"\W+", " ", (p.get(f) or "").lower()).strip() for f in ("title", "company", "location"))
        if p["id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        out.append(p)
    return out


def fetch_postings(state):
    plan = state["search_plan"]
    notes, fetched = [], []

    llm = get_llm().bind_tools([search_jobs])
    ai = llm.invoke([SystemMessage(FETCH_SYSTEM), HumanMessage(json.dumps(plan))])
    calls = [c for c in (ai.tool_calls or []) if c["name"] == "search_jobs"]

    if not calls:  # model skipped the tool: deterministic fallback so the run does not die
        notes.append("Model made no tool calls; used default calls from the plan.")
        calls = [
            {"name": "search_jobs", "id": f"fallback-{i}", "type": "tool_call",
             "args": {"what": t, "where": plan["location"], "country": plan["country"],
                      "max_days_old": plan["max_days_old"]}}
            for i, t in enumerate(plan["titles"])
        ]

    for call in calls:
        try:
            msg = search_jobs.invoke(call)               # -> ToolMessage with .artifact
            if msg.artifact:
                fetched.extend(msg.artifact)
            else:
                notes.append(f"Tool call {call['args'].get('what')!r} returned nothing: {msg.content}")
        except Exception as e:                           # a bad tool call must not crash the graph
            notes.append(f"Tool call failed: {e}")

    merged = _dedupe(state.get("postings", []) + fetched)
    notes.append(f"Fetched {len(fetched)} raw postings, {len(merged)} unique after dedupe.")
    return {"postings": merged, "run_notes": notes}
