"""Graph nodes and routers. Nodes return PARTIAL state updates; reducers merge list fields."""
import json
import re
from collections import Counter
from datetime import datetime, timezone
from math import ceil

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send, interrupt

from src.brief import (build_insights, employer_info, fallback_draft, guard_outlook, hard_to_fill_support,
                       leaked_field_names, outlook_signals, salary_band, skill_label, ungrounded_numbers)
from src.config import get_llm
from src.llm_utils import structured_invoke
from src.prompts import BRIEF_SYSTEM, CLARITY_SYSTEM, EXTRACT_SYSTEM, FETCH_SYSTEM, PLAN_SYSTEM
from src.relevance import SENIORITY_WORDS
from src.relevance import filter_relevant as _filter_relevant
from src.schemas import BatchExtraction, BriefDraft, ClarityCheck, MarketBrief, Recommendations, SearchPlan
from src.stats import compute_stats, normalise_skill, verified_stated_salary
from src.tools import search_jobs

MAX_CLARIFY_ROUNDS = 2
MIN_RELEVANT = 30       # fewer relevant postings than this -> broaden
MAX_RETRIES = 2         # spec: broaden at most twice
MAX_TOOL_CALLS = 3      # per fetch; protects the Adzuna quota
BATCH_SIZE = 50         # postings per LLM extraction call (>200 postings => 5+ batches)
DESC_CHARS = 700        # description characters sent per posting

CURRENCY_BY_COUNTRY = {"in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD", "sg": "SGD", "nz": "NZD",
                       "de": "EUR", "fr": "EUR", "es": "EUR", "it": "EUR", "nl": "EUR", "at": "EUR", "be": "EUR",
                       "br": "BRL", "mx": "MXN", "pl": "PLN", "za": "ZAR", "ch": "CHF"}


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


def route_after_plan(state) -> str:
    """Conditional edge #3 (optional pause): review the plan only if the user asked to."""
    return "approve_plan" if state.get("review_plan") else "fetch_postings"


def approve_plan(state):
    """Second human-in-the-loop pause. Resume value: {"plan": {...possibly edited fields...}}.
    Code before interrupt() stays side-effect free because this node re-runs from the top on resume."""
    plan = state["search_plan"]
    decision = interrupt({"plan": plan})
    edited = decision.get("plan") if isinstance(decision, dict) else None
    if edited and edited != plan:
        try:
            new_plan = SearchPlan(**{**plan, **edited}).model_dump()    # validate the user's edits
        except Exception as e:
            return {"run_notes": [f"Edited search plan was invalid ({e.__class__.__name__}); original plan kept."]}
        return {"search_plan": new_plan, "run_notes": [f"User edited the search plan: {edited}"]}
    return {"run_notes": ["User approved the search plan as proposed."]}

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

    for call in calls[:MAX_TOOL_CALLS]:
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

# ---------- relevance + routing decision #2 ----------
def filter_relevant_postings(state):
    allp = state["postings"]
    rel = _filter_relevant(allp, state["search_plan"]["titles"])
    return {
        "relevant_postings": rel,
        "run_notes": [f"Relevance filter kept {len(rel)} of {len(allp)} postings ({len(allp) - len(rel)} off-role dropped)."],
    }


def route_after_filter(state) -> str:
    """Conditional edge #2: enough postings, or fetch again (at most MAX_RETRIES times)."""
    if len(state.get("relevant_postings", [])) >= MIN_RELEVANT:
        return "analyse"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "analyse"          # retries used up: continue with what we have (brief must say so)
    return "broaden_search"


def _strip_seniority(title: str) -> str:
    words = [w for w in title.split() if w.lower().strip(".") not in SENIORITY_WORDS]
    return " ".join(words) or title


def broaden_search(state):
    """Deterministic, auditable broadening ladder (no LLM): cheap, predictable, easy to explain."""
    n = state.get("retry_count", 0) + 1
    plan = dict(state["search_plan"])
    notes = []
    stripped = list(dict.fromkeys(_strip_seniority(t) for t in plan["titles"]))
    if stripped != plan["titles"]:
        notes.append(f"Broadening {n}/{MAX_RETRIES}: removed seniority words from titles -> {stripped}")
        plan["titles"] = stripped
    if n == 1:
        plan["max_days_old"] = max(plan["max_days_old"], 60)
        notes.append(f"Broadening 1/{MAX_RETRIES}: date range widened to {plan['max_days_old']} days.")
    else:
        plan["max_days_old"] = max(plan["max_days_old"], 90)
        if plan.get("location"):
            notes.append(f"Broadening {n}/{MAX_RETRIES}: location {plan['location']!r} widened to country-wide; "
                         f"date range {plan['max_days_old']} days.")
            plan["location"] = ""
    return {"search_plan": plan, "retry_count": n, "run_notes": notes}

# ---------- Step 4: analysis (map-reduce with Send) ----------
def dispatch(state):
    n = len(state.get("relevant_postings", []))
    notes = [f"Analysing {n} relevant postings in {ceil(n / BATCH_SIZE)} batch(es) of up to {BATCH_SIZE}."]
    if n < MIN_RELEVANT:
        notes.append(f"Only {n} relevant postings after {state.get('retry_count', 0)} broadening attempt(s); "
                     f"continuing with what was found.")
    return {"run_notes": notes}


def fan_out(state):
    """Routing function that returns Send objects: one parallel analyse_batch per batch."""
    rel = state.get("relevant_postings", [])
    if not rel:
        return "compute_stats"          # nothing to analyse; still produce stats (and an honest brief)
    batches = [rel[i:i + BATCH_SIZE] for i in range(0, len(rel), BATCH_SIZE)]
    return [Send("analyse_batch", {"batch": b, "batch_no": i + 1, "n_batches": len(batches)})
            for i, b in enumerate(batches)]


def analyse_batch(payload):
    """Runs once per batch, in parallel. Receives the Send payload (not the full state)."""
    batch, no = payload["batch"], payload["batch_no"]
    compact = [{"id": p["id"], "title": p["title"], "text": (p.get("description") or "")[:DESC_CHARS]} for p in batch]
    try:
        out = structured_invoke(BatchExtraction, [SystemMessage(EXTRACT_SYSTEM), HumanMessage(json.dumps(compact))])
    except Exception as e:                      # one failed batch must not kill the run
        return {"extractions": [], "run_notes": [f"Batch {no}: extraction failed ({e}); {len(batch)} postings "
                                                 f"excluded from skill analysis."]}
    valid_ids, seen, items = {p["id"] for p in batch}, set(), []
    for it in out.items:
        if it.id in valid_ids and it.id not in seen:   # drop hallucinated or duplicate ids
            seen.add(it.id)
            items.append(it.model_dump())
    notes = []
    if len(items) < len(batch):
        notes.append(f"Batch {no}: {len(batch) - len(items)} of {len(batch)} postings missing from model output.")
    return {"extractions": items, "run_notes": notes}


def compute_stats_node(state):
    """The 'reduce' step. Every number in the brief comes from here, computed in Python."""
    rel = state.get("relevant_postings", [])
    ex = {e["id"]: e for e in state.get("extractions", [])}
    plan = state.get("search_plan", {})
    currency = CURRENCY_BY_COUNTRY.get(plan.get("country", "us"), "local currency")

    enriched, analysed, recovered = [], [], 0
    for p in rel:
        q, e = dict(p), ex.get(p["id"])
        has_real_salary = (not p.get("salary_is_predicted")) and (p.get("salary_min") or p.get("salary_max"))
        if e and not has_real_salary:
            s = verified_stated_salary(e, p.get("description", ""), currency)
            if s:                                # stated in the text AND verified literally present
                q.update(s)
                q["salary_is_predicted"] = False
                recovered += 1
        if e:
            analysed.append(e)
        enriched.append(q)

    stats = compute_stats(enriched, [e["skills"] for e in analysed])
    stats.update({
        "currency": currency, "salary_period": "annual",
        "n_fetched_unique": len(state.get("postings", [])), "n_relevant": len(rel), "n_analysed": len(analysed),
        "n_salary_recovered_from_text": recovered, "retries_used": state.get("retry_count", 0),
        "remote": dict(Counter(e["remote"] for e in analysed)),
        "seniority": dict(Counter(e["seniority"] for e in analysed)),
    })
    sal = stats["salary"]
    notes = [f"Stats on {len(rel)} relevant postings ({len(analysed)} analysed for skills). Pay disclosed in "
             f"{sal['n_disclosed']} ({sal['pct_disclosed']}%); {sal['n_predicted_excluded']} Adzuna-predicted salaries "
             f"excluded; {recovered} salary figure(s) recovered from posting text"]
    asked = (state.get("request", {}).get("currency") or "").upper()
    if len(asked) == 3 and asked != currency:
        notes.append(f"Requested currency {asked}, but figures are in {currency}: no FX conversion is performed.")
    return {"stats": stats, "run_notes": notes}

# ---------- Step 5: structured brief ----------
def write_brief(state):
    """LLM writes only narrative (BriefDraft). Numbers, confidence tags, salary band and run notes come from code."""
    stats, plan, req = state["stats"], state.get("search_plan", {}), state.get("request", {})
    rel = state.get("relevant_postings", [])
    role = req.get("role", "")
    location = plan.get("location") or f"{req.get('location', '')} (broadened to country-wide)"

    emp = employer_info(rel)
    insights = build_insights(stats, location, plan.get("max_days_old", 30), emp)
    band, signals = salary_band(stats), outlook_signals(stats, emp)
    support = hard_to_fill_support(stats, emp, signals, MIN_RELEVANT, MAX_RETRIES)
    titles = plan.get("titles", [])
    labels = {r["skill"]: skill_label(r) for r in stats["skills"]}
    facts = {"role": role, "location": location, "search_titles": titles, "currency": stats["currency"],
             "insights": [i.text for i in insights], "recommended_salary_band": band,
             "skills_available": list(labels.values()), "signals": signals,
             "supported_scarcity_signals": support}
    allowed = " ".join(facts["insights"]) + " " + band + " " + " ".join(str(v) for v in signals.values()) \
        + f" {plan.get('max_days_old', 30)} " + " ".join(titles)+ " " + " ".join(support)
    notes, draft, feedback, problems = [], None, "", []
    for _ in range(2):
        try:
            d = structured_invoke(BriefDraft, [SystemMessage(BRIEF_SYSTEM), HumanMessage(json.dumps(facts) + feedback)])
        except Exception as e:
            notes.append(f"Brief narrative: LLM failed ({e}); deterministic fallback used.")
            break
        text = d.summary + " " + d.outlook_reason
        bad, leaks = ungrounded_numbers(text, allowed), leaked_field_names(text)
        if not bad and not leaks:
            draft = d
            break
        problems = ([f"numbers not in the evidence {bad}"] if bad else []) + \
                   ([f"raw field names {leaks}"] if leaks else [])
        feedback = ("\nYour previous answer had problems: " + "; ".join(problems) +
                    ". Rewrite in plain English using ONLY numbers from the facts.")
    else:
        notes.append(f"Brief narrative: LLM output failed validation ({'; '.join(problems)}); deterministic fallback used.")

    if draft is None:
        draft = fallback_draft(insights, role, titles, stats["skills"])

    avail = {s["skill"] for s in stats["skills"]}
    skills = [s for s in dict.fromkeys(normalise_skill(x) for x in draft.top_skills) if s in avail][:5]
    if len(skills) < min(3, len(avail)):
        skills = [s["skill"] for s in stats["skills"][:5]]
    title = draft.recommended_job_title.strip()[:80] or (titles[0] if titles else role)

    outlook, reason, note = guard_outlook(draft.hiring_outlook, draft.outlook_reason.strip(), support, emp)
    if note:
        notes.append(note)

    qa = [f"Asked: {c['question']} | Answered: {c['answer']}" for c in state.get("clarifications", [])] \
        or ["No clarifying questions were needed."]
    run_notes = qa + [
        f"Postings: {stats['n_fetched_unique']} unique fetched, {stats['n_relevant']} relevant, "
        f"{stats['n_analysed']} analysed for skills.",
        "Skill counts come from the description text Adzuna returns, which may be truncated: treat them as lower bounds.",
        "Hiring outlook is a proxy from posting patterns; no supply-side (candidate) data was available.",
    ] + state.get("run_notes", []) + notes

    brief = MarketBrief(
        role=role, location=location, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=draft.summary.strip(), insights=insights,
        recommendations=Recommendations(job_title=title, salary_band=band, top_skills=[labels[x] for x in skills]),
        hiring_outlook=outlook, outlook_reason=reason, run_notes=run_notes,
        evidence={"stats": stats, "sample_postings": [
            {"title": p["title"], "company": p["company"], "url": p.get("url")} for p in rel[:5]]})
    return {"brief": brief.model_dump()}