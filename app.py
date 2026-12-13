"""Streamlit UI for the Talent Market Scout agent. Handles both human-in-the-loop pauses."""
import json
import uuid

import streamlit as st
from langgraph.types import Command

from src.graph import build_graph
from src.render import render_markdown

st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

ss = st.session_state
ss.setdefault("graph", build_graph())      # one graph + MemorySaver per browser session
ss.setdefault("stage", "form")             # form -> clarify | plan (paused) -> done
ss.setdefault("round", 0)                  # makes widget keys unique across pauses
ss.setdefault("error", None)


def run(graph_input):
    """Invoke or resume the graph on this session's thread and move to the next stage."""
    cfg = {"configurable": {"thread_id": ss.thread_id}, "max_concurrency": 4}
    try:
        with st.spinner("Agent working: fetching postings, analysing, writing the brief..."):
            res = ss.graph.invoke(graph_input, cfg)
    except Exception as e:
        ss.error, ss.stage = f"{type(e).__name__}: {e}", "form"
        return
    ss.round += 1
    interrupts = res.get("__interrupt__")
    if interrupts:                                   # graph is paused, waiting for the user
        ss.pending = interrupts[0].value
        ss.stage = "plan" if "plan" in ss.pending else "clarify"
    else:
        ss.result, ss.stage = res, "done"


def show(md: str):
    st.markdown(md.replace("$", "\\$"))              # stop Streamlit treating $...$ as LaTeX


st.title("🧭 Talent Market Scout")
st.caption("A human-in-the-loop agent (LangGraph) that turns a hiring request into an evidence-backed market brief.")

if ss.error:
    st.error(f"The run failed: {ss.error}")

# ---------------- stage: request form ----------------
if ss.stage == "form":
    with st.form("request"):
        c1, c2 = st.columns(2)
        role = c1.text_input("Role *", placeholder="e.g. Data Analyst")
        location = c2.text_input("Location *", placeholder="e.g. Bangalore")
        c3, c4, c5 = st.columns(3)
        seniority = c3.text_input("Seniority (optional)")
        remote = c4.selectbox("Work mode (optional)", ["", "remote", "on-site", "hybrid"])
        currency = c5.text_input("Currency (optional)", placeholder="e.g. INR")
        review = st.checkbox("Let me review the search plan before postings are fetched")
        go = st.form_submit_button("Build market brief", type="primary")
    st.caption("Each run uses roughly 3-9 jobs-API calls (responses are cached) and a few LLM calls.")
    if go:
        if not role.strip() or not location.strip():
            st.warning("Please enter both a role and a location.")
        else:
            ss.error, ss.thread_id = None, str(uuid.uuid4())
            req = {"role": role, "location": location, "seniority": seniority, "remote": remote, "currency": currency}
            run({"request": {k: v for k, v in req.items() if v}, "review_plan": review})
            st.rerun()

# ---------------- stage: pause 1, clarifying questions ----------------
elif ss.stage == "clarify":
    st.info("⏸️ The agent paused: your request is ambiguous. Answer these to continue.")
    qs = ss.pending["questions"]
    with st.form("clarify"):
        answers = [st.text_input(q, key=f"ans_{ss.round}_{i}") for i, q in enumerate(qs)]
        ok = st.form_submit_button("Continue", type="primary")
    if ok:
        run(Command(resume=[a.strip() or "(no answer)" for a in answers]))
        st.rerun()

# ---------------- stage: pause 2, review the search plan ----------------
elif ss.stage == "plan":
    st.info("⏸️ Review the search plan. Edit anything, then approve to fetch postings.")
    plan = ss.pending["plan"]
    for a in plan.get("assumptions", []):
        st.caption(f"Assumption: {a}")
    with st.form("plan"):
        titles = st.text_area("Job titles to search (one per line)", "\n".join(plan["titles"]))
        c1, c2, c3, c4 = st.columns(4)
        location = c1.text_input("Location (blank = whole country)", plan["location"])
        country = c2.text_input("Country code", plan["country"])
        days = c3.number_input("Max posting age (days)", 1, 365, int(plan["max_days_old"]))
        target = c4.number_input("Target postings", 10, 500, int(plan["target_postings"]))
        ok = st.form_submit_button("Approve and fetch", type="primary")
    if ok:
        edited = {**plan, "titles": [t.strip() for t in titles.splitlines() if t.strip()] or plan["titles"],
                  "location": location.strip(), "country": country.strip().lower() or plan["country"],
                  "max_days_old": int(days), "target_postings": int(target)}
        run(Command(resume={"plan": edited}))
        st.rerun()

# ---------------- stage: result ----------------
elif ss.stage == "done":
    res = ss.result
    brief = res.get("brief")
    if brief:
        show(render_markdown(brief))
        c1, c2 = st.columns(2)
        c1.download_button("Download brief (JSON)", json.dumps(brief, indent=2, default=str), "brief.json", "application/json")
        c2.download_button("Download brief (Markdown)", render_markdown(brief), "brief.md", "text/markdown")
        with st.expander("Computed statistics behind every number"):
            st.json(brief["evidence"]["stats"])
    else:
        st.warning("No brief was produced.")
        st.write(res.get("run_notes", []))
    if st.button("Start a new request"):
        ss.stage, ss.error = "form", None
        st.rerun()