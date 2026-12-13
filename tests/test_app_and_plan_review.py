import pathlib
import uuid

import pytest
from langgraph.types import Command

from src.graph import build_graph
from tests.test_flow_mocked import setup

APP = str(pathlib.Path(__file__).resolve().parent.parent / "app.py")


def test_plan_review_pause_and_edit(monkeypatch):
    setup(monkeypatch)
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    r = g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}, "review_plan": True}, cfg)
    plan = r["__interrupt__"][0].value["plan"]                    # paused BEFORE fetching: no postings yet
    assert plan["titles"] and not r.get("postings")
    r = g.invoke(Command(resume={"plan": {**plan, "titles": ["software engineer", "backend engineer"], "max_days_old": 14}}), cfg)
    assert r["search_plan"]["titles"] == ["software engineer", "backend engineer"] and r["search_plan"]["max_days_old"] >= 14
    assert any("User edited the search plan" in n for n in r["run_notes"]) and r["brief"]


def test_plan_review_approve_unchanged_and_invalid_edit(monkeypatch):
    setup(monkeypatch)
    g = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    r = g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}, "review_plan": True}, cfg)
    plan = r["__interrupt__"][0].value["plan"]
    r = g.invoke(Command(resume={"plan": plan}), cfg)
    assert any("approved" in n for n in r["run_notes"])
    cfg2 = {"configurable": {"thread_id": str(uuid.uuid4())}}
    g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}, "review_plan": True}, cfg2)
    r = g.invoke(Command(resume={"plan": {**plan, "max_days_old": "not a number"}}), cfg2)
    assert any("invalid" in n for n in r["run_notes"]) and r["brief"]      # bad edit must not crash the run


def test_no_plan_pause_by_default(monkeypatch):
    setup(monkeypatch)
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    r = g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg)
    assert not r.get("__interrupt__") and r["brief"]


def test_streamlit_ui_pause_and_resume(monkeypatch):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    setup(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].input("Engineer")
    at.text_input[1].input("Texas")
    at.button[0].click().run()
    assert at.session_state["stage"] == "clarify"                 # UI shows the paused questions
    assert len(at.text_input) == 2
    at.text_input[0].input("Software")
    at.text_input[1].input("Whole state")
    at.button[0].click().run()
    assert at.session_state["stage"] == "done"
    assert at.session_state["result"]["brief"]["hiring_outlook"] in ("Favourable", "Competitive", "Hard to fill")
    assert not at.exception