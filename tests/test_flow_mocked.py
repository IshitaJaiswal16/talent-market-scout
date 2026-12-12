"""Offline tests: fake LLM + fake Adzuna. No API keys or network needed."""
import json
import uuid
from langchain_core.messages import AIMessage
from langgraph.types import Command

from src import llm_utils, nodes, tools
from src.graph import build_graph
from src.schemas import BatchExtraction, BriefDraft, ClarityCheck, PostingExtraction, SearchPlan


class FakeStructured:
    def __init__(self, schema): self.schema = schema
    def invoke(self, msgs):
        text = msgs[-1].content
        if self.schema is BatchExtraction:
            return BatchExtraction(items=[PostingExtraction(id=p["id"], skills=["Python", "python3"]) for p in json.loads(text)])
        if self.schema is BriefDraft:
            return BriefDraft(summary="Fake summary.", recommended_job_title="Software Engineer", top_skills=["python"],
                              hiring_outlook="Competitive", outlook_reason="Fake reason.")
        if self.schema is ClarityCheck:
            vague = '"role": "Engineer"' in text and '"answer"' not in text
            return ClarityCheck(is_clear=not vague, questions=["Which engineering discipline?", "Whole state or a city?"] if vague else [])
        return SearchPlan(titles=["software engineer"], location="Texas", country="us", assumptions=["whole state"])


class FakeLLM:
    def with_structured_output(self, schema): return FakeStructured(schema)
    def bind_tools(self, t):
        class B:
            def invoke(_, msgs):
                return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": "1", "type": "tool_call",
                                 "args": {"what": "software engineer", "where": "Texas", "country": "us"}}])
        return B()


def fake_get(url, params, **kw):
    return {"count": 3, "results": [
        {"id": "1", "title": "Software Engineer", "company": {"display_name": "Acme"}, "location": {"display_name": "Austin"}, "salary_min": 100000, "salary_max": 120000, "salary_is_predicted": "0", "description": "python", "created": "2026-12-01", "redirect_url": "u"},
        {"id": "2", "title": "Software  Engineer", "company": {"display_name": "ACME"}, "location": {"display_name": "Austin"}, "salary_is_predicted": "1", "description": "dup of 1", "created": "2026-12-02", "redirect_url": "u"},
        {"id": "3", "title": "Software Engineer II", "company": {"display_name": "Beta"}, "location": {"display_name": "Dallas"}, "description": "go", "created": "2026-12-03", "redirect_url": "u"},
    ]}, None


def setup(monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", lambda *a, **k: FakeLLM())
    monkeypatch.setattr(llm_utils, "get_llm", lambda *a, **k: FakeLLM())
    monkeypatch.setattr(llm_utils, "get_fallback_llm", lambda *a, **k: None)
    monkeypatch.setattr(tools, "_get", fake_get)
    monkeypatch.setenv("ADZUNA_USE_CACHE", "0")
    monkeypatch.setenv("LLM_RETRY_BACKOFF", "0")
    monkeypatch.setenv("ADZUNA_APP_ID", "x"); monkeypatch.setenv("ADZUNA_APP_KEY", "y")


def test_ambiguous_pauses_then_resumes(monkeypatch):
    setup(monkeypatch)
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    r = g.invoke({"request": {"role": "Engineer", "location": "Texas"}}, cfg)
    assert r["__interrupt__"][0].value["questions"]
    r = g.invoke(Command(resume=["Software", "Whole state"]), cfg)
    assert not r.get("__interrupt__")
    assert len(r["postings"]) == 2          # id 2 deduped against id 1
    assert len(r["clarifications"]) == 2


def test_clear_request_skips_pause(monkeypatch):
    setup(monkeypatch)
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    r = g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg)
    assert not r.get("__interrupt__") and r["postings"]