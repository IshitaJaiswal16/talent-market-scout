import uuid
from src import llm_utils, tools
from src.brief import build_insights, fmt_money, salary_band, ungrounded_numbers
from src.graph import build_graph
from src.render import render_markdown
from src.schemas import BriefDraft
from tests.test_analysis import _many
from tests.test_flow_mocked import FakeLLM, setup


def _stats(n=68, disclosed=7, top=5):
    return {"currency": "INR", "n_relevant": n, "n_analysed": n,
            "recency": {"median_age_days": 8.0, "pct_last_7_days": 47.1},
            "top_employers": [{"employer": "Acme", "postings": 3, "share": 0.044}],
            "salary": {"n_disclosed": disclosed, "pct_disclosed": 10.3, "n_predicted_excluded": 0,
                       "median": 1450000, "p25": 1100000, "p75": 1550000},
            "skills": [{"skill": "sql", "postings": top, "share": round(top / n, 3)}],
            "seniority": {"senior": 22, "unspecified": 42, "mid": 4}, "remote": {"unspecified": 65, "onsite": 3}}


def test_fmt_money():
    assert fmt_money(1450000, "INR") == "INR 14.5 lakh"
    assert fmt_money(110000, "USD") == "USD 110,000"


def test_ungrounded_numbers():
    allowed = "Median INR 14.5 lakh across 7 postings, 10.3% disclose"
    assert ungrounded_numbers("Median is INR 14.5 lakh from 7 postings", allowed) == []
    assert ungrounded_numbers("About 20 postings pay INR 14.5 lakh", allowed) == [20.0]


def test_confidence_comes_from_code_and_is_honest():
    ins = {i.category: i for i in build_insights(_stats(), "Bangalore", 30, {"distinct": 60, "top5_share": 14.7})}
    assert ins["demand"].confidence == "High"           # 68 postings
    assert ins["compensation"].confidence == "Low"      # only 7 disclose pay
    assert ins["skills"].confidence == "Low"            # top skill in 5 postings


def test_salary_band_thresholds():
    assert "Insufficient" in salary_band(_stats(disclosed=2))
    assert "directional only" in salary_band(_stats(disclosed=7))
    assert "directional" not in salary_band(_stats(disclosed=12))


def test_full_run_produces_brief_and_markdown(monkeypatch):
    setup(monkeypatch)
    monkeypatch.setattr(tools, "_get", _many(120))
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    r = g.invoke({"request": {"role": "Software Engineer", "location": "Texas"}}, cfg)
    b = r["brief"]
    assert b["hiring_outlook"] == "Competitive" and b["recommendations"]["top_skills"] == ["python"]
    assert {i["category"] for i in b["insights"]} >= {"demand", "compensation", "skills"}
    assert all(i["confidence"] in ("High", "Medium", "Low") for i in b["insights"])
    md = render_markdown(b)
    assert "## Hiring outlook" in md and "High confidence, 120 postings" in md


def test_llm_inventing_numbers_triggers_fallback(monkeypatch):
    setup(monkeypatch)
    monkeypatch.setattr(tools, "_get", _many(60))

    class BadNumbers(FakeLLM):
        def with_structured_output(self, schema):
            if schema is BriefDraft:
                class X:
                    def invoke(_, m):
                        return BriefDraft(summary="There are 999 postings.", recommended_job_title="X",
                                          top_skills=["python"], hiring_outlook="Hard to fill", outlook_reason="r")
                return X()
            return super().with_structured_output(schema)
    monkeypatch.setattr(llm_utils, "get_llm", lambda *a, **k: BadNumbers())
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    r = g.invoke({"request": {"role": "Software Engineer", "location": "Texas"}}, cfg)
    assert r["brief"]["hiring_outlook"] == "Competitive"            # fallback, not the invented "Hard to fill"
    assert "999" not in r["brief"]["summary"]
    assert any("not found in the evidence" in n for n in r["brief"]["run_notes"])