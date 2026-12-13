import uuid
from src import llm_utils, tools
from src.brief import (build_insights, fmt_money, guard_outlook, hard_to_fill_support, leaked_field_names,
                       outlook_signals, salary_band, skill_label, ungrounded_numbers)
from src.stats import count_skills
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
    assert b["hiring_outlook"] == "Competitive" and b["recommendations"]["top_skills"] == ["Python"]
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
    assert any("failed validation" in n for n in r["brief"]["run_notes"])

def test_skill_display_comes_from_the_data_not_a_dictionary():
    rows = [["Power BI", "SQL"], ["power bi"], ["Power BI", "AI/ML"], ["sql"]]
    out = {r["skill"]: skill_label(r) for r in count_skills(rows)}
    assert out == {"power bi": "Power BI", "sql": "SQL", "ai/ml": "AI/ML"}   # most common original spelling wins


def test_known_seniority_signal():
    sig = outlook_signals(_stats(), {"distinct": 60, "top5_share": 14.7})
    assert sig["postings_with_known_seniority"] == 26      # 22 senior + 4 mid; the 42 unspecified are not counted

def test_seniority_signal_withheld_when_most_postings_do_not_state_it():
    emp = {"distinct": 60, "top5_share": 14.7}
    st = _stats(n=68)
    st["seniority"] = {"senior": 27, "unspecified": 38, "mid": 3}          # 30 of 68 known (< half)
    assert outlook_signals(st, emp)["senior_or_lead_pct_of_known_seniority"] is None
    st["seniority"] = {"senior": 30, "unspecified": 30, "mid": 8}          # 38 of 68 known (>= half)
    assert outlook_signals(st, emp)["senior_or_lead_pct_of_known_seniority"] == 78.9


def test_seniority_confidence_capped_when_coverage_under_half():
    st = _stats(n=68)
    st["seniority"] = {"senior": 27, "unspecified": 38, "mid": 3}          # 30 known, 90% consistent
    ins = {i.category: i for i in build_insights(st, "Bangalore", 30, {"distinct": 60, "top5_share": 14.7})}
    assert ins["seniority"].confidence == "Medium"


def test_leaked_field_names_detected():
    assert leaked_field_names("senior_or_lead_pct_of_known_seniority at 90.0%") == ["senior_or_lead_pct_of_known_seniority"]
    assert leaked_field_names("Demand is broad across 59 employers.") == []

def test_hard_to_fill_needs_two_supported_signals():
    emp_broad = {"distinct": 58, "top5_share": 16.9}
    st = _stats(n=65)
    st["retries_used"] = 0
    sig = outlook_signals(st, emp_broad)                       # seniority known for 26 of 65: signal withheld
    assert hard_to_fill_support(st, emp_broad, sig, 30, 2) == []
    st2 = _stats(n=12)
    st2["retries_used"] = 2
    st2["seniority"] = {"unspecified": 12}                      # no seniority information at all
    emp_tight = {"distinct": 5, "top5_share": 80.0}
    support = hard_to_fill_support(st2, emp_tight, outlook_signals(st2, emp_tight), 30, 2)
    assert len(support) == 2                                   # concentrated + thin after broadening


def test_guard_downgrades_unsupported_hard_to_fill_and_keeps_supported():
    emp = {"distinct": 58, "top5_share": 16.9}
    label, reason, note = guard_outlook("Hard to fill", "senior-heavy", [], emp)
    assert label == "Competitive" and "58" in reason and note
    label, reason, note = guard_outlook("Hard to fill", "scarce", ["a", "b"], emp)
    assert (label, reason, note) == ("Hard to fill", "scarce", None)
    assert guard_outlook("Competitive", "r", [], emp)[0] == "Competitive"


def test_llm_saying_hard_to_fill_is_overruled_when_data_does_not_support_it(monkeypatch):
    setup(monkeypatch)
    monkeypatch.setattr(tools, "_get", _many(120))             # 120 different employers: broad demand

    class Pessimist(FakeLLM):
        def with_structured_output(self, schema):
            if schema is BriefDraft:
                class X:
                    def invoke(_, m):
                        return BriefDraft(summary="Broad activity.", recommended_job_title="Software Engineer",
                                          top_skills=["python"], hiring_outlook="Hard to fill", outlook_reason="Seems scarce.")
                return X()
            return super().with_structured_output(schema)
    monkeypatch.setattr(llm_utils, "get_llm", lambda *a, **k: Pessimist())
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    b = g.invoke({"request": {"role": "Software Engineer", "location": "Texas"}}, cfg)["brief"]
    assert b["hiring_outlook"] == "Competitive"
    assert any("Outlook adjusted" in n for n in b["run_notes"])