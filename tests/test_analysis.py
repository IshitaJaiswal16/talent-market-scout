import uuid
from src import llm_utils, tools
from src.graph import build_graph
from src.nodes import fan_out
from src.stats import number_in_text, verified_stated_salary
from tests.test_flow_mocked import setup


def test_number_in_text():
    assert number_in_text("Pay: $100,000 - $120,000 per year", 100000)
    assert number_in_text("up to 50k", 50000)
    assert not number_in_text("salary 1000000", 100000)     # must not match inside a longer number
    assert not number_in_text("competitive salary", 80000)


def test_stated_salary_must_be_verified_and_in_local_currency():
    e = {"stated_salary_min": 100000, "stated_salary_max": 120000, "stated_salary_period": "year", "stated_currency": "USD"}
    assert verified_stated_salary(e, "Pay $100,000 to $120,000", "USD")["salary_max"] == 120000
    assert verified_stated_salary(e, "Pay $100,000 to $130,000", "USD") is None   # 120000 not in text
    assert verified_stated_salary(e, "Pay $100,000 to $120,000", "INR") is None   # currency mismatch


def test_fan_out():
    assert fan_out({"relevant_postings": []}) == "compute_stats"
    assert len(fan_out({"relevant_postings": [{"id": str(i)} for i in range(120)]})) == 3   # 50 + 50 + 20


def _many(n):
    def get(url, params, **kw):
        return {"count": n, "results": [
            {"id": str(i), "title": "Software Engineer", "company": {"display_name": f"Co{i}"},
             "location": {"display_name": "Austin"}, "salary_is_predicted": "0",
             **({"salary_min": 100000, "salary_max": 120000} if i % 2 == 0 else {}),
             "description": "python", "created": "2026-12-01", "redirect_url": "u"} for i in range(n)]}, None
    return get


def test_large_run_batches_and_computes_stats(monkeypatch):
    setup(monkeypatch)
    monkeypatch.setattr(tools, "_get", _many(120))
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    r = g.invoke({"request": {"role": "Software Engineer", "location": "Texas"}}, cfg)
    s = r["stats"]
    assert r["retry_count"] == 0 and s["n_relevant"] == 120 and s["n_analysed"] == 120
    assert len(r["extractions"]) == 120                       # 3 parallel batches merged by the reducer
    assert s["skills"][0] == {"skill": "python", "postings": 120, "share": 1.0}   # Python+python3 counted once
    assert s["salary"]["n_disclosed"] == 60 and s["salary"]["pct_disclosed"] == 50.0
    assert s["salary"]["median"] == 110000 and s["currency"] == "USD"


def test_failed_batches_do_not_crash(monkeypatch):
    setup(monkeypatch)
    monkeypatch.setattr(tools, "_get", _many(60))

    class Boom:
        def with_structured_output(self, schema):
            class X:
                def invoke(_, m): raise RuntimeError("429")
            return X()
    monkeypatch.setattr(llm_utils, "get_llm", lambda *a, **k: Boom())
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    r = g.invoke({"request": {"role": "Software Engineer", "location": "Texas"}}, cfg)
    assert r["stats"]["n_analysed"] == 0 and r["stats"]["n_relevant"] == 60
    assert any("extraction failed" in n for n in r["run_notes"])
    assert r["brief"]["hiring_outlook"] == "Competitive"      # brief still produced, via fallback