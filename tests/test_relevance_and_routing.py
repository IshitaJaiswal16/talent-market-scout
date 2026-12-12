import uuid
from src import nodes, tools
from src.graph import build_graph
from src.nodes import broaden_search, route_after_filter
from src.relevance import is_relevant
from tests.test_flow_mocked import fake_get, setup


def test_relevance():
    v = ["Software Engineer", "Software Developer"]
    assert is_relevant("Senior Software Engineer", v)
    assert is_relevant("Software Engineering Lead", v)
    assert not is_relevant("Civil Engineer", v)
    assert not is_relevant("Software Engineering Supervisor", v)
    assert not is_relevant("Software Engineering Manager", v)
    assert not is_relevant("Software Engineering Intern", v)
    assert is_relevant("Software Engineering Intern", ["Software Engineering Intern"])
    assert is_relevant("Data Analytics Lead", ["Data Analyst"])


def test_broaden_ladder():
    plan = {"titles": ["Senior Data Analyst", "Data Analyst"], "location": "Bangalore", "country": "in",
            "max_days_old": 30, "target_postings": 100}
    s1 = broaden_search({"search_plan": plan, "retry_count": 0})
    assert s1["retry_count"] == 1 and s1["search_plan"]["titles"] == ["Data Analyst"]
    assert s1["search_plan"]["max_days_old"] == 60 and s1["search_plan"]["location"] == "Bangalore"
    s2 = broaden_search({"search_plan": s1["search_plan"], "retry_count": 1})
    assert s2["retry_count"] == 2 and s2["search_plan"]["location"] == "" and s2["search_plan"]["max_days_old"] == 90


def test_router():
    assert route_after_filter({"relevant_postings": [1] * 30, "retry_count": 0}) == "analyse"
    assert route_after_filter({"relevant_postings": [1] * 5, "retry_count": 0}) == "broaden_search"
    assert route_after_filter({"relevant_postings": [1] * 5, "retry_count": 2}) == "analyse"


def test_broaden_loop_stops_after_two_retries(monkeypatch):
    setup(monkeypatch)
    calls = []
    monkeypatch.setattr(tools, "_get", lambda url, params, **kw: (calls.append(params), fake_get(url, params))[1])
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    r = g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg)
    assert r["retry_count"] == 2
    assert len(calls) == 3            # 1 initial fetch + 2 retries, one tool call each (fake LLM)
    assert any("Broadening" in n for n in r["run_notes"])