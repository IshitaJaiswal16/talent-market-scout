from datetime import datetime, timezone
from src.stats import (_percentile, confidence_tag, count_skills, recency_stats,
                       salary_stats, top_employers)


def P(mn, mx, pred=False):
    return {"salary_min": mn, "salary_max": mx, "salary_is_predicted": pred}


def test_skill_aliases_merge_and_count_once_per_posting():
    rows = [["Postgres", "PostgreSQL", "SQL"], ["postgresql"], ["Python", "python3"]]
    out = {r["skill"]: r["postings"] for r in count_skills(rows)}
    assert out["postgresql"] == 2   # both spellings in one posting count once
    assert out["python"] == 1


def test_predicted_salaries_excluded_and_pct_disclosed():
    s = salary_stats([P(100000, 120000), P(80000, 100000), P(150000, 150000, True), P(None, None)])
    assert s["n_disclosed"] == 2 and s["n_predicted_excluded"] == 1
    assert s["pct_disclosed"] == 50.0
    assert s["median"] == 100000    # midpoints 110000 and 90000


def test_hourly_converted_to_annual():
    s = salary_stats([P(40, 60)])
    assert s["median"] == 104000 and s["n_converted_hourly"] == 1


def test_no_salary_data_is_handled():
    s = salary_stats([P(None, None), P(None, None)])
    assert s["median"] is None and s["n_disclosed"] == 0 and s["pct_disclosed"] == 0.0


def test_percentile_interpolation():
    assert _percentile([10, 20, 30, 40], 0.25) == 17.5
    assert _percentile([10, 20, 30, 40], 0.75) == 32.5


def test_recency():
    today = datetime(2026, 12, 12, tzinfo=timezone.utc)
    ps = [{"created": "2026-12-10T00:00:00Z"}, {"created": "2026-11-01T00:00:00Z"}, {"created": None}]
    r = recency_stats(ps, today)
    assert r["n"] == 2 and r["median_age_days"] == 21.5 and r["pct_last_7_days"] == 50.0


def test_top_employers_ignores_unknown():
    ps = [{"company": "Acme"}, {"company": "Acme"}, {"company": "Unknown"}, {"company": "Beta"}]
    t = top_employers(ps)
    assert t[0] == {"employer": "Acme", "postings": 2, "share": 0.5}
    assert all(e["employer"] != "Unknown" for e in t)


def test_confidence_thresholds():
    assert confidence_tag(40, 0.7) == "High"
    assert confidence_tag(40, 0.4) == "Medium"
    assert confidence_tag(12) == "Medium"
    assert confidence_tag(5) == "Low"