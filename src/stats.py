"""Pure-Python stats. No LLM here: every number in the brief is computed from postings."""
import re
from collections import Counter
from datetime import datetime, timezone

HOURS_PER_YEAR = 2080
HOURLY_BELOW = 500  # heuristic: a raw salary below this with no stated period is treated as hourly

PERIOD_MULTIPLIER = {
    "hour": 2080, "hourly": 2080, "day": 260, "daily": 260, "week": 52, "weekly": 52,
    "month": 12, "monthly": 12, "year": 1, "yearly": 1, "annual": 1, "annually": 1,
}

SKILL_ALIASES = {
    "postgres": "postgresql", "postgre sql": "postgresql", "psql": "postgresql",
    "js": "javascript", "node": "node.js", "nodejs": "node.js", "node js": "node.js",
    "ml": "machine learning", "k8s": "kubernetes", "tf": "tensorflow",
    "powerbi": "power bi", "microsoft power bi": "power bi",
    "ms excel": "excel", "microsoft excel": "excel", "advanced excel": "excel",
    "python3": "python", "py": "python",
    "mssql": "sql server", "ms sql": "sql server", "microsoft sql server": "sql server",
    "gcp": "google cloud", "google cloud platform": "google cloud",
    "amazon web services": "aws", "reactjs": "react", "react.js": "react",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn",
    "golang": "go", "c sharp": "c#", "dotnet": ".net", ".net core": ".net",
    "cicd": "ci/cd", "genai": "generative ai", "gen ai": "generative ai",
    "natural language processing": "nlp", "large language models": "llm", "llms": "llm",
}


# ---------- skills ----------
def normalise_skill(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip().lower()).strip(" ,;:()").rstrip(".")
    return SKILL_ALIASES.get(s, s)


def count_skills(skills_per_posting, top_n=15):
    """Each skill counted ONCE per posting, after alias merging. `display` = the spelling most postings used."""
    n = len(skills_per_posting)
    if n == 0:
        return []
    counter, forms = Counter(), {}
    for skills in skills_per_posting:
        seen = {}
        for raw in skills:
            if raw and raw.strip():
                k = normalise_skill(raw)
                if k:
                    seen.setdefault(k, raw.strip())
        counter.update(seen.keys())
        for k, raw in seen.items():
            forms.setdefault(k, Counter())[raw] += 1
    return [{"skill": k, "display": forms[k].most_common(1)[0][0], "postings": v, "share": round(v / n, 3)}
            for k, v in counter.most_common(top_n)]


# ---------- salary ----------
def to_annual(value, period: str | None = None):
    if value is None or value <= 0:
        return None
    if period and period.lower() in PERIOD_MULTIPLIER:
        return value * PERIOD_MULTIPLIER[period.lower()]
    return value * HOURS_PER_YEAR if value < HOURLY_BELOW else value


def posting_annual_salary(p: dict):
    """Annual midpoint, or None. Adzuna-PREDICTED salaries are excluded: they are estimates, not disclosures."""
    if p.get("salary_is_predicted"):
        return None
    vals = [to_annual(p.get(k), p.get("salary_period")) for k in ("salary_min", "salary_max")]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _percentile(sorted_vals: list[float], q: float):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * q
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def salary_stats(postings: list[dict]) -> dict:
    mids = sorted(m for m in (posting_annual_salary(p) for p in postings) if m is not None)
    n = len(postings)
    converted = sum(
        1 for p in postings
        if not p.get("salary_is_predicted") and not p.get("salary_period")
        and any((p.get(k) or 0) > 0 and p[k] < HOURLY_BELOW for k in ("salary_min", "salary_max"))
    )
    r = lambda x: None if x is None else round(x)
    return {
        "n_postings": n,
        "n_disclosed": len(mids),
        "pct_disclosed": round(100 * len(mids) / n, 1) if n else 0.0,
        "n_predicted_excluded": sum(1 for p in postings if p.get("salary_is_predicted")),
        "n_converted_hourly": converted,
        "median": r(_percentile(mids, 0.5)),
        "p25": r(_percentile(mids, 0.25)),
        "p75": r(_percentile(mids, 0.75)),
    }


# ---------- demand ----------
def recency_stats(postings: list[dict], today: datetime | None = None) -> dict:
    today = today or datetime.now(timezone.utc)
    ages = []
    for p in postings:
        try:
            d = datetime.fromisoformat(p["created"].replace("Z", "+00:00"))
        except (KeyError, AttributeError, ValueError):
            continue
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        ages.append(max((today - d).days, 0))
    if not ages:
        return {"n": 0, "median_age_days": None, "pct_last_7_days": None}
    ages.sort()
    return {
        "n": len(ages),
        "median_age_days": _percentile(ages, 0.5),
        "pct_last_7_days": round(100 * sum(a <= 7 for a in ages) / len(ages), 1),
    }


def top_employers(postings: list[dict], n: int = 5) -> list[dict]:
    c = Counter(p["company"].strip() for p in postings
                if p.get("company") and p["company"].strip() and p["company"] != "Unknown")
    total = len(postings)
    return [{"employer": k, "postings": v, "share": round(v / total, 3)} for k, v in c.most_common(n)]


# ---------- confidence ----------
HIGH_MIN_N, MEDIUM_MIN_N, MIN_CONSISTENCY = 30, 10, 0.6


def confidence_tag(n_postings: int, consistency: float | None = None) -> str:
    """High: >=30 postings AND (if a consistency share is given) >=60% agreement.
    Medium: >=10 postings, or >=30 with mixed evidence. Low: <10 postings.
    Thresholds are deliberately simple so they can be justified in the write-up."""
    if n_postings >= HIGH_MIN_N and (consistency is None or consistency >= MIN_CONSISTENCY):
        return "High"
    if n_postings >= MEDIUM_MIN_N:
        return "Medium"
    return "Low"


# ---------- one call that builds everything ----------
def compute_stats(postings: list[dict], skills_per_posting: list[list[str]], today=None) -> dict:
    return {
        "n_postings": len(postings),
        "recency": recency_stats(postings, today),
        "top_employers": top_employers(postings),
        "salary": salary_stats(postings),
        "skills": count_skills(skills_per_posting),
    }
# ---------- verify LLM-extracted salaries against the posting text ----------
def number_in_text(text, value):
    """True only if the number literally appears in the text (commas/spaces ignored, '50k' accepted)."""
    if not value:
        return False
    digits = re.sub(r"[,\s]", "", text or "").lower()
    v = int(round(value))
    cands = {str(v)}
    if v % 1000 == 0:
        cands.add(f"{v // 1000}k")
    return any(re.search(rf"(?<![\d.]){re.escape(c)}(?!\d)", digits) for c in cands)


def verified_stated_salary(extraction, text, currency):
    """Salary the LLM read from the text, accepted ONLY if every number is literally present in it."""
    lo, hi = extraction.get("stated_salary_min"), extraction.get("stated_salary_max")
    vals = [v for v in (lo, hi) if v]
    if not vals:
        return None
    cur = extraction.get("stated_currency")
    if cur and cur.upper() != currency:
        return None
    if not all(number_in_text(text, v) for v in vals):
        return None
    return {"salary_min": lo or hi, "salary_max": hi or lo, "salary_period": extraction.get("stated_salary_period")}