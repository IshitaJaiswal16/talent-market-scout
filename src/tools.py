"""Adzuna jobs API exposed as a LangChain tool.

Design choice: the tool returns (short summary for the LLM, full postings as an ARTIFACT).
The model sees only the summary, so thousands of description tokens never hit the context window;
the full postings travel to graph state through the artifact.
"""
import os
import time
import httpx
from langchain_core.tools import tool
import hashlib
import json
import pathlib

CACHE_DIR = pathlib.Path(".cache/adzuna")


def _cache_file(url: str, params: dict) -> pathlib.Path:
    safe = {k: v for k, v in params.items() if k not in ("app_id", "app_key")}
    h = hashlib.md5(json.dumps([url, safe], sort_keys=True).encode()).hexdigest()
    return CACHE_DIR / f"{h}.json"

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"


def _get(url: str, params: dict, retries: int = 3, timeout: float = 15.0):
    """GET with retry on 429/5xx/timeout. Returns (json | None, error | None). Never raises."""
    last = "unknown"
    for attempt in range(retries):
        try:
            r = httpx.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json(), None
        except httpx.TimeoutException:
            last = "timeout"
            time.sleep(2 ** attempt)
        except httpx.HTTPError as e:
            return None, f"HTTP error: {e}"
    return None, f"gave up after {retries} attempts ({last})"


def normalise(job: dict, country: str) -> dict:
    return {
        "id": str(job.get("id")),
        "title": job.get("title") or "",
        "company": (job.get("company") or {}).get("display_name") or "Unknown",
        "location": (job.get("location") or {}).get("display_name") or "",
        "salary_min": job.get("salary_min"),
        "salary_max": job.get("salary_max"),
        # Adzuna returns "1" when the salary is an ESTIMATE, not stated by the employer.
        "salary_is_predicted": str(job.get("salary_is_predicted", "0")) == "1",
        "description": job.get("description") or "",
        "created": job.get("created"),
        "url": job.get("redirect_url"),
        "country": country,
    }


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str,
    where: str,
    country: str = "us",
    page: int = 1,
    max_days_old: int = 30,
    results_per_page: int = 50,
) -> tuple[str, list[dict]]:
    """Search real job postings on Adzuna.

    Args:
        what: job title / keywords, e.g. "data analyst".
        where: location, e.g. "Bangalore" or "Texas".
        country: Adzuna country code (in, us, gb, ca, au, de, sg ...).
        page: page number starting at 1 (each page has up to 50 results).
        max_days_old: only postings newer than this many days.
        results_per_page: 1-50.
    """
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return "ERROR: ADZUNA_APP_ID / ADZUNA_APP_KEY not set.", []

    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "max_days_old": max_days_old,
        "results_per_page": min(results_per_page, 50),
        "content-type": "application/json",
    }
    if where:
        params["where"] = where
    url = BASE_URL.format(country=country, page=page)
    use_cache = os.getenv("ADZUNA_USE_CACHE", "1") == "1"
    cache_file = _cache_file(url, params)
    if use_cache and cache_file.exists():
        data, err = json.loads(cache_file.read_text(encoding="utf-8")), None
    else:
        data, err = _get(url, params)
        if use_cache and data is not None:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(data), encoding="utf-8")
    if err:
        return f"ERROR fetching '{what}' in '{where}' page {page}: {err}", []

    jobs = [normalise(j, country) for j in data.get("results", [])]
    summary = (
        f"Fetched {len(jobs)} postings for '{what}' in '{where}' (page {page}); "
        f"total matching on Adzuna: {data.get('count', 'unknown')}."
    )
    return summary, jobs
