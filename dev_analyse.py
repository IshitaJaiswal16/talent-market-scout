"""Dev helper: filter -> LLM extraction -> stats -> brief, on CACHED Adzuna data. Uses ZERO Adzuna calls.
Usage: python dev_analyse.py --role "Data Analyst" --location Bangalore --country in --titles "Data Analyst,Business Intelligence Analyst"
"""
import argparse
import glob
import json

from src.nodes import (_dedupe, analyse_batch, compute_stats_node, fan_out,
                       filter_relevant_postings, write_brief)
from src.render import render_markdown
from src.tools import normalise

ap = argparse.ArgumentParser()
ap.add_argument("--role", required=True)
ap.add_argument("--location", required=True)
ap.add_argument("--country", required=True)
ap.add_argument("--titles", required=True, help="comma-separated title variants")
a = ap.parse_args()

postings = []
for f in glob.glob(".cache/adzuna/*.json"):
    with open(f, encoding="utf-8") as fh:
        postings += [normalise(j, a.country) for j in json.load(fh).get("results", [])]
postings = _dedupe(postings)

state = {"postings": postings, "request": {"role": a.role, "location": a.location}, "retry_count": 0,
         "extractions": [], "clarifications": [],
         "search_plan": {"titles": [t.strip() for t in a.titles.split(",")], "country": a.country,
                         "location": a.location, "max_days_old": 30}}
state.update(filter_relevant_postings(state))
print(f"{len(postings)} cached unique postings, {len(state['relevant_postings'])} relevant")

sends = fan_out(state)
for s in (sends if isinstance(sends, list) else []):
    out = analyse_batch(s.arg)
    state["extractions"] += out["extractions"]
    state["run_notes"] += out["run_notes"]

res = compute_stats_node(state)
state["stats"] = res["stats"]
state["run_notes"] += res["run_notes"]

brief = write_brief(state)["brief"]
print(render_markdown(brief))