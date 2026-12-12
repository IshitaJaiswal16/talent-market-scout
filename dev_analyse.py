"""Dev helper: runs filter -> LLM extraction -> stats on CACHED Adzuna data. Uses ZERO Adzuna calls.
Usage: python dev_analyse.py --country in --titles "Data Analyst,Business Intelligence Analyst"
"""
import argparse
import glob
import json

from src.nodes import _dedupe, analyse_batch, compute_stats_node, fan_out, filter_relevant_postings
from src.tools import normalise

ap = argparse.ArgumentParser()
ap.add_argument("--country", required=True)
ap.add_argument("--titles", required=True, help="comma-separated title variants")
a = ap.parse_args()

postings = []
for f in glob.glob(".cache/adzuna/*.json"):
    with open(f, encoding="utf-8") as fh:
        postings += [normalise(j, a.country) for j in json.load(fh).get("results", [])]
postings = _dedupe(postings)

state = {"postings": postings, "request": {}, "retry_count": 0, "extractions": [],
         "search_plan": {"titles": [t.strip() for t in a.titles.split(",")], "country": a.country}}
state.update(filter_relevant_postings(state))
print(f"{len(postings)} cached unique postings, {len(state['relevant_postings'])} relevant")

sends = fan_out(state)
for s in (sends if isinstance(sends, list) else []):
    out = analyse_batch(s.arg)
    state["extractions"] += out["extractions"]
    for n in out["run_notes"]:
        print(" -", n)

res = compute_stats_node(state)
print(json.dumps(res["stats"], indent=2, default=str))
print(*res["run_notes"], sep="\n")