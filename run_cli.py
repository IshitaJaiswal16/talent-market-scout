"""CLI runner that demonstrates pause/resume on one thread.
Usage: python run_cli.py --role "Engineer" --location "Texas"
"""
import argparse
import uuid

from langgraph.types import Command

from src.graph import build_graph

import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--location", required=True)
    ap.add_argument("--seniority")
    ap.add_argument("--remote")
    ap.add_argument("--currency")
    a = ap.parse_args()

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 4}
    request = {k: v for k, v in vars(a).items() if v}

    result = graph.invoke({"request": request}, config)
    while result.get("__interrupt__"):                      # graph is paused
        questions = result["__interrupt__"][0].value["questions"]
        print("\nThe agent needs a bit more info:")
        answers = [input(f"  {q}\n  > ") for q in questions]
        result = graph.invoke(Command(resume=answers), config)   # same thread_id -> resumes

    postings = result.get("postings", [])
    print(f"{len(result.get('relevant_postings', []))} relevant after filtering, retries used: {result.get('retry_count')}")
    print(f"\n{len(postings)} unique postings.")
    print(json.dumps(result.get("stats"), indent=2, default=str))
    for n in result.get("run_notes", []):
        print(" -", n)
    for p in postings[:5]:
        print(f"   {p['title']} | {p['company']} | {p['location']} | {p['salary_min']}-{p['salary_max']}")


if __name__ == "__main__":
    main()
