"""CLI runner that demonstrates pause/resume on one thread.
Usage: python run_cli.py --role "Engineer" --location "Texas" [--out samples/run2_ambiguous]
"""
import argparse
import uuid

from langgraph.types import Command

from src.graph import build_graph
from src.render import render_markdown, save_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--location", required=True)
    ap.add_argument("--seniority")
    ap.add_argument("--remote")
    ap.add_argument("--currency")
    ap.add_argument("--out", help="folder to save brief.json, brief.md, questions_asked.md")
    a = ap.parse_args()

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 4}
    request = {k: v for k, v in vars(a).items() if v and k != "out"}

    result = graph.invoke({"request": request}, config)
    while result.get("__interrupt__"):                      # graph is paused
        questions = result["__interrupt__"][0].value["questions"]
        print("\nThe agent needs a bit more info:")
        answers = [input(f"  {q}\n  > ") for q in questions]
        result = graph.invoke(Command(resume=answers), config)   # same thread_id -> resumes

    if result.get("brief"):
        print("\n" + render_markdown(result["brief"]))
        if a.out:
            save_run(result, a.out)
            print(f"Saved to {a.out}/")
    else:
        print("No brief produced.", result.get("run_notes"))


if __name__ == "__main__":
    main()