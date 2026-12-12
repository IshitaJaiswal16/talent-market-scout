"""Deterministic JSON -> Markdown rendering (no LLM)."""
import json
import pathlib

from src.schemas import MarketBrief


def render_markdown(brief) -> str:
    b = brief if isinstance(brief, MarketBrief) else MarketBrief.model_validate(brief)
    r = b.recommendations
    L = [f"# Talent Market Brief: {b.role}, {b.location}", f"_Generated {b.generated_at}_", "",
         "## Summary", b.summary, "", "## Insights"]
    L += [f"- **[{i.confidence} confidence, {i.n_postings} postings]** {i.text}" for i in b.insights]
    L += ["", "## Recommendations",
          f"- **Suggested job title:** {r.job_title}",
          f"- **Salary band:** {r.salary_band}",
          f"- **Lead the job description with:** {', '.join(r.top_skills) or 'n/a'}",
          "", "## Hiring outlook", f"**{b.hiring_outlook}**: {b.outlook_reason}", "", "## Run notes"]
    L += [f"- {n}" for n in b.run_notes]
    samples = b.evidence.get("sample_postings", [])
    if samples:
        L += ["", "## Sample source postings"]
        L += [f"- {s['title']}, {s['company']}: {s.get('url') or 'no link'}" for s in samples]
    return "\n".join(L) + "\n"


def save_run(result: dict, outdir: str) -> None:
    out = pathlib.Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(result["brief"], indent=2, default=str), encoding="utf-8")
    (out / "brief.md").write_text(render_markdown(result["brief"]), encoding="utf-8")
    qa = result.get("clarifications", [])
    body = "\n".join(f"- **Q:** {c['question']}\n  **A:** {c['answer']}" for c in qa) if qa \
        else "No clarifying questions were asked (the request was clear)."
    (out / "questions_asked.md").write_text("# Questions asked\n\n" + body + "\n", encoding="utf-8")