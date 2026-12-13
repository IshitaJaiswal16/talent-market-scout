# Talent Market Scout: Write-up

## Architecture
A LangGraph `StateGraph` over a typed `AgentState`. Key fields: `request`; `clarifications` (reducer: append); `search_plan`; `postings` (deduped) and `relevant_postings`; `retry_count` (broaden loop guard); `extractions` (reducer `operator.add`, merges parallel batches); `stats`; `brief`; `run_notes` (reducer: append).

Flow: intake, clarity check, plan, fetch (a tool-calling LLM decides the Adzuna calls), dedupe, relevance filter, analysis in parallel batches of 50 via `Send`, a pure-Python stats node, then the brief. Routing lives in the graph as three conditional edges: clarify or skip, review plan or not, enough postings or broaden (at most twice).

I split the work deliberately: **the LLM extracts and writes; Python computes and checks.** Skills, salaries and the like are extracted by the LLM per posting, but every count, median and percentage comes from `stats.py`. Insights and confidence tags are generated in code (High needs 30+ postings and 60%+ agreement; Medium 10+; Low below that). The LLM only writes a small `BriefDraft` (summary, title, skill picks, outlook with a reason). This keeps every number traceable to postings.

## Human-in-the-loop
The graph pauses with `interrupt()` in `clarify` (1-3 targeted questions when the role or location is ambiguous) and, optionally, in `approve_plan` (the user can edit titles, location and date range before any posting is fetched). A `MemorySaver` checkpointer stores state per `thread_id`; the app resumes with `Command(resume=...)` on the same thread. On resume, LangGraph re-runs the paused node from its start, so the code before `interrupt()` has no side effects. After a clarification the graph re-checks clarity, so a vague answer can trigger one more round, capped at two in plain Python.

## Failure modes (honest)
- **Sparse data:** only about 10% of Bangalore postings disclose pay, and skills come from description snippets that may be truncated, so skill shares are low (SQL appears in about 8% of postings). Confidence tags say so, but the brief is thin on pay and skills.
- **Outlook is a proxy:** no candidate-supply data exists. The LLM proposed "Hard to fill" on weak evidence in earlier runs, so code now requires two supported scarcity signals and otherwise falls back to "Competitive". This is a conservative guess, not a measurement.
- **Crude relevance filter:** token matching on titles. "Flight Software Engineer" counts as a software engineer, and unusual titles can be missed or wrongly kept.
- **Selection bias:** seniority and work mode are only known when a posting states them; I flag this and cap confidence.
- **The grounding check matches numbers, not meaning.** The LLM could still misdescribe a trend using correct numbers. Summary wording varies between runs.
- **Quota and rate limits:** free Gemini and Adzuna limits can fail a batch. The agent retries with backoff, can use a fallback model, and reports skipped postings in the run notes rather than hiding them.
- **Testing:** edge cases (200+ postings, failures, vague answers) are tested with mocks, not at scale against the live API, because of the Adzuna quota.

## What's next
A persistent checkpointer (SQLite/Postgres) so paused runs survive restarts; a LangGraph Store to remember preferences such as currency; a second jobs source and full job descriptions for better skill and pay coverage; embedding-based relevance; an eval set of golden briefs to catch regressions when prompts or models change; currency conversion; deployment.

