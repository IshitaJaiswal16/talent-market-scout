# Talent Market Scout: Write-up

## Architecture
A LangGraph `StateGraph` over a typed `AgentState`: `request`; `clarifications` and `run_notes` (append reducers); `search_plan`; `postings` and `relevant_postings`; `retry_count` (loop guard for broadening); `extractions` (`operator.add` reducer that merges parallel batches); `stats`; `brief`.

Flow: intake, clarity check, plan, fetch (a tool-calling LLM decides the Adzuna calls), dedupe, relevance filter, parallel batch analysis via `Send`, a pure-Python stats node, then the brief. Routing lives in the graph as three conditional edges: clarify or skip, review plan or not, enough postings or broaden (max 2).

The key decision: **the LLM extracts and writes; Python computes and verifies.** Every count, median and percentage comes from `stats.py`, and insights and confidence tags are generated in code (High needs 30+ postings and 60%+ agreement, Medium 10+, Low below). The LLM writes only a small `BriefDraft`, and its numbers must appear in the evidence it was given or it is retried and then replaced by a deterministic fallback. So every number in the brief traces to postings.

## Human-in-the-loop
The graph pauses with `interrupt()` in `clarify` (1-3 questions when role or location is ambiguous) and optionally in `approve_plan`, where the user can edit the search plan before any posting is fetched. A `MemorySaver` checkpointer stores state per `thread_id`, and the app resumes with `Command(resume=...)` on the same thread. LangGraph re-runs the paused node from its start on resume, so code before `interrupt()` is side-effect free. After an answer the graph re-checks clarity, so a vague answer can trigger one more round, capped at two.

## Failure modes
- **Thin data.** Only about 10% of Bangalore postings disclose pay and Adzuna descriptions may be truncated, so skill shares are low (SQL in about 8%). Confidence tags and run notes flag this, but the brief is thin on pay and skills.
- **Outlook is a proxy.** There is no candidate-supply data. The LLM proposed "Hard to fill" on weak evidence in early runs, so code now requires two supported scarcity signals, otherwise "Competitive". This is a conservative guess, not a measurement.
- **Crude matching.** Relevance is a title-token match, seniority and work mode are only known when stated, and employer names are not normalised ("JPMorgan Chase" vs "JPMorganChase").
- **LLM variance and untested scale.** Skill extraction and summary wording vary slightly between runs, and the grounding check verifies numbers, not meaning. Edge cases (200+ postings, rate limits, malformed output) are tested with mocks, not at scale, because of free-tier quotas.

## What's next
A persistent checkpointer (SQLite/Postgres) so paused runs survive restarts; a LangGraph Store for preferences such as currency; full job descriptions and a second jobs source for better skill and pay coverage; an eval set of golden briefs to catch regressions when prompts or models change; employer-name normalisation; deployment.

*Built with AI coding assistance (Claude); I can explain every component.*