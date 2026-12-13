# Talent Market Scout Agent

A human-in-the-loop AI agent (LangGraph + LangChain) that turns a hiring request into an evidence-backed talent market brief: how many jobs are open, what they pay, which skills employers want, and how hard the role is to hire. Data comes from the Adzuna jobs API.

**Design principle: the LLM extracts and writes; Python computes and verifies.** Every number in a brief is computed in code from real postings. The LLM's narrative is checked against the computed evidence before it is accepted.

## Graph

```mermaid
flowchart TD
  A[intake] --> B[check_clarity]
  B -->|ambiguous| C[clarify - PAUSE]
  C --> B
  B -->|clear| D[plan_search]
  D -->|user asked to review| E[approve_plan - PAUSE]
  D --> F[fetch_postings]
  E --> F
  F --> G[filter_relevant]
  G -->|too few and retries under 2| H[broaden_search]
  H --> F
  G -->|enough, or retries used| I[dispatch]
  I -->|Send x N batches| J[analyse_batch]
  I -->|nothing to analyse| K[compute_stats]
  J --> K
  K --> L[write_brief]
  L --> M((END))
```

## Features
- Typed `StateGraph` with three conditional edges: clarify or skip, review plan or not, enough postings or broaden (max 2 retries).
- Two pauses using `interrupt()` and `Command(resume=...)`, backed by a `MemorySaver` checkpointer (resume on the same `thread_id`).
- Jobs API exposed as a `@tool`, bound to the model, which decides the calls. Full postings travel as a tool *artifact*, so they never fill the model's context.
- Parallel batch analysis with the `Send` API; a reducer (`operator.add`) merges batch results.
- Structured output through Pydantic models (`ClarityCheck`, `SearchPlan`, `BatchExtraction`, `BriefDraft`, `MarketBrief`).
- Guardrails: numbers in LLM text must appear in the evidence; "Hard to fill" needs two code-verified scarcity signals; LLM salaries must appear literally in the posting text; retry with backoff and an optional fallback model; failed batches degrade gracefully and are reported in the run notes.
- Streamlit UI that handles both pauses.

## Setup
Requires Python 3.11+.

```bash
python -m venv venv
venv\Scripts\activate          # Windows (use: source venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
copy .env.example .env         # then fill in your keys
```

Keys needed in `.env`:
- `GOOGLE_API_KEY`: free key from Google AI Studio (set `GEMINI_MODEL` to a current Flash model).
- `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`: free key from developer.adzuna.com.
- Optional fallback model: `FALLBACK_PROVIDER=groq`, `GROQ_API_KEY=...`.

## Run
```bash
streamlit run app.py                                              # web UI
python run_cli.py --role "Engineer" --location "Texas" --out samples/run2_ambiguous
python -m pytest tests                                            # 37 offline tests, no API keys needed
python dev_analyse.py --role "Data Analyst" --location Bangalore --country in --titles "Data Analyst"   # re-analyse cached data
```
Adzuna responses are cached in `.cache/adzuna/` to save API quota (set `ADZUNA_USE_CACHE=0` to disable).

## Project layout
`src/state.py` typed state, `graph.py` wiring, `nodes.py` nodes and routers, `tools.py` Adzuna tool, `stats.py` all numbers, `relevance.py` title filter, `brief.py` insights, confidence and guards, `render.py` JSON to Markdown, `schemas.py` Pydantic models, `prompts.py`, `llm_utils.py` retry and fallback.

## Samples
`samples/run1_clear/` ("Data Analyst, Bangalore", no questions) and `samples/run2_ambiguous/` ("Engineer, Texas", questions asked and answered).

## Known limitations
- Data is thin: Adzuna's free tier is small, only about 10% of India postings disclose pay, and descriptions may be truncated, so skill counts are lower bounds. Confidence tags and run notes say so.
- Hiring outlook is a proxy from posting patterns; there is no candidate-supply data. "Hard to fill" requires two code-verified scarcity signals, otherwise the agent says "Competitive".
- Relevance is a crude title-token match, and seniority and work mode are only known when a posting states them.
- Skill extraction and summary wording come from an LLM and can vary slightly between runs. Salary and count statistics are computed in code.
- Edge cases (200+ postings, rate limits, malformed output) are covered by offline mocked tests, not live at scale.
