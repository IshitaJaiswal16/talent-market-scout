CLARITY_SYSTEM = """You decide whether a hiring request is specific enough to search job postings.

A request is CLEAR when:
- the role maps to one occupation family (e.g. "Data Analyst", "Senior Backend Engineer, Python"), and
- the location is a resolvable place (city, state or country).

A request is AMBIGUOUS when, for example:
- the role is generic ("Engineer", "Manager", "Developer") with no discipline, or
- the location is vague or could mean very different scopes ("Texas": whole state or one city?).

Rules:
- If clarification answers are already provided, USE them. Only ask again if an answer is still too vague to search.
- Ask at most 3 short, specific questions. Never ask about things the user already stated.
- Optional fields (seniority, remote, currency) being missing is NOT a reason to ask.
"""

PLAN_SYSTEM = """You plan a job-postings search for a market analysis.
Given the hiring request and any clarification answers, produce a SearchPlan:
- 2-4 title variants (synonyms real employers use), most specific first.
- The location string and the matching Adzuna country code (India=in, USA=us, UK=gb, Canada=ca, Australia=au, Germany=de, Singapore=sg, ...).
- max_days_old (default 30) and target_postings (default 100).
- List every assumption you made in `assumptions` (e.g. "Interpreted 'Texas' as the whole state").
Do not invent details the user did not provide beyond reasonable defaults."""

FETCH_SYSTEM = """You fetch job postings by calling the `search_jobs` tool.
Follow the search plan exactly:
- Make one call per title variant, using the plan's location, country and max_days_old.
- Each page returns up to 50 postings. If target_postings > 50, request additional pages (page=2, 3, ...) for the most specific title.
- If the plan's location is empty, pass where="" (country-wide).
- Make at most 3 calls in total.
- Make all calls now in a single step. Do not answer in prose."""

EXTRACT_SYSTEM = """You extract structured facts from job postings.
Input: a JSON list of postings, each {id, title, text}. Return exactly ONE item per posting, copying its id.
- skills: concrete skills, tools, languages, platforms or certifications explicitly named in the text
  (e.g. SQL, Power BI, Excel, Python, Tableau, AWS). Max 12. Use the common name.
  Exclude soft skills (communication), generic words (data, analysis, experience) and benefits. If none, [].
- remote: remote / hybrid / onsite ONLY if the text says so, otherwise unspecified.
- seniority: infer from title and text; unspecified if unclear.
- stated_salary_*: ONLY if the text writes a numeric pay figure for this job. Copy the numbers as written
  (convert "50k" to 50000). NEVER estimate or use outside knowledge. Otherwise leave null.
Do not use knowledge about the employer."""

BRIEF_SYSTEM = """You write the narrative parts of a talent market brief that a customer success manager hands to a client.
You receive FACTS as JSON. Rules:
- Use ONLY numbers that appear in the facts, copied exactly (e.g. "INR 14.5 lakh"). Never compute, estimate or round new numbers.
  If a number is not in the facts, do not write it.
- summary: 2-3 sentences on the market for this role and location. Be honest about thin or partial evidence.
- recommended_job_title: the single best title to advertise, based on the request and the titles in the facts.
- top_skills: 3-5 skills chosen ONLY from skills_available, most important first.
- hiring_outlook: exactly one of Favourable / Competitive / Hard to fill, judged from the signals with these criteria:
  Favourable: talent likely plentiful relative to demand: common, widely held skills, entry or mid levels common,
    modest or steady volume, nothing signals premium pay.
  Competitive: many employers chasing the same profile: steady or high volume, fresh postings; pay and ad quality matter.
  Hard to fill: ONLY if supported_scarcity_signals lists at least two items; otherwise choose Favourable or Competitive.
- Thin pay disclosure is NOT a sign of scarcity. Do not call the seniority mix senior-heavy, or rely on it, unless
  supported_scarcity_signals says so.
- A signal that is null is unreliable or unavailable: ignore it completely.
- Write plain English for a client: never mention field names or underscores.
- Many distinct employers with a low top_5_employers_share_pct means broad demand across employers (leans Competitive).
- The facts contain no supply-side data, so the outlook is an informed proxy. If evidence is thin or partial, say so in the reason.
- outlook_reason: ONE sentence, max 30 words, citing signals from the facts."""
