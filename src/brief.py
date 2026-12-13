"""Deterministic brief logic: insights, salary band, grounding check, fallback. No LLM calls in here."""
import re
from collections import Counter

from src.schemas import BriefDraft, Insight
from src.stats import confidence_tag

MIN_BAND_N = 3          # fewer disclosed salaries than this -> no band recommended
DIRECTIONAL_BELOW = 10  # fewer than this -> band is labelled directional

def skill_label(row: dict) -> str:
    """Display name = the spelling the postings used (set in stats.count_skills); falls back to the key."""
    return row.get("display") or row["skill"]


def fmt_money(v, currency: str) -> str:
    if v is None:
        return "n/a"
    if currency == "INR" and v >= 100000:
        return f"INR {v / 100000:.1f} lakh"
    return f"{currency} {v:,.0f}"


def employer_info(postings: list[dict]) -> dict:
    c = Counter(p["company"].strip() for p in postings if p.get("company") and p["company"] != "Unknown")
    top5 = sum(v for _, v in c.most_common(5))
    return {"distinct": len(c), "top5_share": round(100 * top5 / len(postings), 1) if postings else 0.0}


def build_insights(stats: dict, location: str, days: int, emp: dict) -> list[Insight]:
    """Every insight is templated from computed numbers; confidence is set by code (stats.confidence_tag)."""
    cur, n, na = stats["currency"], stats["n_relevant"], stats["n_analysed"]
    out = []

    rec = stats["recency"]
    text = f"{n} relevant postings found in {location} within the last {days} days"
    if rec["median_age_days"] is not None:
        text += f"; {rec['pct_last_7_days']}% were posted in the last 7 days (median age {rec['median_age_days']:g} days)"
    out.append(Insight(text=text + ".", confidence=confidence_tag(n), n_postings=n, category="demand"))

    if stats["top_employers"]:
        names = ", ".join(f"{e['employer']} ({e['postings']})" for e in stats["top_employers"][:3])
        out.append(Insight(
            text=f"Postings name {emp['distinct']} distinct employers; the top 5 account for {emp['top5_share']}% "
                 f"of postings. Largest: {names}.",
            confidence=confidence_tag(n), n_postings=n, category="employers"))

    sal = stats["salary"]
    if sal["n_disclosed"] > 0:
        tight = bool(sal["p25"]) and sal["p75"] <= 1.6 * sal["p25"]
        text = (f"{sal['pct_disclosed']}% of postings ({sal['n_disclosed']}) disclose pay. Median annual pay is "
                f"{fmt_money(sal['median'], cur)}; the middle 50% earn {fmt_money(sal['p25'], cur)} to "
                f"{fmt_money(sal['p75'], cur)}.")
        if sal["n_predicted_excluded"]:
            text += f" {sal['n_predicted_excluded']} estimated (non-employer) salaries were excluded."
        conf = confidence_tag(sal["n_disclosed"], 0.7 if tight else 0.4)
    else:
        text, conf = "No relevant posting discloses pay, so no salary range could be computed.", "Low"
    out.append(Insight(text=text, confidence=conf, n_postings=sal["n_disclosed"], category="compensation"))

    sk = stats["skills"]
    if sk and na:
        top = sk[0]
        rest = ", ".join(f"{skill_label(s)} ({s['postings']})" for s in sk[1:4])
        text = (f"{skill_label(top)} is the most requested skill, named in {top['postings']} of {na} analysed postings "
                f"({top['share'] * 100:.1f}%)" + (f"; next: {rest}" if rest else "") + ".")
        out.append(Insight(text=text, confidence=confidence_tag(top["postings"], top["share"]),
                           n_postings=top["postings"], category="skills"))
    else:
        out.append(Insight(text="No skills could be extracted from the postings.", confidence="Low",
                           n_postings=0, category="skills"))

    known = {k: v for k, v in stats["seniority"].items() if k != "unspecified"}
    kn = sum(known.values())
    if kn:
        parts = ", ".join(f"{k} {v}" for k, v in sorted(known.items(), key=lambda kv: -kv[1]))
        conf = confidence_tag(kn, max(known.values()) / kn)
        if conf == "High" and 2 * kn < na:
            conf = "Medium"     # covers under half of the postings: not safe to share without a caveat
        text = f"Seniority could be inferred for {kn} of {na} postings: {parts}."
        if 2 * kn < na:
            text += " Under half of postings state seniority, so treat this as indicative only."
        out.append(Insight(text=text, confidence=conf, n_postings=kn, category="seniority"))

    stated = {k: v for k, v in stats["remote"].items() if k != "unspecified"}
    if na:
        parts = ", ".join(f"{k} {v}" for k, v in stated.items())
        out.append(Insight(
            text=f"{sum(stated.values())} of {na} analysed postings state a work mode"
                 + (f" ({parts})" if stated else "") + "; the rest do not say.",
            confidence=confidence_tag(na), n_postings=na, category="remote"))
    return out


def salary_band(stats: dict) -> str:
    sal, cur = stats["salary"], stats["currency"]
    n = sal["n_disclosed"]
    if n < MIN_BAND_N:
        return f"Insufficient disclosed pay data ({n} postings) to recommend a band."
    band = (f"{fmt_money(sal['p25'], cur)} to {fmt_money(sal['p75'], cur)} per year "
            f"(median {fmt_money(sal['median'], cur)}), based on {n} postings that disclose pay")
    return band + ("; directional only" if n < DIRECTIONAL_BELOW else "")


def outlook_signals(stats: dict, emp: dict) -> dict:
    known = {k: v for k, v in stats["seniority"].items() if k != "unspecified"}
    kn = sum(known.values())
    senior = known.get("senior", 0) + known.get("lead", 0)
    return {
        "relevant_postings": stats["n_relevant"],
        "pct_posted_last_7_days": stats["recency"]["pct_last_7_days"],
        "distinct_employers": emp["distinct"],
        "top_5_employers_share_pct": emp["top5_share"],
        "postings_with_known_seniority": kn,
        # Withheld (None) unless seniority is known for at least half the postings: postings that state
        # seniority skew senior, so a smaller sample is biased and the model must not be able to lean on it.
        "senior_or_lead_pct_of_known_seniority":
            round(100 * senior / kn, 1) if kn and 2 * kn >= stats["n_relevant"] else None,
        "pct_postings_disclosing_pay": stats["salary"]["pct_disclosed"],
    }


def _numbers(text: str) -> set[float]:
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", (text or "").replace(",", ""))}


def ungrounded_numbers(generated: str, allowed_text: str) -> list[float]:
    """Numbers the LLM wrote that do not appear anywhere in the evidence it was given."""
    return sorted(_numbers(generated) - _numbers(allowed_text))


def fallback_draft(insights: list[Insight], role: str, titles: list[str], skills: list[dict]) -> BriefDraft:
    """Used when the LLM fails or invents numbers: still a valid, fully traceable brief."""
    return BriefDraft(
        summary=" ".join(i.text for i in insights[:3]),
        recommended_job_title=(titles[0] if titles else role),
        top_skills=[s["skill"] for s in skills[:5]],
        hiring_outlook="Competitive",
        outlook_reason="Automated narrative unavailable; defaulting to the middle category, so treat the outlook as unconfirmed.",
    )

def leaked_field_names(text: str) -> list[str]:
    """Raw snake_case field names (e.g. 'top_5_employers_share_pct') must never reach client-facing text."""
    return sorted(set(re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", text or "")))

def hard_to_fill_support(stats: dict, emp: dict, signals: dict, min_relevant: int, max_retries: int) -> list[str]:
    """Scarcity signals that the DATA supports (computed in code). 'Hard to fill' needs at least two."""
    out = []
    pct = signals.get("senior_or_lead_pct_of_known_seniority")
    if pct is not None and pct >= 60:
        out.append(f"senior-heavy mix ({pct}% of postings with known seniority)")
    if emp["top5_share"] >= 50:
        out.append(f"demand concentrated in few employers (top 5 hold {emp['top5_share']}% of postings)")
    if stats["n_relevant"] < min_relevant and stats.get("retries_used", 0) >= max_retries:
        out.append(f"only {stats['n_relevant']} relevant postings even after broadening the search")
    return out


def guard_outlook(label: str, reason: str, support: list[str], emp: dict):
    """The LLM proposes, code disposes: 'Hard to fill' without two supported signals becomes 'Competitive'."""
    if label == "Hard to fill" and len(support) < 2:
        new_reason = (f"Demand is spread across {emp['distinct']} distinct employers (the top 5 hold "
                      f"{emp['top5_share']}% of postings) and the data shows fewer than two independent signs of scarcity.")
        return "Competitive", new_reason, (f"Outlook adjusted from 'Hard to fill' to 'Competitive': only {len(support)} "
                                           f"of the 2 required scarcity signals were supported by the data.")
    return label, reason, None