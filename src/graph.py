from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes import (analyse_batch,approve_plan, broaden_search, check_clarity, clarify, compute_stats_node,
                       dispatch, fan_out, fetch_postings, filter_relevant_postings, intake,
                       plan_search, route_after_clarity, route_after_filter,route_after_plan, write_brief)
from src.state import AgentState


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    g.add_node("intake", intake)
    g.add_node("check_clarity", check_clarity)
    g.add_node("clarify", clarify)
    g.add_node("plan_search", plan_search)
    g.add_node("approve_plan", approve_plan)
    g.add_node("fetch_postings", fetch_postings)
    g.add_node("filter_relevant", filter_relevant_postings)
    g.add_node("broaden_search", broaden_search)
    g.add_node("dispatch", dispatch)
    g.add_node("analyse_batch", analyse_batch)
    g.add_node("compute_stats", compute_stats_node)
    g.add_node("write_brief", write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges("check_clarity", route_after_clarity,
                            {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_edge("clarify", "check_clarity")      # re-check: a vague answer can trigger one more round
    g.add_conditional_edges("plan_search", route_after_plan,
                            {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"})
    g.add_edge("approve_plan", "fetch_postings")
    g.add_edge("fetch_postings", "filter_relevant")
    g.add_conditional_edges("filter_relevant", route_after_filter,
                            {"broaden_search": "broaden_search", "analyse": "dispatch"})
    g.add_conditional_edges("dispatch", fan_out, ["analyse_batch", "compute_stats"])
    g.add_edge("analyse_batch", "compute_stats")  # waits for ALL parallel batches
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", END)
    g.add_edge("broaden_search", "fetch_postings")

    # interrupt() REQUIRES a checkpointer: the pause is persisted state, resumed by thread_id.
    return g.compile(checkpointer=checkpointer or MemorySaver())
