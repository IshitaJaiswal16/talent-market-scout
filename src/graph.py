from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes import (check_clarity, clarify, fetch_postings, intake,
                       plan_search, route_after_clarity)
from src.state import AgentState


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    g.add_node("intake", intake)
    g.add_node("check_clarity", check_clarity)
    g.add_node("clarify", clarify)
    g.add_node("plan_search", plan_search)
    g.add_node("fetch_postings", fetch_postings)

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges("check_clarity", route_after_clarity,
                            {"clarify": "clarify", "plan_search": "plan_search"})
    g.add_edge("clarify", "check_clarity")      # re-check: a vague answer can trigger one more round
    g.add_edge("plan_search", "fetch_postings")
    g.add_edge("fetch_postings", END)           # Phase 2 replaces this with check_enough -> analysis -> brief

    # interrupt() REQUIRES a checkpointer: the pause is persisted state, resumed by thread_id.
    return g.compile(checkpointer=checkpointer or MemorySaver())
