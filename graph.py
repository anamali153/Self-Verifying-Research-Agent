from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from state import AgentState
from nodes import (
    plan_node,
    research_node,
    draft_node,
    verify_claims_node,
    revise_node,
    decide_node
)
import sqlite3


def route_after_decide(state: AgentState) -> str:
    """
    Reads the 'done' flag set by decide_node and tells LangGraph
    whether to end the graph or loop back to research again.
    """
    if state.get("done", False):
        return "end"
    return "loop"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("plan", plan_node)
    graph.add_node("research", research_node)
    graph.add_node("draft", draft_node)
    graph.add_node("verify_claims", verify_claims_node)
    graph.add_node("revise", revise_node)
    graph.add_node("decide", decide_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "research")
    graph.add_edge("research", "draft")
    graph.add_edge("draft", "verify_claims")
    graph.add_edge("verify_claims", "revise")
    graph.add_edge("revise", "decide")

    graph.add_conditional_edges(
        "decide",
        route_after_decide,
        {
            "end": END,
            "loop": "research"
        }
    )

    # Create a raw sqlite3 connection, then wrap it in SqliteSaver.
    # check_same_thread=False is safe here — SqliteSaver handles locking internally.
    conn = sqlite3.connect("agent_progress.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    return graph.compile(checkpointer=checkpointer)