# agent/langgraph_hybrid.py

from __future__ import annotations

from typing import Any, Dict

from langgraph.graph import StateGraph, END

from .state import AgentState
from .graph_hybrid import (
    route_node,
    retriever_node,
    planner_node,
    nl_to_sql_node,
    sql_executor_node,
    synthesizer_node,
)


# --------- Helpers to convert between dict <-> AgentState ---------


def _to_state(state: Dict[str, Any]) -> AgentState:
    """
    Convert a plain dict into AgentState.
    If some fields are missing, Pydantic will fill defaults.
    """
    return AgentState(**state)


def _to_dict(st: AgentState) -> Dict[str, Any]:
    """
    Convert AgentState back into a plain dict for LangGraph.
    """
    return st.model_dump()


# --------- LangGraph node wrappers (dict in, dict out) ---------


def lg_router_node(state: Dict[str, Any]) -> Dict[str, Any]:
    st = _to_state(state)
    st = route_node(st)
    return _to_dict(st)


def lg_retriever_node(state: Dict[str, Any]) -> Dict[str, Any]:
    st = _to_state(state)
    st = retriever_node(st)
    return _to_dict(st)


def lg_planner_node(state: Dict[str, Any]) -> Dict[str, Any]:
    st = _to_state(state)
    st = planner_node(st)
    return _to_dict(st)


def lg_nl_to_sql_node(state: Dict[str, Any]) -> Dict[str, Any]:
    st = _to_state(state)
    st = nl_to_sql_node(st)
    return _to_dict(st)


def lg_sql_executor_node(state: Dict[str, Any]) -> Dict[str, Any]:
    st = _to_state(state)
    st = sql_executor_node(st)
    return _to_dict(st)


def lg_synthesizer_node(state: Dict[str, Any]) -> Dict[str, Any]:
    st = _to_state(state)
    st = synthesizer_node(st)
    return _to_dict(st)


# --------- Build the LangGraph ---------


def build_hybrid_graph():
    """
    Build a LangGraph StateGraph that wires together your existing nodes:
      router -> (retriever?) -> planner -> (nl_to_sql?) -> sql_executor -> synthesizer -> END
    The actual path depends on state.route (rag/sql/hybrid).
    """

    # We use dict as the graph state type
    graph = StateGraph(Dict[str, Any])

    # Add nodes
    graph.add_node("router", lg_router_node)
    graph.add_node("retriever", lg_retriever_node)
    graph.add_node("planner", lg_planner_node)
    graph.add_node("nl_to_sql", lg_nl_to_sql_node)
    graph.add_node("sql_executor", lg_sql_executor_node)
    graph.add_node("synthesizer", lg_synthesizer_node)

    # Entry point
    graph.set_entry_point("router")

    # After router, we decide based on route: rag/sql/hybrid
    def route_decision(state: Dict[str, Any]) -> str:
        # router_node already populated state["route"]
        return state.get("route", "hybrid")

    # router → retriever (for rag/hybrid) or planner (for sql)
    graph.add_conditional_edges(
        "router",
        route_decision,
        {
            "rag": "retriever",
            "hybrid": "retriever",
            "sql": "planner",
        },
    )

    # retriever → planner
    graph.add_edge("retriever", "planner")

    # After planner, we decide again:
    #  - rag    -> synthesizer (no SQL)
    #  - sql    -> nl_to_sql
    #  - hybrid -> nl_to_sql
    def planner_decision(state: Dict[str, Any]) -> str:
        return state.get("route", "hybrid")

    graph.add_conditional_edges(
        "planner",
        planner_decision,
        {
            "rag": "synthesizer",
            "sql": "nl_to_sql",
            "hybrid": "nl_to_sql",
        },
    )

    # SQL path: nl_to_sql -> sql_executor -> synthesizer -> END
    graph.add_edge("nl_to_sql", "sql_executor")
    graph.add_edge("sql_executor", "synthesizer")

    # RAG path: synthesizer -> END
    graph.add_edge("synthesizer", END)

    # Compile graph
    return graph.compile()


# --------- Quick manual test ---------


if __name__ == "__main__":
    from .state import AgentState

    examples = [
        "What is the return policy for Dairy products?",
        "Compute the average order value for all orders.",
        "During the Winter Classics campaign, what was the revenue for Dairy Products?",
        "During the Summer Beverages campaign, what were the sales of Beverages?",
    ]

    app = build_hybrid_graph()

    for i, q in enumerate(examples, start=1):
        # Start from a dict version of AgentState
        initial_state = AgentState(id=f"q{i}", question=q).model_dump()

        result = app.invoke(initial_state)

        print(f"\nQ{i}: {q}")
        print("  -> route:", result.get("route"))
        print("  -> plan:", result.get("plan"))
        print("  -> sql:", result.get("sql"))
        print("  -> sql_result:", result.get("sql_result"))
        print("  -> final_answer:", result.get("final_answer"))
        print("  -> explanation:", result.get("explanation"))
        print("  -> citations:", result.get("citations"))
        print("  -> confidence:", result.get("confidence"))
        errors = result.get("errors") or []
        if errors:
            print("  -> errors:", errors)
