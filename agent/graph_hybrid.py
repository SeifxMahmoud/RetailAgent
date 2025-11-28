from __future__ import annotations

from typing import Literal

from .state import AgentState
from .rag.retrieval import retrieve
from .tools.sqlite_tool import run_sql

import os
from .llm_phi3 import call_phi3

# Router:


def simple_router(state: AgentState) -> Literal["rag", "sql", "hybrid"]:
    """
    Very simple heuristic router.
    """
    q = state.question.lower()

    # Pure policy / doc questions
    if any(word in q for word in ["return policy", "refund", "perishable", "policy"]):
        return "rag"

    # KPI or numeric analytics questions -> SQL or hybrid
    if any(word in q for word in ["revenue", "aov", "average order value", "gross margin", "sales"]):
        # If it mentions campaign, calendar, month, or category -> hybrid
        if any(word in q for word in ["campaign", "calendar", "summer", "winter", "beverages", "dairy"]):
            return "hybrid"
        return "sql"

    # Default: hybrid (uses both docs + DB)
    return "hybrid"


def route_node(state: AgentState) -> AgentState:
    route = simple_router(state)
    state.route = route
    return state


#  Retriever node:

#this is for the RAG retrieval from the docs. 
def retriever_node(state: AgentState) -> AgentState:
    if state.route in ("rag", "hybrid"):
        hits = retrieve(state.question, k=5)
        state.retrieved_docs = hits
    return state


# Planner node: 


def planner_node(state: AgentState) -> AgentState:
    q = state.question.lower()
    plan = {}

    # KPI detection
    if "average order value" in q or "aov" in q:
        plan["kpi"] = "AOV"
    elif "gross margin" in q:
        plan["kpi"] = "GrossMargin"
    elif "revenue" in q or "sales" in q:
        plan["kpi"] = "Revenue"

    # Campaign / calendar detection
    if "winter" in q or "winter classics" in q:
        plan["campaign"] = "Winter Classics 1997"
        plan["date_start"] = "2016-12-01"
        plan["date_end"]   = "2016-12-31"

        plan["categories"] = ["Dairy Products", "Confections"]
    elif "summer" in q or "summer beverages" in q or "beverages campaign" in q:
        plan["campaign"] = "Summer Beverages 1997"
        plan["date_start"] = "2016-07-01"
        plan["date_end"]   = "2016-07-31"

        plan["categories"] = ["Beverages", "Condiments"]

    # Direct category hints
    if "beverages" in q and "categories" not in plan:
        plan.setdefault("categories", []).append("Beverages")
    if "dairy" in q and "Dairy Products" not in plan.get("categories", []):
        plan.setdefault("categories", []).append("Dairy Products")

    plan["retrieved_count"] = len(state.retrieved_docs)
    state.plan = plan
    return state


# NL -> SQL node: 


def nl_to_sql_node(state: AgentState) -> AgentState:
    """
    Build a simple SQL query based on the plan.
    Handles:
      - Revenue over a period / category
      - AOV over all orders or over a period / category
    """

    plan = state.plan
    kpi = plan.get("kpi")

    # Base FROM/JOIN for order-level metrics
    base_from = (
        'FROM Orders o '
        'JOIN "Order Details" od ON o.OrderID = od.OrderID '
        'JOIN Products p ON od.ProductID = p.ProductID '
        'JOIN Categories c ON p.CategoryID = c.CategoryID '
    )

    where_clauses = []

    # Date filters (from marketing calendar)
    if plan.get("date_start") and plan.get("date_end"):
        where_clauses.append(
            f"o.OrderDate BETWEEN '{plan['date_start']}' AND '{plan['date_end']}'"
        )

    # Category filters
    categories = plan.get("categories")
    if categories:
        # Quote each category name
        cats = ", ".join([f"'{c}'" for c in categories])
        where_clauses.append(f"c.CategoryName IN ({cats})")

    where_sql = ""
    if where_clauses:
        where_sql = "WHERE " + " AND ".join(where_clauses) + " "

    # KPI-specific SELECT
    if kpi == "AOV":
        # Average Order Value = total revenue / number of distinct orders
        select_sql = (
            "SELECT "
            "SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) "
            "/ COUNT(DISTINCT o.OrderID) AS AOV "
        )
    elif kpi == "Revenue" or kpi is None:
        # Default to revenue
        select_sql = (
            "SELECT "
            "SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS Revenue "
        )
    else:
        # For now, treat unknown KPIs as revenue
        select_sql = (
            "SELECT "
            "SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS Metric "
        )

    sql = select_sql + base_from + where_sql + ";"

    state.sql = sql
    return state


# --------- SQL executor node ---------


def sql_executor_node(state: AgentState) -> AgentState:
    """
    Execute state.sql and store results in state.sql_result.
    Includes a simple retry loop (up to 2 attempts).
    """
    if not state.sql:
        return state

    max_attempts = 2

    for attempt in range(max_attempts):
        res = run_sql(state.sql)
        state.attempts += 1  # track how many times we tried SQL

        if res.error:
            # Record the error
            state.errors.append(res.error)

            # If this was the last attempt, store empty result and stop
            if attempt == max_attempts - 1:
                state.sql_result = {"columns": [], "rows": []}
                break

            # Here is where you could add "repair" logic later
            # (e.g., adjusting the SQL if you detect a specific error).
            # For now, we just retry the same SQL once.
        else:
            # Success: convert sqlite Row objects to plain tuples
            rows = [tuple(r) for r in res.rows]
            state.sql_result = {"columns": res.columns, "rows": rows}
            break

    return state


# --------- Synthesizer node ---------


def synthesizer_node(state: AgentState) -> AgentState:
    """
    Turn sql_result + plan + retrieved_docs into:
      - final_answer
      - citations
      - explanation
      - confidence

    Uses rule-based logic by default.
    If USE_PHI3_SYNTH=1 and phi-3 is configured, we call the LLM
    to rewrite the explanation (and RAG-only answers) more naturally.
    """

    use_llm = os.getenv("USE_PHI3_SYNTH", "0") == "1"

    # --------- Case 1: RAG-only questions (policy, definitions, etc.) ---------
    if state.route == "rag":
        if state.retrieved_docs:
            top = state.retrieved_docs[0]
            # Base rule-based answer
            base_answer = top["text"]
            state.final_answer = base_answer
            state.citations = [top["id"]]
            state.explanation = "Answered from marketing/calendar/policy documents."
            state.confidence = 0.6

            # Optional: let phi-3 phrase the answer more clearly
            if use_llm:
                try:
                    system_prompt = (
                        "You are a helpful retail analytics assistant. "
                        "Rewrite the given policy or definition clearly and concisely. "
                        "Keep the meaning accurate and do not invent new facts."
                    )
                    user_prompt = f"Source text:\n{base_answer}\n\nRewrite this for a business user."
                    llm_answer = call_phi3(system_prompt, user_prompt)
                    state.final_answer = llm_answer
                except Exception as e:
                    state.errors.append(f"llm_synth_rag_error: {e}")
        else:
            state.final_answer = None
            state.citations = []
            state.explanation = "No relevant documents retrieved."
            state.confidence = 0.1
        return state

    # --------- Case 2: SQL or hybrid questions (numeric metrics) ---------
    rows = state.sql_result.get("rows") or []
    cols = state.sql_result.get("columns") or []

    if rows and cols:
        metric_value = rows[0][0]
        state.final_answer = float(metric_value) if metric_value is not None else None

        kpi = state.plan.get("kpi", "Metric")
        campaign = state.plan.get("campaign")

        # Base explanation (rule-based)
        if campaign:
            base_explanation = f"Computed {kpi} during {campaign} using Orders and Order Details."
        else:
            base_explanation = f"Computed {kpi} over all matching orders."

        state.explanation = base_explanation

        # Citations: DB tables + RAG docs
        db_tables = ["Orders", "Order Details", "Products", "Categories"]
        doc_ids = [d["id"] for d in state.retrieved_docs]
        state.citations = db_tables + doc_ids
        state.confidence = 0.8 if metric_value is not None else 0.3

        # Optional: ask phi-3 to rewrite the explanation nicely
        if use_llm:
            try:
                system_prompt = (
                    "You are a helpful retail analytics assistant. "
                    "Explain metrics clearly to non-technical business users."
                )
                user_prompt = (
                    f"Metric: {kpi}\n"
                    f"Value: {state.final_answer}\n"
                    f"Campaign: {campaign}\n"
                    f"Raw explanation: {base_explanation}\n\n"
                    "Rewrite this explanation in one or two clear sentences."
                )
                llm_expl = call_phi3(system_prompt, user_prompt)
                state.explanation = llm_expl
            except Exception as e:
                state.errors.append(f"llm_synth_sql_error: {e}")
    else:
        state.final_answer = None
        state.citations = []
        state.explanation = "SQL query returned no rows."
        state.confidence = 0.2

    return state

# --------- Quick manual test ---------


if __name__ == "__main__":
    examples = [
        "What is the return policy for Dairy products?",
        "Compute the average order value for all orders.",
        "During the Winter Classics campaign, what was the revenue for Dairy Products?",
        "During the Summer Beverages campaign, what were the sales of Beverages?",
    ]

    for i, q in enumerate(examples, start=1):
        st = AgentState(id=f"q{i}", question=q)

        # Route
        st = route_node(st)

        # Retrieve docs (for rag/hybrid)
        st = retriever_node(st)

        # Plan
        st = planner_node(st)

        # Only build/run SQL for sql or hybrid routes
        if st.route in ("sql", "hybrid"):
            st = nl_to_sql_node(st)
            st = sql_executor_node(st)

        # Synthesize final answer
        st = synthesizer_node(st)

        print(f"\nQ{i}: {q}")
        print("  -> route:", st.route)
        print("  -> plan:", st.plan)
        print("  -> sql:", st.sql)
        print("  -> sql_result:", st.sql_result)
        print("  -> final_answer:", st.final_answer)
        print("  -> explanation:", st.explanation)
        print("  -> citations:", st.citations)
        print("  -> confidence:", st.confidence)
        if st.errors:
            print("  -> errors:", st.errors)
