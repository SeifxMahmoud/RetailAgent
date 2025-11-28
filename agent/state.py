# agent/state.py

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AgentState(BaseModel):
    """
    Shared state object passed between graph nodes.
    This will be used by LangGraph later.
    """

    # Input
    id: Optional[str] = None
    question: str
    format_hint: Optional[Dict[str, Any]] = None  # from the eval JSONL

    # Routing
    route: Optional[str] = Field(default=None, description="rag | sql | hybrid")

    # RAG
    retrieved_docs: List[Dict[str, Any]] = Field(default_factory=list)
    # e.g. [{"id": "...", "source": "...", "text": "...", "score": 0.42, ...}]

    # Planning (dates, category, KPI etc.)
    plan: Dict[str, Any] = Field(default_factory=dict)

    # SQL
    sql: Optional[str] = None
    sql_result: Dict[str, Any] = Field(default_factory=dict)
    # e.g. {"columns": [...], "rows": [...]}

    # Final answer
    final_answer: Any = None
    explanation: Optional[str] = None
    citations: List[str] = Field(default_factory=list)
    confidence: float = 0.0

    # Error handling / retries
    attempts: int = 0
    errors: List[str] = Field(default_factory=list)
