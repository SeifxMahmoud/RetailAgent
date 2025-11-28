#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from agent.langgraph_hybrid import build_hybrid_graph
from agent.state import AgentState


def load_jsonl(path: Path):
    """Read a JSONL file and yield each line as a dict."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: Path, rows):
    """Write a list of dicts to a JSONL file."""
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row))
            f.write("\n")


def run_batch(input_path: Path, output_path: Path):
    # Build the LangGraph app once
    app = build_hybrid_graph()

    outputs = []

    for record in load_jsonl(input_path):
        qid = record.get("id")
        question = record.get("question", "")
        format_hint = record.get("format_hint", None)

        # Build initial AgentState and convert to dict for LangGraph
        initial_state = AgentState(
            id=qid,
            question=question,
            format_hint=format_hint,
        ).model_dump()

        # Run the graph
        result: Dict[str, Any] = app.invoke(initial_state)

        # Prepare output in the required schema
        out_row = {
            "id": qid,
            "final_answer": result.get("final_answer"),
            "sql": result.get("sql"),
            "confidence": result.get("confidence"),
            "explanation": result.get("explanation"),
            "citations": result.get("citations", []),
        }

        outputs.append(out_row)

    # Write all results to JSONL
    write_jsonl(output_path, outputs)


def main():
    parser = argparse.ArgumentParser(description="Hybrid retail analytics agent CLI")
    parser.add_argument(
        "--batch",
        type=str,
        required=True,
        help="Path to input JSONL file with questions.",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Path to output JSONL file to write answers.",
    )

    args = parser.parse_args()

    input_path = Path(args.batch)
    output_path = Path(args.out)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    run_batch(input_path, output_path)


if __name__ == "__main__":
    main()
