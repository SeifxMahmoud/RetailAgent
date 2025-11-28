from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


DB_PATH = _project_root() / "data" / "northwind.db"


@dataclass
class SQLResult:
    columns: List[str]
    rows: List[tuple]
    error: Optional[str] = None


# Connection 

def get_connection(readonly: bool = True) -> sqlite3.Connection:
    """
    Open a SQLite connection to the Northwind DB.
    By default, open in read-only mode for safety.
    """
    if readonly:
        uri = f"file:{DB_PATH.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    else:
        conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row  # so we can get column names easily
    return conn


# Schema inspection 

def get_schema() -> Dict[str, List[str]]:
    """
    Return a mapping: {table_name: [col1, col2, ...]}
    Useful for NL->SQL generation.
    """
    schema: Dict[str, List[str]] = {}

    conn = get_connection()
    try:
        cursor = conn.cursor()

        # Get list of tables but ignore sqlite internal ones
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        )
        tables = [r[0] for r in cursor.fetchall()]

        for table in tables:
            # Quote the table name to handle spaces, e.g. "Order Details"
            cursor.execute(f'PRAGMA table_info("{table}");')
            cols = [row["name"] for row in cursor.fetchall()]
            schema[table] = cols

    finally:
        conn.close()

    return schema



# Run SQL 

def run_sql(query: str, params: Optional[tuple] = None) -> SQLResult:
    conn = get_connection()
    try:
        cursor = conn.cursor()
        if params is None:
            cursor.execute(query)
        else:
            cursor.execute(query, params)

        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description] if cursor.description else []

        return SQLResult(columns=columns, rows=rows, error=None)

    except Exception as e:
        return SQLResult(columns=[], rows=[], error=str(e))

    finally:
        conn.close()


# Manual test

if __name__ == "__main__":
    print(f"Using DB at: {DB_PATH}")
    print("\n--- Schema preview ---")
    schema = get_schema()
    for table, cols in schema.items():
        print(f"{table}: {cols}")

    print("\n--- Sample query: first 5 orders ---")
    res = run_sql("SELECT * FROM Orders LIMIT 5;")
    if res.error:
        print("Error:", res.error)
    else:
        print("Columns:", res.columns)
        for row in res.rows:
            print(tuple(row))
