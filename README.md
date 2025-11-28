# RetailAgent – Hybrid RAG + SQL Agent + DSPy

This project is a small **hybrid retail analytics agent** I built for a DSPy-style assignment.

The agent can answer business questions about a Northwind-style store by:

- Reading from 4 markdown documents (marketing calendar, catalog, KPI definitions, return policy).
- Querying a SQLite database (Northwind).
- Routing each question to:
  - RAG (documents only),
  - SQL (database only), or
  - a hybrid path (documents + SQL).
- Optionally using a **local LLM** (phi-3 or llama3 via Ollama) to rewrite answers in clearer English.

Everything runs locally. There are **no calls to external APIs**.

---

## Project Structure

```text
RetailAgent/
│
├── agent/
│   ├── graph_hybrid.py           # Core node logic (router, planner, NL→SQL, SQL executor, synthesizer)
│   ├── langgraph_hybrid.py       # LangGraph wiring (build_hybrid_graph)
│   ├── state.py                  # AgentState (shared state across nodes)
│   ├── llm_phi3.py               # Wrapper for local Ollama model (phi-3 / llama3)
│   │
│   ├── rag/
│   │   └── retrieval.py          # Loads docs, chunks them, simple TF-IDF retriever
│   │
│   └── tools/
│       └── sqlite_tool.py        # Database schema helper and run_sql() function
│
├── data/
│   └── northwind.db              # SQLite database (Orders, Order Details, Products, Categories, ...)
│
├── docs/
│   ├── marketing_calendar.md     # Summer Beverages 1997, Winter Classics 1997
│   ├── catalog.md                # Category descriptions
│   ├── kpi_definitions.md        # KPI definitions (AOV, Revenue, etc.)
│   └── product_policy.md         # Return and product policy
│
├── sample_questions_hybrid_eval.jsonl   # Example questions for evaluation
├── run_agent_hybrid.py                 # CLI entrypoint
├── requirements.txt
└── README.md
# ⚙️ Environment Setup

### 1. Create & activate virtual environment

```bat
cd RetailAgent
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```bat
pip install --upgrade pip
pip install -r requirements.txt
pip install ollama
```

### 3. Make sure Ollama is running

- Open the **Ollama app**, or  
- Run manually:

```bat
ollama serve
```

### 4. Pull a local model (phi-3 or llama3.2)

```bat
ollama pull phi3
```

or

```bat
ollama pull llama3.2
```

### 5. Enable LLM rewriting in the agent

In the same terminal:

```bat
set USE_PHI3_SYNTH=1
set OLLAMA_MODEL=phi3
```

(Or `OLLAMA_MODEL=llama3.2` if using llama3.2.)

---

# 🧠 How the Hybrid Agent Works

The hybrid agent is a **LangGraph StateGraph** that routes questions through three possible pipelines:

```
                ┌─────────────┐
                │   router     │
                └──────┬──────┘
     ┌──────────────────┼───────────────────┐
     │                  │                   │
  (RAG)              (SQL)              (Hybrid)
     │                  │                   │
┌────▼─────┐        ┌───▼───┐          ┌────▼────┐
│retriever │        │planner│          │retriever│
└────▲─────┘        └───┬───┘          └────▲────┘
     │                  │                   │
     │                  ▼                   ▼
     │              nl_to_sql           nl_to_sql
     │                  │                   │
     │                  ▼                   ▼
     │              sql_executor       sql_executor
     │                  │                   │
     └──────────────────┴───────────────┬───┘
                                        ▼
                                 synthesizer
                                        ▼
                                  final answer
```

### Router  
Determines whether the question needs:

- **RAG** (return policy, definitions)
- **SQL** (metrics like AOV)
- **Hybrid** (campaign + categories + KPI → SQL + RAG)

### Retriever  
Loads chunks from 4 markdown docs using TF-IDF.

### Planner  
Extracts:

- KPI  
- Category filters  
- Campaign/dates  
- Any required SQL behavior

### NL→SQL  
Builds queries like:

```sql
SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS Revenue
FROM Orders o
JOIN "Order Details" od ON o.OrderID = od.OrderID
JOIN Products p ON od.ProductID = p.ProductID
JOIN Categories c ON p.CategoryID = c.CategoryID
WHERE o.OrderDate BETWEEN '2016-12-01' AND '2016-12-31'
  AND c.CategoryName IN ('Dairy Products', 'Confections');
```

### SQL Executor  
Runs queries with retry handling.

### Synthesizer  
- Formats final answer  
- Attaches citations  
- Optionally rewrites the explanation using **phi-3 (Ollama)**

---

# 🦾 Local LLM Integration (phi-3 / Ollama)

### Controlled by two environment variables:

```bat
set USE_PHI3_SYNTH=1
set OLLAMA_MODEL=phi3
```

### What the LLM does

- **RAG answers** (e.g., return policy): rewritten into natural business language  
- **SQL answers**: explanation rewritten into short clear sentences  
- **Numeric results** remain unchanged (always taken from SQL)

### Example:

Without LLM:

```
final_answer: "# Returns & Policy"
```

With LLM:

```
final_answer:
"Our return process allows customers to send back items within 30 days...
```

---

# 🚀 Running the Agent (CLI)

The main entrypoint is:

```bat
python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl
```

This reads each question, runs the LangGraph agent, and writes each result as a JSON object.

---

# 📄 Evaluation Input Format (JSONL)

Each line:

```json
{"id": "q1", "question": "What is the return policy for Dairy products?", "format_hint": null}
```

Your `sample_questions_hybrid_eval.jsonl` contains 6 questions:

```json
{"id": "q1", "question": "What is the return policy for Dairy products?", "format_hint": null}
{"id": "q2", "question": "Compute the average order value for all orders.", "format_hint": null}
{"id": "q3", "question": "During the Winter Classics campaign, what was the revenue for Dairy Products?", "format_hint": null}
{"id": "q4", "question": "During the Summer Beverages campaign, what were the sales of Beverages?", "format_hint": null}
{"id": "q5", "question": "During the Winter Classics campaign, what was the total revenue for all categories included in that campaign?", "format_hint": null}
{"id": "q6", "question": "Explain what Average Order Value (AOV) means for this retailer and how it is calculated.", "format_hint": null}
```

---

# 📄 Evaluation Output Example

Each line looks like this:

```json
{
  "id": "q3",
  "final_answer": 954635.78,
  "sql": "SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS Revenue ...",
  "confidence": 0.8,
  "explanation": "During the Winter Classics 1997 campaign, total revenue was...",
  "citations": ["Orders", "Order Details", "Products", "Categories", "marketing_calendar::chunk2"]
}
```

---

# 📝 Notes for Assessors

- The agent uses **deterministic rule-based components** for routing, planning, NL→SQL, and SQL execution.
- A **local LLM** (phi-3 via Ollama) optionally rewrites final answers for clarity.
- No external API calls are made.
- The SQL engine is SQLite, run through `sqlite_tool.py`.
- LangGraph manages the entire flow using explicit state mutation.
- The JSONL outputs meet the required evaluation format.

---

# 🎯 Summary

This project demonstrates:

- RAG over structured business documents  
- SQL analytics from a retail dataset  
- A hybrid reasoning agent  
- A full LangGraph pipeline  
- Integration with a local LLM for explanation refinement  
- Deterministic + generative components working together  
- Complete CLI-based evaluation  