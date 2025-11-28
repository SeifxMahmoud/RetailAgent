from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Data Structures

@dataclass
class DocumentChunk:
    id: str           # chunk0
    source: str       # marketing_calendar
    text: str
    meta: Dict[str, Any]


# Load and chunk docs

def _project_root() -> Path:
   
    return Path(__file__).resolve().parents[2]


DOCS_DIR = _project_root() / "docs"


def _read_markdown_files() -> List[DocumentChunk]:
    chunks: List[DocumentChunk] = []

    for md_path in DOCS_DIR.glob("*.md"):
        source_name = md_path.stem  
        text = md_path.read_text(encoding="utf-8")

        # chunking: split on blank lines
        raw_chunks = [c.strip() for c in text.split("\n\n") if c.strip()]

        for i, chunk_text in enumerate(raw_chunks):
            chunk_id = f"{source_name}::chunk{i}"
            chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    source=source_name,
                    text=chunk_text,
                    meta={"filename": md_path.name, "index": i},
                )
            )

    return chunks


ALL_CHUNKS: List[DocumentChunk] = _read_markdown_files()


# tfidf index

# We index only the chunk texts
_vectorizer = TfidfVectorizer(stop_words="english")
_doc_texts = [c.text for c in ALL_CHUNKS]

if _doc_texts:
    _tfidf_matrix = _vectorizer.fit_transform(_doc_texts)
else:
    # empty matrix if no docs
    _tfidf_matrix = None


# --------- Public retrieval function ---------

def retrieve(query: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    Retrieve top-k relevant document chunks for a natural language query.

    Returns a list of dicts:
    [
      {
        "id": "...",
        "source": "...",
        "text": "...",
        "score": 0.42,
        "meta": {...}
      },
      ...
    ]
    """
    if not query.strip():
        return []

    if not ALL_CHUNKS or _tfidf_matrix is None:
        return []

    query_vec = _vectorizer.transform([query])
    # cosine_similarity returns a 1 x N array
    sims = cosine_similarity(query_vec, _tfidf_matrix)[0]

    # Get indices of top-k scores
    top_indices = sims.argsort()[::-1][:k]

    results: List[Dict[str, Any]] = []
    for idx in top_indices:
        chunk = ALL_CHUNKS[idx]
        score = float(sims[idx])

        results.append(
            {
                "id": chunk.id,
                "source": chunk.source,
                "text": chunk.text,
                "score": score,
                "meta": chunk.meta,
            }
        )

    return results


# manual test when running this file directly
if __name__ == "__main__":
    print(f"Loaded {len(ALL_CHUNKS)} chunks from {DOCS_DIR}")
    q = "Beverages campaign in winter"
    hits = retrieve(q, k=3)
    print(f"\nQuery: {q}\n")
    for h in hits:
        print(f"[{h['score']:.3f}] {h['id']}")
        print(h["text"])
        print("-" * 40)
