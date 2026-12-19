"""Rebuild the persisted ChromaDB collection (chroma_store/ is git-ignored).

Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
"""
from app.rag import build_index

facts = build_index()
print(f"collection built: count={facts['count']}, vector dimension={facts['dim']}, unit-length check passed "
      f"(norms {facts['min_norm']:.6f}..{facts['max_norm']:.6f}), embedder: {facts['embedder']}")
print(f"longest policy text {facts['max_len_text']} chars; longest indexed string {facts['max_len_indexed']} chars")
