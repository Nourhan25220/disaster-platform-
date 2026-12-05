"""Create (or refresh) the persistent ChromaDB vector store.

    python scripts/build_index.py            # builds only if documents/model changed
    python scripts/build_index.py --force    # rebuild from scratch
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.document_loader import load_documents  # noqa: E402
from src.semantic_search import build_index  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    build_index(docs, force=args.force)
