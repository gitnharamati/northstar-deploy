"""Repository paths; makes the RAG Lead's `rag` package importable."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RAG_DIR = REPO / "northstar_rag"
DATA_DIR = Path(os.environ.get("NORTHSTAR_DATA", RAG_DIR / "data"))
INDEX_DIR = Path(os.environ.get("NORTHSTAR_INDEX", RAG_DIR / "index"))
RUNTIME_DIR = Path(os.environ.get("NORTHSTAR_RUNTIME", REPO / "runtime"))

if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))
