"""Central configuration. Everything can be overridden with environment variables / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# ---- data -------------------------------------------------------------------
# Point DOCUMENTS_DIR at your own folder of .docx (sub-folders per category) or .txt files.
DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", ROOT / "data" / "documents"))
VECTOR_STORE_DIR = Path(os.getenv("VECTOR_STORE_DIR", ROOT / "vector_store"))

# ---- models / vector store --------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")  # 384 dimensions
EMBEDDING_DIM = 384
DOC_COLLECTION = "natural_disasters_semantic"          # one vector per document (same name as the Colab one)
PASSAGE_COLLECTION = "natural_disasters_passages"      # one vector per passage (used by the RAG assistant)

# ---- LLM (optional) ---------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").lower()  # auto | gemini | openai | none
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ---- categories -------------------------------------------------------------
# folder name -> (short code, display name, icon)
CATEGORIES = {
    "Earthquakes": ("EQ", "Earthquakes", "🌍"),
    "Floods": ("FL", "Floods", "🌊"),
    "Hurricanes_Tornadoes": ("HT", "Hurricanes & Tornadoes", "🌪️"),
    "Wildfires": ("WF", "Wildfires", "🔥"),
    "Volcanic_Eruptions": ("VE", "Volcanic Eruptions", "🌋"),
}
CATEGORY_NAMES = [v[1] for v in CATEGORIES.values()]
CATEGORY_ICONS = {v[1]: v[2] for v in CATEGORIES.values()}

# Reference values from the existing 5-query Colab experiment (NOT live results).
REFERENCE_EVAL = {
    "Metric": ["Average P@5", "Average R@5", "MAP", "MRR"],
    "Keyword Search": [0.8400, 0.6021, 0.5697, 1.0000],
    "Semantic Search": [0.9200, 0.6557, 0.6457, 1.0000],
}

# A semantic passage score below this means "the documents do not cover this".
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.28"))
