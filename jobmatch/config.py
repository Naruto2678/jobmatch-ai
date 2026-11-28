"""All settings come from environment variables (see .env.example).
Other modules read these as `config.X` at call time, so tests can override them."""
import os

DB_PATH = os.getenv("JOBMATCH_DB", "data/jobmatch.db")
EMBEDDER = os.getenv("EMBEDDER", "st")  # "st" = sentence-transformers, "hash" = lightweight fallback
ST_MODEL = os.getenv("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK = os.getenv("RERANK", "0") == "1"  # optional cross-encoder reranking
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")  # set to a current Gemini model if this is retired
MAX_TOOL_STEPS = int(os.getenv("MAX_TOOL_STEPS", "5"))
AUTO_INGEST_CSV = os.getenv("AUTO_INGEST_CSV", "")  # ingested on startup if the DB is empty
MAX_UPLOAD_MB = 10
