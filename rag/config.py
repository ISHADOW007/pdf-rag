"""All tunable settings in one place."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

if os.getenv("AI_PROVIDER", "gemini") != "gemini":
    raise ValueError("Only AI_PROVIDER=gemini is supported")
LLM_MODEL = os.getenv("AI_MODEL", "gemini-3.6-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2")
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # small cross-encoder, runs locally

STORAGE_DIR = ROOT / "storage"

CHUNK_WORDS = 180     # words per chunk
CHUNK_OVERLAP = 40    # words shared by neighbouring chunks
CANDIDATES = 20       # how many each search method returns before merging
TOP_K = 5             # chunks given to the LLM
RRF_K = 60            # standard constant for Reciprocal Rank Fusion
MAX_REWRITES = 2      # retries when retrieval is weak
