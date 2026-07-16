"""
Central config for the RAG pipeline.

Change values here instead of hunting through every file. Each section is
labeled with the phase from the project plan it belongs to.
"""
import os
from dotenv import load_dotenv

load_dotenv(override=True)  # reads .env into environment variables (overrides any stale OS-level vars)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# --- Phase 1: where documents come from ---
# "txt"    -> read .txt files from DATA_DIR (the original behaviour)
# "notion" -> read pages from Notion (see src/notion_loader.py)
# "pdf"    -> read .pdf files from PDF_DIR (see src/pdf_loader.py)
SOURCE_TYPE = os.getenv("SOURCE_TYPE", "notion")

# --- Phase 1: Notion source ---
NOTION_API_KEY = os.getenv("NOTION_API_KEY")           # from notion.so/my-integrations
NOTION_PAGE_ID = os.getenv("NOTION_PAGE_ID")           # read this page + all sub-pages (recommended)
NOTION_DATABASE_ID = os.getenv("NOTION_DATABASE_ID")   # OR read every row of a database

# --- Phase 1: chunking ---
CHUNK_SIZE_TOKENS = 650       # notes said 500-800 tokens; 650 is the middle
CHUNK_OVERLAP_TOKENS = 100    # notes said ~100 token overlap between chunks

# --- Phase 1: models ---
EMBEDDING_MODEL = "text-embedding-3-small"   # cheap + good enough for most docs
CHAT_MODEL = "gpt-4o-mini"                    # cheap + fast; swap for gpt-4o for higher accuracy

# --- Phase 1: storage locations ---
DATA_DIR = "data/sample_docs"
PDF_DIR = "data/pdfs"          # drop PDF files here (used when SOURCE_TYPE = "pdf")
VECTOR_DB_DIR = "chroma_db"
BM25_INDEX_PATH = "bm25_index.pkl"
COLLECTION_NAME = "rag_docs"

# --- Phase 2: hybrid retrieval + re-ranking ---
TOP_K_VECTOR = 8       # chunks pulled from vector (semantic) search
TOP_K_BM25 = 8          # chunks pulled from BM25 (keyword) search
TOP_K_RERANK_IN = 10    # candidates (after merging both lists) sent into the re-ranker
TOP_K_FINAL = 4          # chunks that actually get sent to the LLM to answer with
RRF_K = 60                # standard constant for Reciprocal Rank Fusion (60 is the usual default)

# --- Phase 8: Corrective RAG (CRAG) ---
# After retrieval, each chunk is graded for relevance. If the retrieved chunks are
# poor, a web search is used to "correct" the context before answering.
CORRECTIVE_WEB_RESULTS = 5      # how many web results to fetch in the correction step

# --- Phase 7: Adaptive RAG ---
# The classifier routes each question to "none" (answer directly), "single"
# (one retrieval), or "multi" (break into sub-questions, retrieve for each).
ADAPTIVE_MAX_SUBQUESTIONS = 4   # cap sub-questions in the "multi" strategy

# --- Phase 2: prompts ---
PROMPT_VERSION = "v1"
PROMPT_PATH = f"src/prompts/answer_prompt_{PROMPT_VERSION}.yaml"

# --- Phase 3: evaluation / CI gate ---
FAITHFULNESS_THRESHOLD = 0.8   # CI fails the build if the average score drops below this

# --- Phase 4: conversation memory (live transcript window) ---
MEMORY_MAX_TURNS = 6           # how many recent Q&A turns of the CURRENT chat to use
                               # for resolving follow-ups (kept in RAM, not persisted)

# --- Phase 5: Branched RAG (route the query to the right source) ---
# The sources the router can choose from. notion + pdf are searched semantically
# (they're embedded); postgres is queried with safe read-only SQL (not embedded).
BRANCHES = ["notion", "pdf", "postgres"]
TOP_K_PER_BRANCH = 5           # results pulled from each branch before merging

# PostgreSQL source (structured/tabular data)
POSTGRES_URL = os.getenv("POSTGRES_URL")            # postgresql://user:pass@host:5432/dbname
POSTGRES_TABLES = os.getenv("POSTGRES_TABLES", "")  # optional: limit which tables SQL can see
POSTGRES_MAX_ROWS = 20                              # hard cap on rows any query may return

# --- Phase 4: long-term user memory ---
# Durable facts about each user, stored as embeddings in their own Chroma
# collection (reuses VECTOR_DB_DIR), tagged by user_id. Recalled into any future
# chat so the assistant "remembers the person", not just the current conversation.
USER_MEMORY_COLLECTION = "user_memory"
USER_MEMORY_TOP_K = 5          # how many relevant user facts to recall per question
