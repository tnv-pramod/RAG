# Execution Flow — How This Project Works and How to Run It

This is a **RAG (Retrieval-Augmented Generation)** system: it answers questions
using *your own* content (Notion pages, PDFs, text files) and *your own* database
(PostgreSQL), instead of relying on what the language model happens to remember.

It has grown three capabilities on top of basic RAG:

- **Multiple sources** — Notion, PDF, `.txt`, and PostgreSQL.
- **Memory** — it can remember durable facts about a *user* across chats.
- **Branched retrieval** — a router sends each question to the right source(s).

---

## The one idea to hold onto: build time vs. query time

Everything splits into two phases that happen at different moments.

1. **Build time (indexing).** You run a script that reads your documents, turns
   them into small "chunks", converts each chunk into a vector (an *embedding*),
   and stores them in a local search index. This is the only time your documents
   are read and the only time you pay for embeddings.

2. **Query time (asking).** A user asks a question. The app searches the
   **already-built index** (and, for the database, runs live SQL) and writes an
   answer. It does **not** re-open your Notion/PDF/txt files at this point.

```
BUILD TIME                                QUERY TIME
----------                                ----------
Notion / PDF / txt                        your question
   → chunk → embed (OpenAI)                  → retrieve from the index / DB
   → store in Chroma + BM25                  → re-rank the best chunks
                                             → LLM writes a grounded answer
```

---

## Setup (do this once)

### 1. Install dependencies

Inside your virtual environment:

```
python -m pip install -r requirements.txt
```

### 2. Fill in `.env`

Open the `.env` file and set the keys for whatever sources you use:

| Key | What it's for | Where to get it |
|-----|---------------|-----------------|
| `OPENAI_API_KEY` | Embeddings + writing answers (always required) | platform.openai.com |
| `SOURCE_TYPE` | Default source for `build_index.py`: `notion`, `pdf`, or `txt` | you choose |
| `NOTION_API_KEY` | Read your Notion pages | notion.so/my-integrations |
| `NOTION_PAGE_ID` | The Notion page (and its sub-pages) to index | from the page URL |
| `POSTGRES_URL` | Connect to your database | `postgresql://user:pass@host:5432/db` |
| `POSTGRES_TABLES` | *(optional)* limit which tables SQL can read | comma-separated, blank = all |

PDFs need no key — just drop `.pdf` files into `data/pdfs`.

### 3. Verify your sources (optional but handy)

```
python check_sources.py
```

This prints exactly what the app loaded and tests the database connection —
useful when a source "isn't working".

---

## Building the index

Run this once, and again whenever your documents change a lot:

```
python build_index.py
```

It reads whatever `SOURCE_TYPE` points at, chunks + embeds everything, and writes
two indexes: **Chroma** (semantic/vector search) and **BM25** (keyword search).

To add PDFs on top of an existing index without a full rebuild:

```
python embed_pdf.py data/pdfs
```

---

## The three ways to ask a question

### A) `ask.py` — one question, no memory

```
python ask.py "What is the remote work policy?"
```

Searches the document index, re-ranks, and prints a cited answer. This is plain
RAG. (The evaluation harness uses this path.)

### B) `chat.py` — a chat that remembers *you*

```
python chat.py priya
```

The argument is a **user id**. As you chat, the bot extracts durable facts about
you ("prefers short answers", "is a Python beginner") and stores them. In any
future chat under the same user id — even days later — it recalls those facts and
tailors its answers. Commands while chatting: `/facts`, `/forget`, `/exit`.

### C) `ask_branched.py` — route across all sources (Notion + PDF + PostgreSQL)

```
python ask_branched.py "What does the handbook say about response times?"
python ask_branched.py "How many active users do we have?"
```

A router decides which source(s) fit the question, each retrieves in its own way,
and the results merge into one answer. Document sources are searched by meaning;
PostgreSQL is queried with live SQL.

---

## Keeping content fresh (cheap incremental updates)

Full rebuilds re-embed everything. These scripts update just one thing, so you
only pay to embed what changed:

| Command | What it does |
|---------|--------------|
| `python embed_page.py <notion-url-or-id>` | Add/update ONE Notion page |
| `python embed_page.py <url> --with-subpages` | That page plus its sub-pages |
| `python embed_pdf.py "C:/path/file.pdf"` | Add/update a PDF (or a folder) |
| `python remove_page.py <notion-url-or-id>` | Remove a deleted Notion page from the index |

Each of these refreshes the BM25 keyword index for free (no embedding cost).

---

## How the pieces work

### Retrieval (documents)

Two searches run together and are merged — this is **hybrid retrieval**:

- **Vector search** (Chroma) finds chunks whose *meaning* matches the question.
- **Keyword search** (BM25) finds chunks that share *exact words* (names, codes).

Their rankings are combined with **Reciprocal Rank Fusion (RRF)**, then a
**re-ranker** (the chat model) orders the shortlist and keeps the best few, which
go to the LLM to write the answer. Embedding happens twice overall: once at build
time (documents) and once per question (the query) — but only for vector search;
keyword search needs no embedding.

**HyDE (Hypothetical Document Embeddings).** When `USE_HYDE` is on (default), the
vector side doesn't embed your raw question — first the LLM writes a short,
confident *hypothetical answer*, and that passage is embedded instead. A
hypothetical answer reads like the real documents, so its vector lands closer to
the true answer chunks and retrieval improves. The hypothetical may be factually
wrong; that's fine — it's only a better *search probe* and is never shown or used
as the answer. Keyword search still uses the original question. HyDE costs one
small extra LLM call per query; set `USE_HYDE = False` in `config.py` to turn it
off. (See `src/hyde.py`.)

### Long-term user memory

Memory is a **separate** store from your documents:

- The **document index** holds your *knowledge* (what is true).
- **User memory** (a Chroma collection keyed by `user_id`) holds durable *facts
  about a person* (who you're talking to). It's used to tailor *how* an answer is
  phrased, not as a source of facts to answer from.

After each of your messages, an LLM step extracts durable facts and saves them;
on future questions, the relevant ones are recalled and added to the prompt.

### Branched RAG (the router + sources)

```
question
  → router picks source(s)          (router.py)
  → each branch retrieves its way:
      notion / pdf  → hybrid search over embeddings (filtered to that source)
      postgres      → safe read-only SQL (NOT embedded)
  → merge (RRF) → re-rank → LLM answer
```

- **Notion / PDF branches** search only their own chunks (each chunk is tagged
  with a `source_type` so the branches stay separate).
- **PostgreSQL branch** is different: structured data isn't embedded, it's
  *queried*. The system reads your table/column names, asks the LLM to write ONE
  read-only `SELECT`, and runs it. Safety is enforced hard: only a single
  `SELECT` is allowed (no INSERT/UPDATE/DELETE/DROP, no stacked statements), it
  runs in a read-only session, and results are row-capped. If you type a `SELECT`
  yourself, it runs verbatim (bypassing the LLM). It also puts your schema on the
  search path, so table names resolve without a schema prefix.

---

## File map

**Entry points (run these)**

- `build_index.py` — full (re)build of the document index.
- `ask.py` — ask one question (plain RAG).
- `chat.py` — chat with long-term user memory.
- `ask_branched.py` — ask across Notion + PDF + PostgreSQL.
- `embed_page.py` / `embed_pdf.py` — add/update one Notion page / PDF incrementally.
- `remove_page.py` — remove a page from the index.
- `check_sources.py` — diagnose what's configured and test the DB connection.

**Core (`src/`)**

- `ingest.py` — pick the loader by `SOURCE_TYPE`, split text into chunks.
- `notion_loader.py` / `pdf_loader.py` — read Notion pages / PDFs into text.
- `vector_store.py` — embed + store chunks in Chroma; per-source filtering.
- `keyword_store.py` — build + search the BM25 keyword index.
- `hybrid_retriever.py` — run vector + keyword search and merge (RRF).
- `hyde.py` — write a hypothetical answer to embed as a better vector-search probe.
- `reranker.py` — reorder candidates so the best chunks are first.
- `generator.py` — send chunks + question to the LLM to write the answer.
- `pipeline.py` — plain RAG orchestrator (used by `ask.py` and the eval).
- `condenser.py` — rewrite follow-ups into standalone questions.
- `user_memory.py` / `fact_extractor.py` — long-term per-user memory.
- `router.py` — choose which branches to search.
- `postgres_retriever.py` — safe read-only text-to-SQL for the DB branch.
- `branched_pipeline.py` — Branched RAG orchestrator (used by `ask_branched.py`).

**Config & data**

- `config.py` — all settings in one place. `.env` — your secrets/keys.
- `data/` — sample `.txt` docs and the `pdfs/` drop folder.
- `chroma_db/`, `bm25_index.pkl` — the built indexes (generated).
- `eval/`, `tests/` — evaluation harness and unit tests.

---

## Troubleshooting

- **"You added content but answers don't reflect it."** The index is a snapshot —
  run `build_index.py` or the matching `embed_*` script.
- **A deleted Notion page still appears.** Run `remove_page.py` for it.
- **A PDF added nothing / "no extractable text".** It's a scanned (image) PDF and
  needs OCR before it can be indexed.
- **`ModuleNotFoundError`.** A dependency isn't installed in the active
  environment — `python -m pip install -r requirements.txt` with the venv active.
- **PostgreSQL branch returns nothing.** Run `python check_sources.py` — it shows
  the database/user you actually connected as and which tables are visible. Common
  causes: wrong database in `POSTGRES_URL`, a login without read permission, a
  case-sensitive schema/table name, or (on the command line) the shell stripping
  quotes — prefer the natural-language question or unquoted table names.
