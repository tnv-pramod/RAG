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

### C) `ask_adaptive.py` — match retrieval effort to the question

```
python ask_adaptive.py "hi there"                              # -> none (no lookup)
python ask_adaptive.py "what is the leave policy?"             # -> single retrieval
python ask_adaptive.py "compare the leave and remote policies" # -> multi retrieval
```

A classifier makes one small LLM call to judge how hard the question is, then
picks the cheapest strategy that will work. The terminal prints the chosen
strategy and why, so you can watch the adaptive decision happen.

**The three strategies — and where each gets its data:**

- **none (zero retrieval).** For greetings, small talk, simple math, or general
  knowledge the model already knows. It answers **straight from the LLM** — it
  touches **no data at all**: no document index, no database, no sources. (Code:
  `_direct_answer()` in `adaptive_pipeline.py`.)

- **single (one retrieval).** For a straightforward factual question. It calls
  `hybrid_search(question)` **once**, then re-ranks and answers. The data comes
  from your **built document index** — the Chroma vector store + the BM25 keyword
  index that `build_index.py` created from your Notion / PDF / `.txt` content.

- **multi (multi-step retrieval).** For complex, multi-part, or comparison
  questions. It first splits the question into 2–4 sub-questions, then calls
  `hybrid_search()` **once per sub-question**, merges all the results with RRF,
  re-ranks, and answers. The data comes from the **same** built document index as
  "single" — it just searches that index several times (once per sub-question) so
  it gathers evidence a single search would miss.

So both **single** and **multi** read from the **same place: the pre-built document
index (Chroma + BM25)**. The only difference is how many times they search it —
once vs. once-per-sub-question. **none** reads nothing.

Important: Adaptive RAG searches your **document index only** — it does **not**
query PostgreSQL. The SQL/database branch lives in `ask_branched.py` (below), not
here. And what's *in* that index depends on what you indexed: run `build_index.py`
(and optionally `embed_pdf.py`) first, or single/multi will have nothing to find.

```
                 ask_adaptive.py
                        │
                 classify difficulty
        ┌───────────────┼────────────────────────┐
        ▼               ▼                         ▼
      none            single                    multi
   answer from     hybrid_search ONCE      split → hybrid_search
   the LLM         (Chroma + BM25)         per sub-question → merge
   (no data)       → rerank → answer       (Chroma + BM25) → rerank → answer
```

### D) `ask_corrective.py` — grade the retrieval, and fix it if it's bad

```
python ask_corrective.py "what is our leave policy?"          # likely CORRECT
python ask_corrective.py "who won the 2023 cricket world cup?" # likely INCORRECT -> web
```

Corrective RAG (CRAG) doesn't blindly trust retrieval. It retrieves from the
document index, then **grades each chunk** for relevance and picks an action:

- **CORRECT** — every chunk is relevant → answer from those chunks.
- **AMBIGUOUS** — some relevant, some not → keep the good chunks **and** add a web
  search, then answer.
- **INCORRECT** — no chunk is relevant → discard them and answer from a **web
  search** instead.

The web search is the "correction" and uses DuckDuckGo (no API key —
`python -m pip install ddgs`). If it's unavailable, CRAG answers from whatever it
has. The terminal prints the grade (e.g. `1/4 chunks relevant -> AMBIGUOUS`).

### E) `ask_branched.py` — route across all sources (Notion + PDF + PostgreSQL)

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
- `ask_adaptive.py` — Adaptive RAG: classify difficulty, then answer with none/single/multi retrieval.
- `ask_corrective.py` — Corrective RAG: grade retrieval, correct with web search if it's poor.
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
- `reranker.py` — reorder candidates so the best chunks are first.
- `generator.py` — send chunks + question to the LLM to write the answer.
- `pipeline.py` — plain RAG orchestrator (used by `ask.py` and the eval).
- `condenser.py` — rewrite follow-ups into standalone questions.
- `user_memory.py` / `fact_extractor.py` — long-term per-user memory.
- `adaptive.py` / `adaptive_pipeline.py` — classify question difficulty and route to none/single/multi retrieval.
- `corrective.py` / `corrective_pipeline.py` — grade retrieved chunks; correct with web search when they're poor.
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
