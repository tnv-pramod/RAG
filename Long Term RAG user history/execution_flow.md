# Execution Flow — How This RAG Project Runs and Works

This document explains, in plain language, how to run the project, what happens
under the hood, and — importantly — what actually happens when a user asks a
question.

---

## The one big idea to understand first

There are **two completely separate phases**, and they happen at different times:

1. **Build time (indexing)** — you run a script that reads your source content
   (Notion, PDFs, or .txt files), converts it into a searchable index, and saves
   that index to disk. This is when your sources are touched. This is when
   OpenAI embedding costs happen.

2. **Query time (asking)** — a user asks a question. The app searches the
   **already-built index** and writes an answer. **It does NOT open Notion, PDFs,
   or .txt files at this point.**

Keep these two phases separate in your mind and everything else makes sense.

---

## Quick answer: "When a user queries, does it go to PDF, txt, or Notion first?"

**None of them.** A user query never goes to a PDF, a .txt file, or Notion.

Here's why. During build time, every source — whether a Notion page, a PDF, or a
.txt file — is chopped into small pieces ("chunks") and stored together in the
same two indexes:

- **Chroma** (the vector database, for meaning-based search)
- **BM25** (the keyword index, for exact-word search)

Once a chunk is in the index, it no longer "remembers" that it came from a PDF vs
Notion in any way that affects search order. A chunk from a PDF and a chunk from a
Notion page sit side by side as equal citizens. Each chunk keeps a `source` label
(so answers can be cited), but that label does **not** create any priority.

So when a question comes in, the app does **not** pick a source type first. It
searches the whole index and ranks chunks purely by **how well they match the
question** — regardless of whether they originally came from PDF, txt, or Notion.

If the best-matching chunk happens to come from a PDF, that PDF chunk wins. If it
comes from Notion, that wins. It is decided by relevance, not by source type.

---

## The full picture in a diagram

```
BUILD TIME (you run this when content changes)
------------------------------------------------
  Notion pages ┐
  PDF files    ├──► load & extract text ──► split into chunks ──► embed (OpenAI)
  .txt files   ┘                                                        │
                                                                        ▼
                                              ┌───────────────────────────────┐
                                              │  Chroma (vector DB)  +  BM25   │  ← the "index"
                                              └───────────────────────────────┘
                                                        (saved to disk)

QUERY TIME (every time a user asks something)
------------------------------------------------
  user question
        │
        ▼
  ┌─────────────────────┐     ┌──────────────────────┐
  │ vector search       │     │ keyword search       │
  │ (Chroma, by meaning)│     │ (BM25, by exact word)│     ← both run, in parallel
  └─────────┬───────────┘     └───────────┬──────────┘
            └──────────────┬──────────────┘
                           ▼
                merge the two rankings (RRF)
                           ▼
                re-rank, keep the top few chunks
                           ▼
                send those chunks + question to the LLM
                           ▼
                   written answer + sources
```

Notice the sources (Notion/PDF/txt) only appear in the **top** half. The bottom
half — what runs on every user question — never touches them.

---

## How to run the project

### 1. One-time setup

Install the dependencies (do this inside your virtual environment):

```
python -m pip install -r requirements.txt
```

Then open the `.env` file and fill in your keys:

- `OPENAI_API_KEY` — always required (used for embeddings and for writing answers).
- `SOURCE_TYPE` — choose your main source for a full build: `"notion"`, `"pdf"`, or `"txt"`.
- If using Notion: `NOTION_API_KEY` and `NOTION_PAGE_ID` (or `NOTION_DATABASE_ID`).
- If using PDFs: put your PDF files in the `data/pdfs` folder.

### 2. Build the index (do this first, and again whenever content changes a lot)

```
python build_index.py
```

This reads your `SOURCE_TYPE` source, chunks it, embeds it, and saves the Chroma
and BM25 indexes. Running it again rebuilds everything from scratch (simple and
always correct).

### 3. Ask questions

```
python ask.py "What is the mentor response time policy?"
```

This is the query-time flow. It prints an answer and the sources it used.

---

## Adding or changing content cheaply (without a full rebuild)

Full rebuilds re-embed everything, which costs a little money and time. These
scripts let you update just one thing, so you only pay to embed what changed:

| Script | What it does | Example |
|--------|--------------|---------|
| `embed_page.py` | Add/update ONE Notion page (only that page is embedded) | `python embed_page.py <notion-url-or-id>` |
| `embed_page.py --with-subpages` | That page plus all its sub-pages | `python embed_page.py <url> --with-subpages` |
| `embed_pdf.py` | Add/update a PDF (or a folder of PDFs) | `python embed_pdf.py "C:/path/file.pdf"` |
| `remove_page.py` | Remove a deleted Notion page from the index (free) | `python remove_page.py <notion-url-or-id>` |

These all work **on top of** the existing index. For example, you can build your
base index from Notion, then add a few PDFs with `embed_pdf.py` — and now your
index contains both, searchable together. Each script also refreshes the BM25
keyword index for free (no embedding cost), so both indexes stay in sync.

---

## What each file does (the map)

**Build-time pieces**

- `config.py` — all settings in one place (source type, keys, chunk sizes, paths).
- `src/notion_loader.py` — reads Notion pages into text.
- `src/pdf_loader.py` — reads PDF files into text.
- `src/ingest.py` — picks the right loader based on `SOURCE_TYPE`, then splits text into chunks.
- `src/vector_store.py` — embeds chunks (via OpenAI) and stores them in Chroma; also deletes/reads chunks.
- `src/keyword_store.py` — builds and searches the BM25 keyword index.
- `build_index.py` — the full build script that ties the above together.
- `embed_page.py`, `embed_pdf.py`, `remove_page.py` — the incremental update scripts.

**Query-time pieces**

- `ask.py` — the command-line entry point for asking a question.
- `src/pipeline.py` — the orchestrator: retrieve → re-rank → generate.
- `src/hybrid_retriever.py` — runs vector + keyword search and merges them (RRF).
- `src/reranker.py` — reorders the merged candidates so the best chunks are first.
- `src/generator.py` — sends the top chunks + question to the LLM to write the answer.

**Memory-layer pieces (optional)**

- `chat.py` — interactive chat keyed by user id; remembers durable facts about the user.
- `src/user_memory.py` — stores/recalls per-user facts as embeddings in their own Chroma collection.
- `src/fact_extractor.py` — uses the LLM to pull durable facts about the user out of a message.
- `src/condenser.py` — rewrites a follow-up into a standalone question so retrieval still works.

---

## Step-by-step: what happens on a single question

Using `python ask.py "What is the refund window?"` as an example:

1. `ask.py` hands the question to `pipeline.ask()`.
2. `hybrid_search()` runs **two** searches over the pre-built index:
   - **Vector search** in Chroma finds chunks whose *meaning* is close to the question.
   - **Keyword search** in BM25 finds chunks that share *exact words* (like "refund").
3. The two ranked lists are merged with **Reciprocal Rank Fusion (RRF)** — a fair
   way to combine two rankings without manually tuning weights.
4. The **re-ranker** takes the merged shortlist and orders it by relevance, keeping
   only the top few chunks (set by `TOP_K_FINAL` in config).
5. Those few chunks plus the question go to the LLM, which writes an answer
   **grounded in those chunks** and lists which chunks it used as sources.

At no point in steps 1–5 is Notion, a PDF, or a .txt file opened. Everything comes
from the index that was built earlier.

---

## The long-term user memory layer (optional)

Plain RAG (`ask.py`) answers every question in isolation — it has no idea who is
asking. The memory layer sits **on top** of the same pipeline and makes the
assistant *remember the person*: durable facts about a user (preferences,
background, goals) are learned in one chat and recalled in every future chat, even
brand-new ones.

### Three stores that never mix

- **The document index** (Chroma + BM25) — your *knowledge*: Notion, PDFs, .txt.
  Tells the assistant **what is true**.
- **Long-term user memory** (a separate Chroma collection, `user_memory`, tagged by
  `user_id`) — durable facts about each user. Tells the assistant **who it's
  talking to**.
- **The live transcript** (kept in RAM by `chat.py` for the current run only, never
  saved) — tells the assistant **what we're discussing right now**, so follow-ups
  resolve.

Adding memory changed nothing about retrieval. User facts are used to tailor *how*
an answer is phrased (depth, tone) — not as a source of facts to answer from. Facts
to answer from always come from the document index.

### How to use it

```
python chat.py <user-id>       # e.g.  python chat.py priya
```

The first argument is a **user id**, not a session. Everything the bot learns is
stored under that id, so the same person is recognised across separate runs, and
different users never see each other's memory.

While chatting: `/facts` (show what the bot remembers about you), `/forget` (erase
your memory), `/exit` (quit).

### How facts get learned and recalled

```
BUILD-UP (learning)                          RECALL (using)
-------------------                          --------------
user says something about themselves          user asks anything
        │                                             │
        ▼                                             ▼
LLM extracts durable facts                    semantic search of THIS user's facts
 (src/fact_extractor.py)                       (src/user_memory.py, filtered by user_id)
        │                                             │
        ▼                                             ▼
embed + save each fact in the                 inject the relevant facts into the
user_memory Chroma collection                 prompt, so the answer is personalised
(tagged with user_id, deduped)                        │
                                                      ▼
                                              LLM writes a tailored, grounded answer
```

Only *durable* statements become facts. "I'm a Python beginner" is saved; "How do I
use a for loop?" is a question and is ignored. Re-stating the same fact overwrites
the old one (same id) instead of duplicating.

### The example that shows why this matters

```
Monday  (run 1):
  $ python chat.py priya
  You: I'm a beginner in Python and prefer short answers.
      (noted about you: The user is a beginner in Python; prefers short answers)

Friday  (run 2 — brand-new run, no shared transcript):
  $ python chat.py priya
  You: How do I use a for loop?
      (recalled about you: The user is a beginner in Python; prefers short answers)
  Bot: <short, beginner-level answer>
```

Session/conversation memory could **not** do this, because Friday is a different
run with no shared transcript. Long-term memory bridges runs because the facts live
in their own store, keyed by the user — not in a conversation.

### Follow-ups within a single run

Long-term facts don't help resolve "what about the remote one?" — that needs the
*current* conversation. So `chat.py` keeps a short transcript of the current run in
RAM and passes it to `src/condenser.py`, which rewrites the follow-up into a
standalone question before searching. That transcript is **not** saved to disk; only
durable facts about you are.

### Backward compatible by design

`pipeline.ask(question)` still works exactly as before (no memory). Memory only
switches on when you call `pipeline.ask(question, user_id="...")`, which is what
`chat.py` does. This is deliberate — the evaluation harness calls the plain,
memory-less version.

### Honest limitations (worth knowing for production)

- **Contradictions aren't resolved yet.** If you later say "I'm advanced now," both
  the old and new fact coexist; recall just surfaces whichever is most relevant. A
  real system would supersede the old fact.
- **Personal data.** You're permanently storing facts about users, so a production
  version needs consent and a user-visible delete (the `/forget` command is a start).
- **Wrong facts stick.** A mis-extracted fact follows the user until `/forget`.

Relevant config (in `config.py`): `USER_MEMORY_COLLECTION` (the Chroma collection
name for facts), `USER_MEMORY_TOP_K` (how many facts to recall per question), and
`MEMORY_MAX_TURNS` (how many recent in-run turns are used to resolve follow-ups).

---

## Common gotchas

- **You added content but the app doesn't know it.** The index is a snapshot. Run
  `build_index.py` (full) or the matching `embed_*` script (incremental) after
  changing content.
- **A deleted Notion page still shows up in answers.** Run `remove_page.py` for it.
- **A PDF added nothing / "no extractable text".** It's probably a *scanned* PDF
  (images of pages). Those need OCR before they can be indexed.
- **`ModuleNotFoundError`.** A dependency isn't installed in the active environment.
  Run `python -m pip install -r requirements.txt` with your virtual environment
  activated.
- **Follow-up questions in `chat.py` get the wrong answer.** Follow-up resolution
  uses the *current run's* transcript (kept in RAM). Quit and restart, and that
  short-term thread is gone — only durable facts about you carry over.
- **The bot "remembers" something wrong about you.** Facts persist across runs per
  user id. Use `/facts` to see what it knows and `/forget` to wipe it.
- **The bot doesn't recognise you.** Make sure you pass the same user id
  (`python chat.py priya`) — memory is keyed by that id.
