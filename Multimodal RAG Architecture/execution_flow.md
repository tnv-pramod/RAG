# Execution Flow — How This Project Works and How to Run It

This is a **RAG (Retrieval-Augmented Generation)** system: it answers questions
using *your own* content (Notion pages, PDFs, text files) instead of relying on
what the language model happens to remember.

It offers three ways to ask:

- **Plain RAG** (`ask.py`) — retrieve, then answer.
- **Self-RAG** (`ask_self.py`) — the model reflects on its own retrieval and
  answer, and retries if the answer isn't well supported.
- **Agentic RAG** (`ask_agent.py`) — an LLM agent picks its own tools (document
  search, SQL database, web search, calculator, date) and can chain several
  before answering.

---

## The one idea to hold onto: build time vs. query time

1. **Build time (indexing).** You run a script that reads your documents, splits
   them into "chunks", turns each chunk into a vector (an *embedding*), and stores
   them in a local search index. This is the only time your documents are read and
   the only time you pay for embeddings.

2. **Query time (asking).** A user asks a question. The app searches the
   **already-built index** and writes an answer. It does **not** re-open your
   Notion/PDF/txt files at this point.

```
BUILD TIME                                QUERY TIME
----------                                ----------
Notion / PDF / txt                        your question
   → chunk → embed (OpenAI)                  → retrieve from the index
   → store in Chroma + BM25                  → re-rank the best chunks
                                             → LLM writes a grounded answer
```

---

## Setup (do this once)

### 1. Install dependencies

```
python -m pip install -r requirements.txt
```

### 2. Fill in `.env`

| Key | What it's for | Where to get it |
|-----|---------------|-----------------|
| `OPENAI_API_KEY` | Embeddings + writing answers (always required) | platform.openai.com |
| `SOURCE_TYPE` | Default source for `build_index.py`: `notion`, `pdf`, or `txt` | you choose |
| `NOTION_API_KEY` | Read your Notion pages | notion.so/my-integrations |
| `NOTION_PAGE_ID` | The Notion page (and its sub-pages) to index | from the page URL |

PDFs need no key — drop `.pdf` files into `data/pdfs`.

---

## Building the index

Run this once, and again whenever your documents change a lot:

```
python build_index.py
```

It reads whatever `SOURCE_TYPE` points at, chunks + embeds everything, and writes
two indexes: **Chroma** (semantic/vector search) and **BM25** (keyword search).

To add PDFs on top without a full rebuild:

```
python embed_pdf.py data/pdfs
```

---

## The two ways to ask a question

### A) `ask.py` — plain RAG

```
python ask.py "What is the remote work policy?"
```

Searches the document index (vector + keyword), re-ranks, and prints a cited
answer.

### B) `ask_self.py` — Self-RAG (the model checks itself)

```
python ask_self.py "what is our leave policy?"
python ask_self.py "hi there"
```

Self-RAG makes the model reflect at each step using small judgements called
"reflection tokens":

- **RETRIEVE?** — decide whether the question even needs documents (if not, answer
  directly).
- **IsREL** — of the retrieved passages, keep only the relevant ones.
- **IsSUP** — is the drafted answer *supported* by those passages? (`fully` /
  `partial` / `no`).
- **IsUSE** — is the answer *useful*? (1–5).

If the answer isn't **fully** supported, it reflects: **reformulates the query,
retrieves again, and retries** (up to `SELF_RAG_MAX_ATTEMPTS`), keeping the best
answer it produced. The terminal prints every reflection, e.g.
`attempt 2: 3/8 relevant, IsSUP=partial, IsUSE=4`.

#### Worked example

Think of Self-RAG as a careful student who double-checks their own work instead of
blurting out the first thing they find.

**Example 1 — a greeting needs no lookup:**  `python ask_self.py "hi there"`

- **RETRIEVE?** → "It's just a greeting, no documents needed." → answers directly.
- Plain RAG would have wastefully searched the index for "hi there"; Self-RAG skips it.

```
[self-rag] RETRIEVE? no -> answering directly
ANSWER: Hi! How can I help you?
```

**Example 2 — a real question that needs a retry:**
`python ask_self.py "what is our mentor payout policy?"`

Attempt 1:
- **RETRIEVE?** → yes, search the index.
- 8 chunks come back. **IsREL** → most are about onboarding/pricing, only 2 are
  really about payouts.
- It drafts an answer from those 2. **IsSUP** → the chunks mention payouts exist but
  not the schedule, so the answer is only **partial**ly supported.
- Not fully supported → **reflect and retry** with a more specific query.

```
[self-rag] RETRIEVE? yes
[self-rag] attempt 1: 2/8 relevant, IsSUP=partial, IsUSE=3  (query: 'what is our mentor payout policy?')
[self-rag] answer not fully supported -> reformulating and retrying
```

Attempt 2:
- Reworded query: *"mentor payout schedule and payment amount policy."*
- Now 5 of 8 chunks are on-topic. It drafts a new answer. **IsSUP** → **fully**
  supported, **IsUSE** → 5/5 → stop and return this answer.

```
[self-rag] attempt 2: 5/8 relevant, IsSUP=fully, IsUSE=5  (query: 'mentor payout schedule and payment amount policy')

REFLECTION: retrieved=True, attempts=2, support=fully, utility=5/5
ANSWER: Mentors are paid out every two weeks... (grounded in your actual docs)
```

**Takeaway:** Self-RAG doesn't trust its first search or its first draft. It grades
whether the retrieved passages are relevant and whether its answer is genuinely
supported by them — and if not, it retries with a better search instead of handing
you a shaky answer.

---

### C) `ask_agent.py` — Agentic RAG (the agent picks its own tools)

```
python ask_agent.py "How many active mentors do we have, and what does the payout policy say?"
python ask_agent.py "If 12 mentors each earn 2000, what's the total payout?"
```

Here the LLM is an **agent** given a set of tools. Unlike the other pipelines
(which follow a fixed path), the agent decides on its own which tool to call, and
can **chain several** before answering. Its tools:

- **document_search** — your Notion/PDF index (the RAG core).
- **sql_query** — safe read-only SQL over your PostgreSQL database.
- **web_search** — DuckDuckGo, for external/current info (no API key).
- **calculator** — exact arithmetic.
- **current_datetime** — today's date, for "this week"/"last month" reasoning.

Example: for "how many active mentors, and total payout at ₹2000 each?", the agent
calls `sql_query` (to count mentors), then `calculator` (to multiply), then
answers. The terminal prints each tool call so you can watch it reason:

```
[agent] step 1: calling sql_query({'question': 'number of active mentors'})
[agent] step 2: calling calculator({'expression': '12*2000'})
TOOLS USED:
  - sql_query({...})
  - calculator({...})
ANSWER: There are 12 active mentors; total payout is 24000. (sources: database, calculator)
```

Setup: `python -m pip install -r requirements.txt` (adds `psycopg` + `ddgs`) and set
`POSTGRES_URL` in `.env` for the SQL tool. It loops up to `AGENT_MAX_STEPS` times.

## Keeping content fresh (cheap incremental updates)

Full rebuilds re-embed everything. These update just one thing, so you only pay to
embed what changed:

| Command | What it does |
|---------|--------------|
| `python embed_page.py <notion-url-or-id>` | Add/update ONE Notion page |
| `python embed_page.py <url> --with-subpages` | That page plus its sub-pages |
| `python embed_pdf.py "C:/path/file.pdf"` | Add/update a PDF (or a folder) |
| `python remove_page.py <notion-url-or-id>` | Remove a page from the index |

Each refreshes the BM25 keyword index for free (no embedding cost).

---

## How the pieces work

### Retrieval (hybrid)

Two searches run together and are merged:

- **Vector search** (Chroma) finds chunks whose *meaning* matches the question.
- **Keyword search** (BM25) finds chunks that share *exact words* (names, codes).

Their rankings are combined with **Reciprocal Rank Fusion (RRF)**, then a
**re-ranker** (the chat model) orders the shortlist and keeps the best few, which
go to the LLM to write the answer.

### Self-RAG (the reflection loop)

```
question
  → RETRIEVE?  ── no ──▶ answer directly
       │ yes
       ▼
   retrieve → IsREL (keep relevant) → draft answer
       │
       ▼
   IsSUP + IsUSE  ── fully supported? ── yes ──▶ done
       │ no
       ▼
   reformulate query → retrieve again → retry (up to SELF_RAG_MAX_ATTEMPTS)
```

The point: the model refuses to settle for an answer its own evidence doesn't
support — it tries again with a reworded query instead.

---

## Multi-modal RAG — handling images

**Implemented:** this project now supports images using **Approach 1 (caption +
OCR)** and **Approach 3 (store & return the image)**. Run it like the PDF loader:

```
python embed_images.py data/images          # caption+OCR every image, add to the index
python embed_images.py "C:/path/pic.png"    # one image
```

Then ask normally. When an image is the best match, `ask.py` prints its file path
under an `IMAGES` heading so you can open/display it:

```
python ask.py "show me the WiseBoxx logo"
...
SOURCES:
  - Wiseboxx Logo.jpg::chunk-0 (Wiseboxx Logo.jpg)
IMAGES (open these to view):
  - C:\...\data\images\Wiseboxx Logo.jpg
```

How it works: a **vision model** (config `VISION_MODEL`) looks at each image and
writes a short **description** plus an **OCR transcription** of any text in it
(both in one call). That text is embedded like any chunk (Approach 1 — so the
image is findable by meaning or by its text), and the image's **file path is
stored in the index** (Approach 3 — so retrieval can return the actual image). No
new dependency — it reuses your OpenAI vision model. Images live in `data/images/`.

### The three approaches (background)

They answer two DIFFERENT questions: how to **find** images, and how to
**display** them. You almost always combine one of {1, 2} with 3.

### The three approaches

1. **Caption / OCR to text.** Turn each image into text — OCR for images of text,
   or a vision model that writes a caption for diagrams/photos — then embed that
   text like any other chunk. Simplest: everything stays text and reuses the
   current pipeline. Downside: you only capture what the caption/OCR describes.
2. **Multimodal embeddings (e.g. CLIP).** Embed text AND images into the *same*
   vector space, so a text question can match an image directly by its visual
   content. More powerful, but it's a different embedding model and more setup.
3. **Store & return image references.** Save each image's file/URL next to the
   chunk it belongs to; when that chunk is retrieved, hand the image back so the
   app can display it. This is how images actually appear in the output.

### When to use which

- **Just show relevant images with a text answer** → **3** (usually **+ 1** so the
  image is findable via its nearby text).
- **Images are mostly text** (screenshots of text, tables, scanned pages) →
  **1 with OCR**.
- **Images are diagrams/photos found by description** → **1 with a vision caption**.
- **Find images by their visual content** where a caption wouldn't capture it
  ("the red error screen", photo search) → **2 (CLIP)**.

**Rule of thumb:** use **1 or 2 to FIND**, and **3 to DISPLAY**. For most projects,
**1 + 3** is the pragmatic combo; add **2** only if true visual search matters.

**Recommended here:** start with **1 (vision caption + OCR) + 3** — it bolts onto
the existing text pipeline with minimal change and covers the realistic case
(diagrams and screenshots inside Notion/PDF content).

### Images to prepare (to build & test this)

- Create a folder: `data/images/`
- Gather ~10–20 representative images (PNG/JPG), a mix of:
  - **text-heavy** — screenshots of text, tables, scanned pages (tests OCR)
  - **diagrams** — architecture/flowcharts, charts/graphs (tests captioning)
  - **photos / UI** — app screenshots, profile-style images (tests visual search)
- Include a few whose content you know, so you can verify retrieval (e.g. an
  "architecture diagram" image you can later search for).
- Images already inside your Notion pages / PDFs are fine too.
- Avoid sensitive personal data; keep modest resolution.

---

## File map

**Entry points (run these)**

- `build_index.py` — full (re)build of the document index.
- `ask.py` — plain RAG (retrieve → rerank → answer).
- `ask_self.py` — Self-RAG (reflect on retrieval + answer, retry if unsupported).
- `ask_agent.py` — Agentic RAG (agent chooses tools: document search, SQL, web, calculator, date).
- `embed_page.py` / `embed_pdf.py` / `embed_images.py` — add/update one Notion page / PDF / image incrementally.
- `remove_page.py` — remove a page from the index.

**Core (`src/`)**

- `ingest.py` — pick the loader by `SOURCE_TYPE`, split text into chunks.
- `notion_loader.py` / `pdf_loader.py` — read Notion pages / PDFs into text.
- `image_loader.py` — caption + OCR images into text; keeps each image's file path.
- `vector_store.py` — embed + store chunks in Chroma.
- `keyword_store.py` — build + search the BM25 keyword index.
- `hybrid_retriever.py` — run vector + keyword search and merge (RRF).
- `reranker.py` — reorder candidates so the best chunks are first.
- `generator.py` — send chunks + question to the LLM to write the answer.
- `pipeline.py` — plain RAG orchestrator (used by `ask.py` and the eval).
- `self_rag.py` / `self_rag_pipeline.py` — reflection tokens + the self-checking retry loop.
- `agent_tools.py` — the agent's toolbox (document search, SQL, web, calculator, date) + schemas.
- `agent_pipeline.py` — the agent loop (OpenAI function calling).
- `postgres_retriever.py` — safe read-only text-to-SQL, used by the agent's SQL tool.

**Config & data**

- `config.py` — all settings in one place. `.env` — your secrets/keys.
- `data/` — sample `.txt` docs and the `pdfs/` drop folder.
- `chroma_db/`, `bm25_index.pkl` — the built indexes (generated).
- `eval/`, `tests/` — evaluation harness and unit tests.

---

## Troubleshooting

- **You added content but answers don't reflect it.** The index is a snapshot —
  run `build_index.py` or the matching `embed_*` script.
- **A deleted Notion page still appears.** Run `remove_page.py` for it.
- **A PDF added nothing / "no extractable text".** It's a scanned (image) PDF and
  needs OCR before it can be indexed.
- **`ModuleNotFoundError`.** A dependency isn't installed in the active
  environment — `python -m pip install -r requirements.txt` with the venv active.
