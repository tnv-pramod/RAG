# Execution Flow — How This Project Works and How to Run It

This is a **RAG (Retrieval-Augmented Generation)** system: it answers questions
using *your own* content (Notion pages, PDFs, text files) instead of relying on
what the language model happens to remember.

This build uses **Contextual RAG**: at *build time*, before each chunk is embedded,
an LLM writes a short blurb situating that chunk within its whole document and
prepends it — so a lone chunk is self-explanatory and far more retrievable. You then
query normally with `ask_contextual.py`.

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

## How to ask a question — Contextual RAG

```
python build_index.py                          # build the context-enriched index (once)
python ask_contextual.py "how long does manager refund approval take?"
```

Contextual RAG is different from the other variants: the improvement happens at
**build time**, not query time. Querying (`ask_contextual.py`) is ordinary hybrid
retrieval — it just works better because the chunks were prepared smarter.

### The problem Contextual RAG solves

When a document is split into chunks, each chunk **loses the context around it**.
A chunk that reads *"…he approved it within two days…"* is nearly useless alone —
who is "he"? approved what? Embedded like that, it won't match a query like *"how
long does manager refund approval take?"* — none of those words are in the chunk.

### How it works

At build time, **before embedding each chunk**, an LLM reads the *whole document*
and writes a short blurb situating the chunk:

1. Chunk the document as usual.
2. For each chunk, send the LLM the full document + that chunk, and ask for a 1–2
   sentence **context** ("This is from the 2024 refund policy, about manager
   approval of refunds").
3. **Prepend** that context to the chunk, and embed + BM25-index the combined text.
4. Query time is unchanged — but now the once-ambiguous chunk is self-explanatory,
   so retrieval finds it.

The terminal shows the enrichment during the build:

```
  [contextual] refund_policy.txt chunk 3/8 situated
```

### Worked example

A chunk in your refund policy reads:

```
"...he approved it within two days, after which finance issues the payment."
```

- **Plain indexing:** this chunk is embedded as-is. A query *"how long does manager
  refund approval take?"* shares almost no words/meaning with "he approved it" → the
  chunk is **missed**.
- **Contextual indexing:** at build time the LLM prepends
  *"This chunk is from the refund policy, describing how a **manager approves a
  refund** and the timeline."* The stored, embedded text becomes:

```
This chunk is from the refund policy, describing how a manager approves a
refund and the timeline.

...he approved it within two days, after which finance issues the payment.
```

  Now the query about "manager refund approval" matches strongly (both by meaning
  and by keywords like "manager", "approve", "refund") → the chunk **surfaces**, and
  the answer is correct.

**The punchline:** other variants change *how you retrieve or generate*. Contextual
RAG changes *how the chunks are stored* — giving each one enough context to be found
on its own. It costs one LLM call per chunk at build time (turn it off with
`USE_CONTEXTUAL_RETRIEVAL = False`), but nothing extra at query time.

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

### Retrieval (hybrid — the foundation each query uses)

Every retrieval runs two searches and merges them:

- **Vector search** (Chroma) finds chunks whose *meaning* matches the query.
- **Keyword search** (BM25) finds chunks that share *exact words* (names, codes).

Their rankings are combined with **Reciprocal Rank Fusion (RRF)**. Vectors catch
paraphrases ("time off" ≈ "leave"); BM25 catches exact terms ("E-402", "Form-16").
Running both means whichever is right for the query, the chunk still surfaces.

### Contextual RAG (enrich chunks at build time)

```
BUILD TIME (build_index.py, when USE_CONTEXTUAL_RETRIEVAL = True)
  document -> chunks
  for each chunk:
    LLM(whole document + chunk) -> short context blurb
    store  [context blurb] + [chunk]  ->  embed + BM25 index

QUERY TIME (ask_contextual.py)
  ordinary hybrid retrieval — unchanged, but hitting context-enriched chunks
```

The point: retrieval and generation are untouched. The improvement is in *chunk
preparation* — every chunk carries enough context to be found on its own, so lone,
ambiguous chunks stop slipping through the cracks.

---

## Multi-modal RAG — handling images

**Implemented:** this project now supports images using **Approach 1 (caption +
OCR)** and **Approach 3 (store & return the image)**. Run it like the PDF loader:

```
python embed_images.py data/images          # caption+OCR every image, add to the index
python embed_images.py "C:/path/pic.png"    # one image
```

Then ask normally. When an image's caption is the best match, its file path appears
in the sources so you can open/display it:

```
python ask_contextual.py "show me the WiseBoxx logo"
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

- `build_index.py` — full (re)build of the document (vector + keyword) index.
- `ask_contextual.py` — query the context-enriched index (ordinary hybrid retrieval).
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
- `pipeline.py` — plain hybrid orchestrator (used by the eval).
- `contextualizer.py` — at build time, writes the short context blurb that situates
  each chunk within its document (Contextual RAG).

**Config & data**

- `config.py` — all settings in one place. `.env` — your secrets/keys.
- `data/` — sample `.txt` docs and the `pdfs/` drop folder.
- `chroma_db/`, `bm25_index.pkl` — the built document indexes (generated).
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
- **Building the index is slow / costs more with Contextual RAG.** It makes one LLM
  call per chunk at build time to write the context blurb. That's a one-time cost per
  build; set `USE_CONTEXTUAL_RETRIEVAL = False` for a plain, faster build.
