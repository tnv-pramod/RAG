# Execution Flow — How This Project Works and How to Run It

This is a **RAG (Retrieval-Augmented Generation)** system: it answers questions
using *your own* content (Notion pages, PDFs, text files) instead of relying on
what the language model happens to remember.

You ask questions with **RAG-Fusion** (`ask_fusion.py`): it rewrites your question
into several search queries, retrieves for each (using hybrid vector + BM25
retrieval underneath), fuses all the results, and answers. This catches relevant
chunks that a single phrasing would miss.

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

## How to ask a question — RAG-Fusion

```
python ask_fusion.py "how do I get my money back?"
```

### The problem RAG-Fusion solves

A single phrasing of a question only retrieves the chunks that match *that* wording.
Ask *"how do I get my money back?"* and you might miss the chunk titled *"Refund
policy"* just because you never used the word "refund." One query = one narrow slice
of your documents.

### How it works

RAG-Fusion casts a wider net by asking the *same* question several different ways:

1. The LLM rewrites your question into a few **alternative search queries** (different
   words, synonyms, angles) — plus the original.
2. It **retrieves for each query** (each retrieval is itself hybrid: vector + BM25).
3. It **fuses all the result lists** with Reciprocal Rank Fusion (RRF). Chunks that
   show up for *multiple* phrasings get boosted to the top.
4. It re-ranks the fused shortlist and writes the answer.

There are actually **two levels of fusion**: each query fuses vector + BM25 (that's
the hybrid retrieval underneath), and RAG-Fusion then fuses across the different
*query phrasings*. The terminal shows the queries it used:

```
  [fusion] queries:
     - 'how do I get my money back?' -> 6 hits
     - 'what is the refund policy?' -> 8 hits
     - 'how to request reimbursement?' -> 5 hits
     - 'money-back / return process steps' -> 7 hits
  [fusion] fused 4 queries -> 12 unique candidates
```

### Worked example

Your documents contain three chunks, each worded differently:

- A — "**Refund policy:** purchases can be refunded within 14 days."
- B — "To request **reimbursement**, submit a ticket in the app."
- C — "**Returns** are processed by the finance team within 7 days."

You ask: **"how do I get my money back?"** — which uses *none* of the words
"refund", "reimbursement", or "returns".

- **Plain (single-query) retrieval** embeds just that one phrasing. It might find A
  (refund ≈ money back) but likely **misses B and C**, which use different vocabulary.
- **RAG-Fusion** rewrites the question into: *"what is the refund policy?"*, *"how to
  request reimbursement?"*, *"return / money-back process"*. Now:
  - "refund policy" query → retrieves **A**
  - "reimbursement" query → retrieves **B**
  - "return process" query → retrieves **C**
- Fusing all three lists gives the LLM **A + B + C**, so the answer covers *all* the
  ways your docs describe getting money back — not just the one that happened to
  match your wording.

**The punchline:** Hybrid RAG fuses across *retrieval methods* (vector + BM25) for
one query. RAG-Fusion goes one level up and fuses across *multiple phrasings* of the
question — so vocabulary mismatch between how you ask and how your docs are written
stops hiding relevant chunks. Config knob: `FUSION_NUM_QUERIES`.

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

### RAG-Fusion (fuse across query phrasings)

```
question
  → LLM rewrites it into several search queries (+ the original)
  → retrieve for EACH query   (each retrieval is hybrid: vector + BM25)
  → fuse ALL the result lists with RRF   (chunks found by multiple phrasings rise)
  → re-rank → answer
```

The point: a single wording only finds the chunks that match *that* wording.
RAG-Fusion asks the same question several ways, so relevant chunks written in
different vocabulary ("refund" vs "reimbursement" vs "return") all surface. It's
"fusion on top of fusion": hybrid fuses vector+BM25 per query; RAG-Fusion fuses
across the queries.

---

## Multi-modal RAG — handling images

**Implemented:** this project now supports images using **Approach 1 (caption +
OCR)** and **Approach 3 (store & return the image)**. Run it like the PDF loader:

```
python embed_images.py data/images          # caption+OCR every image, add to the index
python embed_images.py "C:/path/pic.png"    # one image
```

Then ask normally. When an image is the best match, `ask_fusion.py` prints its file
path under an `IMAGES` heading so you can view it:

```
python ask_fusion.py "show me the WiseBoxx logo"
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
- `ask_fusion.py` — RAG-Fusion (multi-query → retrieve each → RRF fuse → rerank → answer).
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
- `rag_fusion.py` — generate alternative query phrasings.
- `fusion_pipeline.py` — RAG-Fusion orchestrator (used by `ask_fusion.py`).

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
- **RAG-Fusion feels slow or costs more.** It makes one LLM call to generate the
  query variations, then retrieves several times. Lower `FUSION_NUM_QUERIES` to
  trade breadth for speed/cost.
