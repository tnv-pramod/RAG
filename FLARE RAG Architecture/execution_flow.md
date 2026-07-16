# Execution Flow — How This Project Works and How to Run It

This is a **RAG (Retrieval-Augmented Generation)** system: it answers questions
using *your own* content (Notion pages, PDFs, text files) instead of relying on
what the language model happens to remember.

You ask questions with **FLARE** (`ask_flare.py`): it builds the answer one sentence
at a time and retrieves *during* generation — whenever the model is unsure about
what it's about to say, it fetches evidence for that upcoming sentence and
regenerates it. Retrieval happens exactly where the answer needs support.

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

## How to ask a question — FLARE (Forward-Looking Active Retrieval)

```
python ask_flare.py "what is our refund process and how long does it take?"
```

### The problem FLARE solves

Ordinary RAG retrieves **once, up front**, then writes the whole answer. But for a
longer answer you don't know everything you'll need until you're partway through
writing it. A fact needed in sentence 4 may never have been retrieved by the
original question. FLARE fixes this by retrieving *while it writes*, exactly where
the answer needs support.

### How it works

FLARE builds the answer **one sentence at a time**, using the model's own
uncertainty as the trigger to retrieve:

1. Retrieve once for the question to **seed** the context.
2. **Draft the next sentence** (look ahead at what it's about to say).
3. **Check confidence** — read the token probabilities; find the least-confident
   token in the draft.
4. If that confidence is **below `FLARE_CONFIDENCE_THRESHOLD`** (the model is
   unsure), use the draft as a search query, **retrieve fresh evidence**, and
   **regenerate** the sentence grounded in it. Otherwise keep the sentence as-is.
5. Append the sentence; repeat until the answer is complete (`[DONE]`).

"**Forward-looking**" = it drafts the *upcoming* sentence first, then retrieves for
it. "**Active**" = retrieval fires on demand (low confidence), not on a schedule.

The terminal shows the confidence and any mid-answer retrievals:

```
  [flare] sentence 1: confident (0.90)
  [flare] sentence 2: low confidence (0.20) -> retrieving for draft: 'Refunds are processed within some days.'
```

### Worked example

You ask: **"what is our refund process and how long does it take?"**

- **Seed retrieval** pulls the refund-policy chunk.
- **Sentence 1** — the model writes *"You can request a refund within 14 days of
  purchase."* Every token is high-probability (it's right there in the seed
  context) → **confident, no new retrieval.**
- **Sentence 2** — the model starts drafting *"Refunds are processed within … days,"*
  but the **number is a low-probability token** — it's *guessing* the duration. FLARE
  catches this: it retrieves using the draft sentence, finds *"Returns are processed
  by the finance team within 7 days,"* and **regenerates**: *"Refunds are processed
  by the finance team within 7 days."*
- **Sentence 3** — nothing left to add → `[DONE]`.

Final answer: *"You can request a refund within 14 days of purchase. Refunds are
processed by the finance team within 7 days."* — the second half is grounded in a
chunk that was fetched **mid-answer**, only once the model realised it needed it.

**The punchline:** other RAG variants decide *what* to retrieve up front. FLARE
decides *when* to retrieve — pausing mid-answer to fetch exactly the fact it's about
to need, so long multi-part answers stay grounded sentence by sentence instead of
drifting into guesses. (It costs more LLM calls — one per drafted sentence — so cap
it with `FLARE_MAX_SENTENCES`.)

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

### FLARE (retrieve while generating)

```
retrieve once for the question -> seed context
loop, sentence by sentence:
  draft the next sentence  ->  check token confidence
     confident?  -> keep it
     unsure?     -> retrieve using the draft -> regenerate the sentence grounded
  append; stop at [DONE]
```

The point: retrieval is interleaved with generation and triggered by the model's
uncertainty, so evidence is fetched exactly when a sentence needs it — instead of
one up-front retrieval that may not cover everything a long answer requires.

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
python ask_flare.py "show me the WiseBoxx logo"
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
- `ask_flare.py` — FLARE (sentence-by-sentence answer with confidence-triggered retrieval).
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
- `flare_pipeline.py` — FLARE orchestrator: sentence-by-sentence generation with
  confidence-triggered, forward-looking retrieval (used by `ask_flare.py`).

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
- **FLARE feels slow or costs more.** It makes one LLM call per drafted sentence
  (plus a regeneration when it retrieves). Lower `FLARE_MAX_SENTENCES`, or raise
  `FLARE_CONFIDENCE_THRESHOLD` to retrieve less often.
