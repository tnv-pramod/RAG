# Execution Flow — How This Project Works and How to Run It

This is a **RAG (Retrieval-Augmented Generation)** system: it answers questions
using *your own* content (Notion pages, PDFs, text files) instead of relying on
what the language model happens to remember.

It offers two ways to ask:

- **Plain RAG** (`ask.py`) — retrieve chunks from the vector index, then answer.
- **Graph RAG** (`ask_graph.py`) — build a knowledge graph of entities +
  relationships from your documents, then answer by walking that graph. Best for
  questions about how things *connect*.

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

### B) `ask_graph.py` — Graph RAG (answer by walking a knowledge graph)

Graph RAG doesn't match loose chunks — it builds a **knowledge graph** of the
*entities* in your documents and how they *connect*, then answers by walking that
graph. It shines on questions about relationships and multi-hop reasoning.

**Build the graph first** (once, and whenever documents change):

```
python build_graph.py
```

This chunks your documents, asks the LLM to extract `(entity, relationship,
entity)` triples from each chunk, and assembles a graph saved to `GRAPH_PATH`.

**Then ask:**

```
python ask_graph.py "how are mentors and payouts related?"
python ask_graph.py "what is connected to the onboarding process?"
```

How a query works:

1. The LLM lists the **entities** your question mentions.
2. Those are matched to **nodes** in the graph; the system gathers their
   **neighbourhood** — connected entities + relationships, out to `GRAPH_MAX_HOPS`.
3. That subgraph (entities + relationship edges) becomes the context, and the LLM
   answers from it.

The terminal shows what it found:

```
[graph] matched entities: ['Mentor', 'Payout']  | subgraph: 3 nodes, 2 edges

MATCHED ENTITIES: Mentor, Payout
SUBGRAPH: 3 entities, 2 relationships
ANSWER: Mentors receive payouts (every two weeks); mentees are guided by mentors...
```

#### Worked example — step by step

**Build time.** Say your documents contain three passages:

- Doc 1: "Priya is a mentor on WiseBoxx. Mentors receive payouts every two weeks."
- Doc 2: "Rahul is a mentee assigned to Priya."
- Doc 3: "Payouts are processed by the Finance team through the HR portal."

Each chunk is sent to the LLM, which extracts `(entity)-[relationship]->(entity)`
triples:

- Doc 1 → `Priya -[is a]-> Mentor`,  `Mentor -[receives]-> Payout`
- Doc 2 → `Rahul -[is mentee of]-> Priya`
- Doc 3 → `Finance team -[processes]-> Payout`,  `Payout -[via]-> HR portal`

Those triples — from **three separate documents** — assemble into ONE graph:

```
Rahul ──is mentee of──▶ Priya ──is a──▶ Mentor ──receives──▶ Payout ◀──processes── Finance team
                                                                │
                                                               via
                                                                ▼
                                                            HR portal
```

**Query time.** Question: *"How does Priya get paid?"*

1. Find the entities in the question → `Priya`, `Payout`.
2. Match them to graph nodes → both exist.
3. Gather their neighbourhood (out to `GRAPH_MAX_HOPS`) → Priya's neighbours
   (Mentor, Payout, Rahul) and Payout's neighbours (Finance team, HR portal).
4. Turn that subgraph into context:

```
ENTITIES: Priya (mentor), Payout, Finance team, HR portal
RELATIONSHIPS:
  Priya --[is a]--> Mentor
  Mentor --[receives]--> Payout
  Finance team --[processes]--> Payout
  Payout --[via]--> HR portal
```

5. The LLM answers from it: *"Priya is a mentor, and mentors receive payouts;
   those payouts are processed by the Finance team through the HR portal, every two
   weeks."*

**Why this beats plain RAG here:** plain RAG would embed the question and fetch the
single most similar chunk — probably Doc 1 (Priya + payouts). It would likely MISS
Doc 3 (Finance team / HR portal), because that chunk never mentions Priya and so
doesn't look similar to the question. Graph RAG follows the chain
`Priya → Payout → Finance team → HR portal` across all three documents. That
multi-hop, connect-the-dots reasoning is exactly what the graph enables and flat
chunk search can't.

Setup: `python -m pip install -r requirements.txt` (adds `networkx`). Config knobs:
`GRAPH_PATH`, `GRAPH_MAX_HOPS`, `GRAPH_MAX_TRIPLES_PER_CHUNK`.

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

### Graph RAG (build a graph, then walk it)

```
BUILD TIME
  documents → chunks → LLM extracts (entity)-[relationship]->(entity) triples
                    → assemble a knowledge graph (nodes = entities, edges = relations)

QUERY TIME
  question → find its entities in the graph
          → gather their neighbourhood (a connected subgraph)
          → feed entities + relationships to the LLM → answer
```

The point: instead of matching loose text, Graph RAG makes the *connections*
between things explicit, so it can answer relationship and multi-hop questions that
flat chunk search misses. (Graph RAG uses the knowledge graph, not the vector
index — it's a separate way of answering.)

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

- `build_index.py` — full (re)build of the document (vector + keyword) index.
- `build_graph.py` — build the knowledge graph for Graph RAG.
- `ask.py` — plain RAG (retrieve → rerank → answer).
- `ask_graph.py` — Graph RAG (find entities → walk the graph → answer).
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
- `graph_store.py` — extract entities/relationships, build + query the knowledge graph.
- `graph_pipeline.py` — Graph RAG orchestrator (used by `ask_graph.py`).

**Config & data**

- `config.py` — all settings in one place. `.env` — your secrets/keys.
- `data/` — sample `.txt` docs and the `pdfs/` drop folder.
- `chroma_db/`, `bm25_index.pkl` — the built document indexes (generated).
- `knowledge_graph.pkl` — the built Graph RAG knowledge graph (generated).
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
- **Graph RAG says "couldn't find any related entities".** Either the graph isn't
  built yet (`python build_graph.py`), or the question's entities aren't in your
  documents. Try wording it with names/terms that appear in your content, or raise
  `GRAPH_MAX_HOPS` to reach further.
