# Production RAG Pipeline (Starter Project)

A working, three-phase Retrieval-Augmented Generation (RAG) pipeline you can run
today and grow into something real. Built for someone who has never done this
before — every file is small and commented.

## What this actually does

You ask a question. It finds the most relevant chunks of your documents, checks
them two different ways, hands the best ones to an AI model, and gets back an
answer that cites exactly which chunk it used. Then a separate script checks
whether the AI made anything up.

**Phase 1 — Core pipeline:** ingest documents → chunk them → embed & store in a
vector database → retrieve the right chunks for a question → generate a cited
answer.

**Phase 2 — Production quality:** hybrid retrieval (keyword search + meaning
search combined), a re-ranking step that double-checks relevance, and prompts
stored as versioned files instead of buried in code.

**Phase 3 — Trust, but verify:** a hand-checked set of test questions, an
automated script that scores whether answers are actually backed by the
retrieved text ("faithfulness"), and a CI/CD check that blocks a merge if
quality drops.

## Before you start

You'll need:
1. **Python 3.10 or newer** installed on your computer. Check with `python3 --version` in a terminal.
2. **An OpenAI API key.** Sign up at [platform.openai.com](https://platform.openai.com/api-keys) and create a key. New accounts usually get a little free credit — this whole project costs pennies to run.
3. **A terminal.** On Windows, open "Command Prompt" or "PowerShell." On Mac, open "Terminal."

If you've genuinely never touched a terminal before, all you need to know for
this project is: open it, then copy-paste the commands below one at a time and
press Enter.

## Setup

```bash
# 1. Move into the project folder
cd rag-production-pipeline

# 2. Create an isolated Python environment (keeps this project's packages separate)
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# 3. Install the packages this project needs
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env
# now open .env in any text editor and paste your real key in place of sk-your-key-here
```

## Running it (Phase 1)

```bash
# Build the index: reads data/sample_docs, chunks it, embeds it, stores it
python build_index.py

# Ask it something
python ask.py "How many days per week can I work remotely?"
```

You'll get an answer with `[1]`, `[2]`-style citations, plus a `SOURCES` list
showing exactly which document chunk backed each part of the answer.

The sample documents are a fictional company's HR policies (remote work,
leave, expenses, IT security) — enough text to see retrieval and citation
actually working. Swap in your own files any time (see below).

## How Phase 2 shows up in the code

You don't run Phase 2 separately — it's already wired into `ask.py` and
`build_index.py`. Specifically:

- `src/keyword_store.py` + `src/hybrid_retriever.py` — every question is
  searched two ways (BM25 keyword search and vector/meaning search) and merged,
  so a question like "what's the policy on German Shepherds" wouldn't get lost
  the way pure meaning-search sometimes loses specific terms.
- `src/reranker.py` — before generating an answer, the merged candidates get
  re-scored by asking the model to judge query-vs-chunk relevance directly,
  which is more accurate than the first-pass search scores alone.
- `src/prompts/answer_prompt_v1.yaml` — the instructions given to the model
  live in a versioned file, not hardcoded in Python. To change how it answers,
  add `answer_prompt_v2.yaml` and bump `PROMPT_VERSION` in `config.py`, so you
  can always compare or roll back.

## Running the quality check (Phase 3)

```bash
python -m eval.run_eval
```

This runs every question in `eval/eval_dataset.json` through the real
pipeline and asks a second AI call to judge: "is every claim in this answer
actually supported by the retrieved text?" It prints a PASS/FAIL per question
and an average score. If the average falls below `FAITHFULNESS_THRESHOLD`
(0.8, set in `config.py`), the script exits with an error — which is exactly
what makes it usable as a CI/CD gate.

**Important:** `eval/eval_dataset.json` currently has 8 starter questions so
you can see it work immediately. Your notes correctly called for 50–100
manually-verified pairs before trusting this in production — treat the 8 as a
template to copy, not the finished set.

### Wiring up the CI/CD gate

`.github/workflows/eval.yml` is already set up to run the eval on every pull
request if you push this to GitHub. You just need to:
1. Push this project to a GitHub repo.
2. In the repo, go to **Settings → Secrets and variables → Actions** and add
   a secret named `OPENAI_API_KEY` with your key.
3. Open a pull request — the eval runs automatically, and GitHub blocks the
   merge if faithfulness drops below threshold.

## Using your own documents

1. Delete or keep the files in `data/sample_docs/`, and drop your own `.txt`
   files in there (PDF/other formats need a small addition to `src/ingest.py`
   — ask me if you want that added).
2. Re-run `python build_index.py` to rebuild the index.
3. Update `eval/eval_dataset.json` with questions relevant to your real
   content, and re-verify each `reference_answer` by hand — that manual
   verification step is what makes the eval trustworthy.

## Project structure

```
config.py                 # every tunable setting lives here
build_index.py             # Phase 1: run this to (re)build the index
ask.py                       # Phase 1: ask a question from the command line
data/sample_docs/             # the documents that get indexed
src/
  ingest.py                    # Phase 1: load + chunk documents
  vector_store.py                # Phase 1: embeddings + Chroma vector DB
  keyword_store.py                 # Phase 2: BM25 keyword search
  hybrid_retriever.py                # Phase 2: merges keyword + vector search
  reranker.py                          # Phase 2: re-scores candidates
  generator.py                           # Phase 1: generates the cited answer
  prompt_loader.py                         # Phase 2: loads versioned prompts
  prompts/answer_prompt_v1.yaml              # Phase 2: the actual prompt text
  pipeline.py                                  # ties it all together
eval/
  eval_dataset.json           # Phase 3: hand-verified test questions
  faithfulness_judge.py         # Phase 3: scores an answer against its context
  run_eval.py                     # Phase 3: runs the full eval + pass/fail gate
.github/workflows/eval.yml        # Phase 3: CI/CD gate
tests/                               # unit tests, no API key needed
```

## Cost

With the default models (`text-embedding-3-small` for embeddings,
`gpt-4o-mini` for answers and scoring), indexing the 4 sample docs and asking
a handful of questions costs well under $0.01. Running the full 8-question
eval is a few cents at most. Check current pricing at
[openai.com/pricing](https://openai.com/pricing) before scaling up.

## Extending this later

- **Swap the re-ranker for a real cross-encoder** (e.g. `sentence-transformers`)
  once cost/latency at scale matters — `src/reranker.py` is written so you can
  replace the function body without touching anything else.
- **Add PDF/Word ingestion** — extend `src/ingest.py`'s `load_documents`.
- **Add a correctness eval**, not just faithfulness — compare generated answers
  against `reference_answer` in `eval_dataset.json` using another LLM judge.
- **Move off local Chroma** to a hosted vector DB (Pinecone, Weaviate Cloud,
  etc.) once you need multiple people or servers hitting the same index.

## Troubleshooting

- `ModuleNotFoundError` — you forgot to activate the virtual environment
  (`source .venv/bin/activate`) or run `pip install -r requirements.txt`.
- `AuthenticationError` / 401 from OpenAI — your `.env` file doesn't have a
  valid key, or you forgot to save it after pasting.
- `RateLimitError` — you're on a free-tier key with low limits; wait a minute
  and retry, or add billing to your OpenAI account.
- Answers say "the context doesn't contain the answer" for everything — run
  `python build_index.py` again; the index is probably empty or stale.
