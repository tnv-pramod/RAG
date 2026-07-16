"""
Contextual RAG — situate each chunk within its document before indexing.

=========================  THE ARCHITECTURE  =========================

When a document is split into chunks, each chunk loses the context around it. A
chunk that reads *"...he approved it within two days..."* is nearly useless on its
own — who is "he"? approved what? Embedded like that, it won't match a query like
*"how long does manager refund approval take?"*.

Contextual RAG fixes this AT BUILD TIME. Before embedding a chunk, an LLM looks at
the WHOLE document and writes a short blurb that situates the chunk, e.g.
*"This is from the 2024 refund policy, describing manager approval of refunds."*
That blurb is prepended to the chunk, and the combined text is what gets embedded
and BM25-indexed. Now the once-ambiguous chunk is self-explanatory and retrievable.

Query time is unchanged — the improvement is entirely in how the chunks were
prepared. (This is Anthropic's "Contextual Retrieval".)
"""
from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

_SYSTEM = (
    "You situate a chunk within its document. Given the whole document and one chunk "
    "from it, write a SHORT context (1-2 sentences) that says what this chunk is "
    "about and where it fits — so the chunk makes sense on its own. Output ONLY the "
    "context, no preamble."
)


def contextualize_chunk(document: str, chunk: str) -> str:
    """Return a short context blurb that situates `chunk` within `document`."""
    doc = document[: config.CONTEXTUAL_MAX_DOC_CHARS]
    try:
        resp = _client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": f"<document>\n{doc}\n</document>\n\n"
                                            f"<chunk>\n{chunk}\n</chunk>\n\nShort context:"},
            ],
            temperature=0.0,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return ""  # on failure, fall back to the raw chunk (no context prepended)
