"""
Phase 1, Step 1 (Notion source): pull documents straight from Notion.

This is the Notion equivalent of `load_documents()` in ingest.py. Instead of
reading .txt files from a folder, it reads pages from Notion and returns the
*exact same shape* the rest of the pipeline already expects:

    [{"source": <page title>, "doc_id": <page id>, "text": <page content>}, ...]

Because the output shape is identical to the .txt loader, nothing else in the
pipeline (chunking, embedding, BM25, retrieval, answering) has to change.

It supports two ways of getting content, chosen automatically in .env:
  - NOTION_PAGE_ID set  -> read that page AND every sub-page nested under it
                           (best when your notes are organised as pages).
  - NOTION_DATABASE_ID  -> read every row/page of a Notion database.
If both are set, the page tree wins.

One-time Notion setup:
  1. Go to https://www.notion.so/my-integrations and create an integration.
     Copy its "Internal Integration Secret" -> .env as NOTION_API_KEY.
  2. Open the top page you want to use, click "..." -> "Connections" ->
     add your integration. Sub-pages inherit this access automatically.
  3. Copy that page's id from its URL -> .env as NOTION_PAGE_ID.
"""
import time

from notion_client import Client
from notion_client.errors import (
    APIErrorCode,
    APIResponseError,
    HTTPResponseError,
    RequestTimeoutError,
)

import config

REQUEST_INTERVAL = 0.35   # seconds between calls; Notion allows ~3 requests/second
MAX_RETRIES = 5           # how many times to retry a call that fails transiently
REQUEST_TIMEOUT_MS = 60_000


def _get_client() -> Client:
    """Create an authenticated Notion client from the token in config/.env."""
    if not config.NOTION_API_KEY:
        raise RuntimeError(
            "NOTION_API_KEY is missing. Add it to your .env file. "
            "Get it from https://www.notion.so/my-integrations"
        )
    return Client(auth=config.NOTION_API_KEY, timeout_ms=REQUEST_TIMEOUT_MS)


def _rich_text_to_plain(rich_text: list[dict]) -> str:
    """Notion stores text as a list of 'rich text' fragments; join their plain text."""
    return "".join(fragment.get("plain_text", "") for fragment in rich_text)


def _block_to_text(block: dict) -> str:
    """
    Turn a single Notion block into a line of plain text.

    Notion has many block types (paragraph, heading_1, bulleted_list_item, ...).
    They all keep their text under a key named after the block type, inside a
    "rich_text" list. We handle the common text-bearing types and skip the rest
    (images, dividers, etc.) since they have no useful text for a RAG system.
    """
    block_type = block.get("type", "")
    payload = block.get(block_type, {})

    if isinstance(payload, dict) and "rich_text" in payload:
        text = _rich_text_to_plain(payload["rich_text"])
        if block_type in ("bulleted_list_item", "numbered_list_item"):
            return f"- {text}" if text else ""
        if block_type == "to_do":
            checked = "x" if payload.get("checked") else " "
            return f"[{checked}] {text}" if text else ""
        return text

    return ""  # non-text block (image, divider, etc.)


def _request(call, **kwargs):
    """
    Run a Notion API call, retrying the failures that are worth retrying.

    Crawling a large page tree means hundreds of calls, and any one of them can
    fail for reasons that have nothing to do with our request:

      - 429 rate limited: Notion allows ~3 requests/second per integration. Its
        Retry-After header says how long to wait, so honour it.
      - timeout / 5xx: a transient network or Notion-side blip.

    Without this, a single blip 400 pages into a crawl throws the whole run away.
    Anything else (bad token, page not shared) is a real error and re-raised
    immediately, since retrying it would just fail five more times.
    """
    for attempt in range(MAX_RETRIES):
        try:
            return call(**kwargs)
        except APIResponseError as err:
            if err.code != APIErrorCode.RateLimited or attempt == MAX_RETRIES - 1:
                raise
            retry_after = float(err.headers.get("retry-after", 1)) if err.headers else 1.0
            time.sleep(retry_after + 0.5 * attempt)  # extra pause if we keep getting throttled
        except (RequestTimeoutError, HTTPResponseError) as err:
            if attempt == MAX_RETRIES - 1:
                raise
            print(f"  (transient Notion error: {type(err).__name__}; retrying)")
            time.sleep(2 ** attempt)  # exponential backoff: 1s, 2s, 4s, 8s


def _iter_blocks(client: Client, block_id: str):
    """Yield every child block of a page/block, following Notion's pagination."""
    cursor = None
    while True:
        response = _request(
            client.blocks.children.list, block_id=block_id, start_cursor=cursor
        )
        for block in response.get("results", []):
            yield block
        if not response.get("has_more"):
            break
        cursor = response.get("next_cursor")
        time.sleep(REQUEST_INTERVAL)


def _read_page(client: Client, page_id: str) -> tuple[str, list[str]]:
    """
    Read a page's blocks ONCE, returning both its text and its sub-page ids.

    Text and sub-pages come from the same list of blocks, so fetching them in a
    single pass halves the number of API calls (and how hard we hit the limit).
    """
    lines: list[str] = []
    child_ids: list[str] = []
    for block in _iter_blocks(client, page_id):
        if block.get("type") == "child_page":
            child_ids.append(block["id"])
        line = _block_to_text(block)
        if line:
            lines.append(line)
    return "\n".join(lines), child_ids


def _page_title_from_page(page: dict) -> str:
    """Get a readable title from a page object fetched via pages.retrieve()."""
    for prop in page.get("properties", {}).values():
        if prop.get("type") == "title":
            title = _rich_text_to_plain(prop.get("title", []))
            if title:
                return title
    return page.get("id", "untitled-notion-page")


def load_page_tree(root_page_id: str) -> list[dict]:
    """
    Read a root page and EVERY sub-page nested under it, at any depth.

    Returns one {"source": title, "text": content} dict per page, matching the
    .txt loader exactly. Uses a visited-set so a page is never read twice.
    """
    client = _get_client()
    docs: list[dict] = []
    visited: set[str] = set()
    stack = [root_page_id]

    while stack:
        page_id = stack.pop()
        if page_id in visited:
            continue
        visited.add(page_id)

        # Title comes from the page object; text and sub-pages come from its blocks.
        page = _request(client.pages.retrieve, page_id=page_id)
        title = _page_title_from_page(page)
        time.sleep(REQUEST_INTERVAL)

        text, child_ids = _read_page(client, page_id)
        if text.strip():
            # Notion page titles are not unique, so doc_id carries the page id.
            docs.append({"source": title, "doc_id": page_id, "text": text, "source_type": "notion"})

        print(f"  read: {title} ({len(docs)} pages so far)")
        stack.extend(child_ids)  # queue up any sub-pages to read next
        time.sleep(REQUEST_INTERVAL)

    return docs


def load_database(database_id: str) -> list[dict]:
    """Read every page (row) of a Notion database. Same output shape as above."""
    client = _get_client()
    docs: list[dict] = []
    cursor = None
    while True:
        response = _request(
            client.databases.query, database_id=database_id, start_cursor=cursor
        )
        for page in response.get("results", []):
            text, _child_ids = _read_page(client, page["id"])
            if text.strip():
                docs.append({
                    "source": _page_title_from_page(page),
                    "doc_id": page["id"],
                    "text": text,
                    "source_type": "notion",
                })
        if not response.get("has_more"):
            break
        cursor = response.get("next_cursor")
    return docs


def load_single_page(page_id: str) -> list[dict]:
    """
    Read exactly ONE page (no sub-pages) and return it in the standard shape.

    Used by embed_page.py to re-embed just the page you name, so you only pay to
    embed that one page instead of the whole tree.
    """
    client = _get_client()
    page = _request(client.pages.retrieve, page_id=page_id)
    title = _page_title_from_page(page)
    text, _child_ids = _read_page(client, page_id)
    if not text.strip():
        return []
    return [{"source": title, "doc_id": page_id, "text": text, "source_type": "notion"}]


def normalize_page_id(page_ref: str) -> str:
    """
    Accept a Notion page URL *or* a raw id and return the id the API wants.

    A URL looks like https://www.notion.so/Title-<32 hex chars>?... - the id is
    the final path segment, always dash-separated from the title. We look for a
    hex id WITHOUT stripping dashes first, so hex-ish letters in the title (e.g.
    "Cafe", "Deadline") can't accidentally merge into the id.
    """
    import re
    cleaned = page_ref.strip().split("?")[0].rstrip("/")

    # 1. Dashed UUID form (8-4-4-4-12), e.g. a raw id copied from the API.
    dashed = re.findall(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        cleaned,
    )
    if dashed:
        return dashed[-1].replace("-", "")

    # 2. Plain 32-hex run (URL slug or a bare id). Dashes in the URL separate the
    #    title from the id, so this only matches the id itself.
    plain = re.findall(r"[0-9a-fA-F]{32}", cleaned)
    if plain:
        return plain[-1]

    raise ValueError(
        f"Could not find a Notion page id in: {page_ref!r}. "
        "Paste the page URL or its 32-character id."
    )


def load_notion_documents() -> list[dict]:
    """
    Entry point used by ingest.py. Picks page-tree mode or database mode based
    on which id is set in .env (page tree takes priority if both are present).
    """
    if config.NOTION_PAGE_ID:
        return load_page_tree(config.NOTION_PAGE_ID)
    if config.NOTION_DATABASE_ID:
        return load_database(config.NOTION_DATABASE_ID)
    raise RuntimeError(
        "Set NOTION_PAGE_ID (recommended) or NOTION_DATABASE_ID in your .env file."
    )
