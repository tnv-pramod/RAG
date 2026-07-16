"""
Build the knowledge graph for Graph RAG.

Reads your documents (SOURCE_TYPE: notion / pdf / txt), chunks them, asks the LLM
to extract entities + relationships from each chunk, assembles a knowledge graph,
and saves it to GRAPH_PATH.

Run this once, and again whenever your documents change.

Usage:
    python build_graph.py
"""
import sys

import config
from src.ingest import build_chunks
from src.graph_store import build_graph, save_graph

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    source = "Notion" if config.SOURCE_TYPE == "notion" else config.DATA_DIR
    print(f"Loading + chunking documents from {source} ...")
    chunks = build_chunks(config.DATA_DIR, config.CHUNK_SIZE_TOKENS, config.CHUNK_OVERLAP_TOKENS)
    print(f"Created {len(chunks)} chunks. Extracting entities + relationships (LLM calls)...")

    graph = build_graph(chunks)
    save_graph(graph)

    print(f"\nDone. Knowledge graph: {graph.number_of_nodes()} entities, "
          f"{graph.number_of_edges()} relationships -> {config.GRAPH_PATH}")
    print('Try: python ask_graph.py "how are X and Y related?"')


if __name__ == "__main__":
    main()
