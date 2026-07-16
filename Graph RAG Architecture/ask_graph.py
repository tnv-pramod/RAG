"""
Ask a question using Graph RAG.

It finds the entities your question mentions in the knowledge graph, gathers their
connected neighbourhood, and answers from those entities + relationships. Great for
questions about how things CONNECT.

Build the graph first:
    python build_graph.py

Usage:
    python ask_graph.py "how are mentors and payouts related?"
    python ask_graph.py "what is connected to the onboarding process?"
"""
import sys

from src.graph_pipeline import graph_ask

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask_graph.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    result = graph_ask(question)

    print(f"\nMATCHED ENTITIES: {', '.join(result['matched_entities']) or '(none)'}")
    print(f"SUBGRAPH: {result['subgraph_nodes']} entities, {result['subgraph_edges']} relationships")
    print("\nANSWER:\n" + result["answer"])


if __name__ == "__main__":
    main()
