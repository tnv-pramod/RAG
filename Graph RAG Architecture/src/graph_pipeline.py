"""
Graph RAG orchestrator.

Flow:
  1. Find the entities the question mentions in the knowledge graph.
  2. Gather their neighbourhood — a subgraph of connected entities + relationships.
  3. Feed that subgraph (as text) to the LLM and get a grounded answer.

Self-contained: it uses only the knowledge graph (src/graph_store.py) and one LLM
call to write the final answer. No vector DB, no other pipeline.

Use it via:  python ask_graph.py "your question"
"""
from openai import OpenAI

import config
from src.graph_store import load_graph, query_graph

_client = OpenAI(api_key=config.OPENAI_API_KEY)

_ANSWER_SYSTEM = (
    "Answer the question using ONLY the knowledge-graph context (entities and their "
    "relationships) provided. Explain connections where relevant. If the context "
    "doesn't contain the answer, say so plainly."
)


def graph_ask(question: str) -> dict:
    graph = load_graph()
    result = query_graph(question, graph)
    print(f"  [graph] matched entities: {result['matched_entities'] or '(none)'}  "
          f"| subgraph: {result['subgraph_nodes']} nodes, {result['subgraph_edges']} edges")

    if not result["context"]:
        return {
            "question": question,
            "answer": "I couldn't find any related entities in the knowledge graph for that.",
            **result,
        }

    resp = _client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": _ANSWER_SYSTEM},
            {"role": "user", "content": f"CONTEXT:\n{result['context']}\n\nQUESTION: {question}"},
        ],
        temperature=0.0,
    )
    return {"question": question, "answer": resp.choices[0].message.content.strip(), **result}
