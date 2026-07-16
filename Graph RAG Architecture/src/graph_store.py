"""
Graph RAG — build and query a knowledge graph of entities + relationships.

=========================  THE ARCHITECTURE  =========================

Plain RAG matches loose CHUNKS of text. Graph RAG instead builds a map of the
ENTITIES in your documents and how they CONNECT, then answers by walking that map.

    BUILD TIME
      documents -> chunks -> LLM extracts (entity, relationship, entity) triples
                          -> assemble a knowledge graph (nodes = entities,
                             edges = relationships)

    QUERY TIME
      question -> find the entities it mentions in the graph
               -> gather their neighbourhood (a subgraph of connected nodes/edges)
               -> feed that subgraph to the LLM as context -> answer

Why it helps: some questions are about CONNECTIONS and multi-hop reasoning
("who reports to X's manager?", "how are A and B related?") that flat chunk search
misses. A graph makes those relationships explicit.

Stored with networkx and pickle. Nodes carry a description; edges carry the
relationship label. Both remember which source chunk they came from.
"""
import json
import pickle

import networkx as nx
from openai import OpenAI

import config

_client = OpenAI(api_key=config.OPENAI_API_KEY)

# --- Extraction: text -> entities + relationships --------------------------
_EXTRACT_SYSTEM = (
    "Extract a knowledge graph from the text. Return entities (people, orgs, "
    "products, concepts, places) and the relationships between them. Keep entity "
    "names short and canonical. "
    'Respond ONLY as JSON: {"entities":[{"name":"...","type":"...","description":"..."}],'
    '"relationships":[{"source":"...","target":"...","relation":"..."}]}'
)


def _extract(text: str) -> dict:
    """Ask the LLM for the entities + relationships in one chunk. {} on failure."""
    try:
        resp = _client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[{"role": "system", "content": _EXTRACT_SYSTEM},
                      {"role": "user", "content": text}],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        return json.loads(resp.choices[0].message.content)
    except Exception:
        return {}


def _key(name: str) -> str:
    return name.strip().lower()


def build_graph(chunks: list[dict]) -> nx.MultiDiGraph:
    """
    Turn chunks into a knowledge graph.

    Nodes are entities (attrs: name, type, descriptions, sources).
    Edges are relationships (attrs: relation, source chunk).
    """
    g = nx.MultiDiGraph()
    for n, c in enumerate(chunks, 1):
        data = _extract(c["text"])
        src = c.get("source", "")
        for e in data.get("entities", []):
            name = (e.get("name") or "").strip()
            if not name:
                continue
            k = _key(name)
            if k not in g:
                g.add_node(k, name=name, type=e.get("type", ""), descriptions=[], sources=set())
            if e.get("description"):
                g.nodes[k]["descriptions"].append(e["description"])
            g.nodes[k]["sources"].add(src)
        rels = data.get("relationships", [])[: config.GRAPH_MAX_TRIPLES_PER_CHUNK]
        for r in rels:
            s, t = (r.get("source") or "").strip(), (r.get("target") or "").strip()
            rel = (r.get("relation") or "related to").strip()
            if not s or not t:
                continue
            for name in (s, t):  # make sure both endpoints exist as nodes
                k = _key(name)
                if k not in g:
                    g.add_node(k, name=name, type="", descriptions=[], sources=set())
            g.add_edge(_key(s), _key(t), relation=rel, source=src)
        print(f"  [graph] chunk {n}/{len(chunks)}: {g.number_of_nodes()} entities, {g.number_of_edges()} relationships")
    return g


def save_graph(g: nx.MultiDiGraph, path: str = None) -> None:
    with open(path or config.GRAPH_PATH, "wb") as f:
        pickle.dump(g, f)


def load_graph(path: str = None) -> nx.MultiDiGraph:
    with open(path or config.GRAPH_PATH, "rb") as f:
        return pickle.load(f)


# --- Query: find entities, gather their neighbourhood ----------------------
_QUERY_ENTS_SYSTEM = (
    "List the key entities (names of people, orgs, products, concepts, places) the "
    'question is about. Respond ONLY as JSON: {"entities":["...","..."]}'
)


def _query_entities(question: str) -> list[str]:
    try:
        resp = _client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[{"role": "system", "content": _QUERY_ENTS_SYSTEM},
                      {"role": "user", "content": question}],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        return json.loads(resp.choices[0].message.content).get("entities", [])
    except Exception:
        return []


def _match_nodes(g: nx.MultiDiGraph, names: list[str], question: str) -> list[str]:
    """Match query entity names (and words in the question) to graph node keys."""
    matched = set()
    candidates = [_key(n) for n in names]
    q = question.lower()
    for k, attrs in g.nodes(data=True):
        nm = attrs.get("name", k).lower()
        if k in candidates or any(c and (c in k or k in c) for c in candidates):
            matched.add(k)
        elif nm and nm in q:            # the entity name appears in the question
            matched.add(k)
    return list(matched)


def query_graph(question: str, g: nx.MultiDiGraph = None) -> dict:
    """
    Find the question's entities in the graph, expand to their neighbourhood, and
    return a context string (entities + relationships) plus what matched.
    """
    g = g if g is not None else load_graph()
    seeds = _match_nodes(g, _query_entities(question), question)

    # Expand outward GRAPH_MAX_HOPS from the seed nodes.
    nodes = set(seeds)
    frontier = set(seeds)
    for _ in range(max(config.GRAPH_MAX_HOPS, 0)):
        nxt = set()
        for k in frontier:
            nxt.update(g.successors(k))
            nxt.update(g.predecessors(k))
        nodes |= nxt
        frontier = nxt

    # Build a readable context from the subgraph.
    ent_lines, rel_lines = [], []
    for k in nodes:
        a = g.nodes[k]
        desc = "; ".join(dict.fromkeys(a.get("descriptions", [])))  # dedupe, keep order
        ent_lines.append(f"- {a.get('name', k)}" + (f": {desc}" if desc else ""))
    for s, t, data in g.edges(nodes, data=True):
        if s in nodes and t in nodes:
            rel_lines.append(f"- {g.nodes[s]['name']} --[{data.get('relation','related to')}]--> {g.nodes[t]['name']}")

    context = ""
    if ent_lines:
        context += "ENTITIES:\n" + "\n".join(sorted(set(ent_lines))) + "\n\n"
    if rel_lines:
        context += "RELATIONSHIPS:\n" + "\n".join(sorted(set(rel_lines)))

    return {
        "matched_entities": [g.nodes[k]["name"] for k in seeds],
        "subgraph_nodes": len(nodes),
        "subgraph_edges": len(rel_lines),
        "context": context.strip(),
    }
