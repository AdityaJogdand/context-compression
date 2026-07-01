"""
sce/dependency_graph.py

Stage 2 — Semantic Compression Engine
Step 2: Dependency Graph (cosine similarity edition)

Architecture
────────────
Old approach: keyword / substring matching between item texts.
  Problem: "graph library" never matched "NetworkX", "GPT" never matched
  "GPT-4o", cross-stream semantic links were invisible. Result: ~6 edges
  across 31 nodes.

New approach: dense sentence embeddings + cosine similarity.
  1. Embed every memory item as a vector (all-MiniLM-L6-v2, 384-dim).
  2. Compute the full N×N cosine similarity matrix.
  3. Draw an edge wherever sim ≥ THRESHOLD (default 0.45).
  4. Set edge type from the (source_type, target_type) pair.
  5. Weight each edge by its similarity score.

Result: semantically related items connect regardless of surface wording.
"Build dependency graph" correctly links to "NetworkX" because both talk
about graph data structures — even though neither text contains the other.

Dependencies
────────────
  pip install sentence-transformers networkx

The model (all-MiniLM-L6-v2, ~80 MB) is downloaded on first run and cached
by sentence-transformers in ~/.cache/torch/sentence_transformers/.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

# Similarity threshold — pairs below this score get no edge.
# 0.45 is deliberately conservative: high enough to avoid noise,
# low enough to catch cross-stream semantic links.
# Tune this for your corpus: lower = denser graph, higher = sparser.
SIMILARITY_THRESHOLD = 0.45

# Edge types — assigned by (source_type, target_type) pair
EDGE_REQUIRES    = "requires"
EDGE_SUPPORTS    = "supports"
EDGE_CONTRADICTS = "contradicts"   # reserved; set manually via override rules

# Which (source_type, target_type) pairs produce which edge type
EDGE_TYPE_MAP: dict[tuple[str, str], str] = {
    ("task",      "entity"):    EDGE_REQUIRES,
    ("task",      "fact"):      EDGE_SUPPORTS,
    ("task",      "goal"):      EDGE_SUPPORTS,
    ("task",      "reasoning"): EDGE_SUPPORTS,
    ("goal",      "entity"):    EDGE_REQUIRES,
    ("goal",      "task"):      EDGE_SUPPORTS,
    ("reasoning", "task"):      EDGE_SUPPORTS,
    ("reasoning", "entity"):    EDGE_REQUIRES,
    ("reasoning", "fact"):      EDGE_SUPPORTS,
    ("fact",      "entity"):    EDGE_REQUIRES,
    ("fact",      "goal"):      EDGE_SUPPORTS,
    ("preference","task"):      EDGE_SUPPORTS,
    ("preference","entity"):    EDGE_SUPPORTS,
    ("identity",  "entity"):    EDGE_REQUIRES,
}

DEFAULT_EDGE_TYPE = EDGE_SUPPORTS


# ── Result container ───────────────────────────────────────────────────────────

@dataclass
class GraphResult:
    graph:          nx.DiGraph
    must_include:   set
    anchors:        list
    edge_summary:   dict = field(default_factory=dict)
    promoted_nodes: list = field(default_factory=list)


# ── Node text extraction ───────────────────────────────────────────────────────

def _item_text(item) -> str:
    """
    Build the richest possible text representation of a memory item
    for embedding. Combines all meaningful text fields so the embedding
    captures the full semantic content, not just a short label.
    """
    parts = []
    for attr in ("task", "value", "name", "conclusion"):
        v = getattr(item, attr, None)
        if v:
            parts.append(str(v))
            break
    for attr in ("source", "evidence"):
        v = getattr(item, attr, None)
        if v and isinstance(v, str) and len(v) > 10:
            parts.append(v)
            break
    steps = getattr(item, "steps", None)
    if steps and isinstance(steps, list):
        parts.extend(steps[:2])
    subject = getattr(item, "subject", None)
    if subject:
        parts.append(str(subject))
    return " ".join(parts)[:512]


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph(
    state,
    threshold:    float = SIMILARITY_THRESHOLD,
    model_name:   str   = "all-MiniLM-L6-v2",
) -> nx.DiGraph:
    """
    Build the dependency graph using cosine similarity between sentence
    embeddings of all memory items.

    Parameters
    ──────────
    state       MemoryState object
    threshold   cosine similarity cutoff (0.0–1.0). Default 0.45.
    model_name  sentence-transformers model. Default all-MiniLM-L6-v2.

    Node attributes: type, label, salience, tier, text, data
    Edge attributes: type, weight (similarity score), reason
    """
    from sentence_transformers import SentenceTransformer

    G = nx.DiGraph()

    # ── 1. Collect all items with their type ───────────────────────────────────
    all_items: list[tuple[str, str, object]] = []  # (memory_id, node_type, item)

    def _collect(items, node_type: str):
        for item in items:
            nid = getattr(item, "memory_id", None)
            if not nid:
                logger.warning("Skipping %s with no memory_id: %s", node_type, item)
                continue
            all_items.append((nid, node_type, item))

    _collect(getattr(state, "identities",       []), "identity")
    _collect(getattr(state, "preferences",      []), "preference")
    _collect(getattr(state, "tasks",            []), "task")
    _collect(getattr(state, "goals",            []), "goal")
    _collect(getattr(state, "entities",         []), "entity")
    _collect(getattr(state, "facts",            []), "fact")
    _collect(getattr(state, "reasoning_chains", []), "reasoning")

    if not all_items:
        logger.warning("No items to embed — returning empty graph.")
        return G

    logger.info("Embedding %d memory items with %s...", len(all_items), model_name)

    # ── 2. Embed all items ─────────────────────────────────────────────────────
    model  = SentenceTransformer(model_name)
    texts  = [_item_text(item) for _, _, item in all_items]
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,   # unit vectors → dot product = cosine sim
    )

    # ── 3. Add nodes ───────────────────────────────────────────────────────────
    for idx, (nid, ntype, item) in enumerate(all_items):
        label = _item_text(item)[:60]
        G.add_node(
            nid,
            type=ntype,
            label=label,
            salience=getattr(item, "salience_score", 0.0),
            tier=getattr(item, "tier", 0),
            embedding=embeddings[idx],
            text=texts[idx],
            data=item,
        )

    logger.info("Nodes added: %d", G.number_of_nodes())

    # ── 4. Compute N×N cosine similarity and draw edges ────────────────────────
    # embeddings are already L2-normalised so cosine = dot product
    sim_matrix = embeddings @ embeddings.T   # shape: (N, N)

    n = len(all_items)
    edges_added = 0

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            sim = float(sim_matrix[i, j])
            if sim < threshold:
                continue

            src_id,   src_type,  _ = all_items[i]
            tgt_id,   tgt_type,  _ = all_items[j]

            # Skip if already connected in this direction
            if G.has_edge(src_id, tgt_id):
                continue

            edge_type = EDGE_TYPE_MAP.get(
                (src_type, tgt_type), DEFAULT_EDGE_TYPE
            )

            G.add_edge(
                src_id, tgt_id,
                type=edge_type,
                weight=round(sim, 4),
                reason=f"cosine similarity {sim:.3f}"
            )
            edges_added += 1

    counts = {
        EDGE_REQUIRES:    sum(1 for *_, d in G.edges(data=True) if d["type"] == EDGE_REQUIRES),
        EDGE_SUPPORTS:    sum(1 for *_, d in G.edges(data=True) if d["type"] == EDGE_SUPPORTS),
        EDGE_CONTRADICTS: sum(1 for *_, d in G.edges(data=True) if d["type"] == EDGE_CONTRADICTS),
    }
    logger.info(
        "Edges added: %d at threshold %.2f  (requires=%d, supports=%d, contradicts=%d)",
        edges_added, threshold, counts[EDGE_REQUIRES], counts[EDGE_SUPPORTS], counts[EDGE_CONTRADICTS]
    )

    return G


# ── Must-include computation ───────────────────────────────────────────────────

def get_must_include(
    G:        nx.DiGraph,
    seed_ids: list[str],
) -> tuple[set, list]:
    """
    Walk all REQUIRES edges reachable from seed_ids.

    Returns (must_include_set, promoted_nodes).
    Promoted nodes = items below Tier 1 that must be kept because a
    Tier 1 + Tier 2 task depends on them via a REQUIRES edge.
    """
    must     = set(seed_ids)
    promoted = []

    for nid in list(seed_ids):
        if nid not in G:
            continue
        for src, tgt, data in G.out_edges(nid, data=True):
            if data.get("type") != EDGE_REQUIRES:
                continue
            try:
                reachable = nx.descendants(G, tgt)
            except nx.NetworkXError:
                reachable = set()
            reachable.add(tgt)
            for dep in reachable:
                if dep not in must:
                    promoted.append(dep)
                    logger.info(
                        "Promoted %-45s  (required by '%s')",
                        G.nodes[dep].get("label", dep)[:45],
                        G.nodes[nid].get("label", nid)[:35],
                    )
            must.update(reachable)

    return must, promoted


# ── Semantic anchors ───────────────────────────────────────────────────────────

def semantic_anchors(G: nx.DiGraph, top_n: int = 5) -> list:
    """
    Nodes with highest in-degree = semantic anchors.
    Many items point to these → they are the gravitational centres of the
    conversation. Dropping them breaks coherence for multiple streams.
    """
    ranked = sorted(
        G.nodes(data=True),
        key=lambda x: G.in_degree(x[0]),
        reverse=True,
    )
    return [
        {
            "id":        nid,
            "label":     attrs.get("label", "")[:60],
            "type":      attrs.get("type",  ""),
            "in_degree": G.in_degree(nid),
            "tier":      attrs.get("tier",  0),
        }
        for nid, attrs in ranked
        if G.in_degree(nid) > 0
    ][:top_n]


# ── Main entry point ───────────────────────────────────────────────────────────

def analyse(
    state,
    tier1_ids:    list[str],
    tier2_ids:    Optional[list[str]] = None,
    threshold:    float = SIMILARITY_THRESHOLD,
    anchor_top_n: int   = 5,
    model_name:   str   = "all-MiniLM-L6-v2",
) -> GraphResult:
    """
    Full dependency graph analysis.

    Seed set for must-include = tier1_ids + all task IDs from tier2_ids.
    Tasks have REQUIRES edges to entities; including them in the seed
    ensures dependency promotion fires even when tasks score Tier 2.
    """
    G = build_graph(state, threshold=threshold, model_name=model_name)

    seed = list(tier1_ids)
    if tier2_ids:
        for nid in tier2_ids:
            if nid in G and G.nodes[nid].get("type") == "task" and nid not in seed:
                seed.append(nid)

    must_include, promoted = get_must_include(G, seed)
    anchors                = semantic_anchors(G, top_n=anchor_top_n)

    edge_summary = {
        "total":       G.number_of_edges(),
        "requires":    sum(1 for *_, d in G.edges(data=True) if d.get("type") == EDGE_REQUIRES),
        "supports":    sum(1 for *_, d in G.edges(data=True) if d.get("type") == EDGE_SUPPORTS),
        "contradicts": sum(1 for *_, d in G.edges(data=True) if d.get("type") == EDGE_CONTRADICTS),
    }

    return GraphResult(
        graph=G,
        must_include=must_include,
        anchors=anchors,
        edge_summary=edge_summary,
        promoted_nodes=promoted,
    )


# ── Export for PCP / visualiser ────────────────────────────────────────────────

def export_json(result: GraphResult) -> dict:
    """Serialise to a JSON-safe dict. Strips numpy arrays before export."""
    G = result.graph
    return {
        "nodes": [
            {
                "id":    nid,
                "type":  attrs.get("type"),
                "label": attrs.get("label"),
                "tier":  attrs.get("tier", 0),
            }
            for nid, attrs in G.nodes(data=True)
        ],
        "edges": [
            {
                "source": src,
                "target": tgt,
                "type":   data.get("type"),
                "weight": data.get("weight", 0.0),
                "reason": data.get("reason", ""),
            }
            for src, tgt, data in G.edges(data=True)
        ],
        "must_include":   list(result.must_include),
        "anchors":        result.anchors,
        "promoted_nodes": result.promoted_nodes,
        "edge_summary":   result.edge_summary,
    }


# ── Terminal report ────────────────────────────────────────────────────────────

def print_graph_report(result: GraphResult):
    G = result.graph
    print("\n===== DEPENDENCY GRAPH =====")
    print(f"Nodes : {G.number_of_nodes()}")
    print(
        f"Edges : {G.number_of_edges()}  "
        f"(requires={result.edge_summary.get('requires', 0)}, "
        f"supports={result.edge_summary.get('supports', 0)}, "
        f"contradicts={result.edge_summary.get('contradicts', 0)})"
    )
    print(f"Threshold: {SIMILARITY_THRESHOLD}")

    print("\n--- Semantic anchors (high in-degree) ---")
    if result.anchors:
        for a in result.anchors:
            print(f"  [{a['type']:<12}]  in-degree={a['in_degree']}  {a['label'][:50]}")
    else:
        print("  (none)")

    print(f"\n--- Must-include: {len(result.must_include)} items locked ---")

    if result.promoted_nodes:
        print(f"\n--- Promoted ({len(result.promoted_nodes)}) ---")
        for nid in result.promoted_nodes:
            print(f"  [{G.nodes[nid].get('type','?'):<12}]  {G.nodes[nid].get('label', nid)[:50]}")
    else:
        print("\n--- No promotions (all deps already in seed) ---")

    print("============================\n")