"""
sce/dependency_graph.py

Stage 2 — Semantic Compression Engine
Step 2: Dependency Graph

Builds a directed graph from a MemoryState where:
  - Nodes  = individual memory items
  - Edges  = semantic relationships between them

Three edge types:
  REQUIRES    — hard dependency  (A cannot exist in PCP without B)
  SUPPORTS    — soft dependency  (B enriches A but is not critical)
  CONTRADICTS — override signal  (A supersedes B)

Key functions:
  build_graph(state)               -> nx.DiGraph
  get_must_include(G, seed_ids)    -> (must_set, promoted_list)
  semantic_anchors(G, top_n)       -> list[dict]
  analyse(state, tier1_ids)        -> GraphResult
  export_json(result)              -> dict   (JSON-safe for PCP)
  print_graph_report(result)       -> None
"""

import re
import json
import logging
from dataclasses import dataclass, field
from typing import Optional

import networkx as nx

logger = logging.getLogger(__name__)

# ── Edge type constants ────────────────────────────────────────────────────────

EDGE_REQUIRES    = "requires"      # hard — must travel together
EDGE_SUPPORTS    = "supports"      # soft — useful but droppable
EDGE_CONTRADICTS = "contradicts"   # newer overrides older


# ── Result container ───────────────────────────────────────────────────────────

@dataclass
class GraphResult:
    graph:          nx.DiGraph
    must_include:   set
    anchors:        list
    edge_summary:   dict = field(default_factory=dict)
    promoted_nodes: list = field(default_factory=list)


# ── Internal helpers ───────────────────────────────────────────────────────────

_STOPWORDS = {
    "the", "a", "an", "is", "to", "of", "and", "for",
    "in", "that", "it", "on", "at", "by", "with", "as",
    "be", "this", "from", "or", "but", "not", "are", "was",
    "build", "create", "use", "using", "used",
}


def _tokenise(text: str) -> set:
    tokens = set(re.findall(r"[a-zA-Z0-9_\-\.]+", text.lower()))
    return tokens - _STOPWORDS


def _text_of(item) -> str:
    """Pull the primary text field from any memory item."""
    for attr in ("task", "value", "name", "conclusion"):
        val = getattr(item, attr, None)
        if val:
            return str(val)
    return ""


def _source_of(item) -> str:
    """Pull the source / evidence text from any memory item."""
    for attr in ("source", "evidence"):
        val = getattr(item, attr, None)
        if val:
            return str(val)
    return ""


def _mentions(text: str, name: str) -> bool:
    """True if name appears as a whole word (case-insensitive) in text.
    For compound names (containing hyphen or space), also check if the first token
    appears as a whole word to catch mentions like 'GPT' in 'GPT-4o'."""
    if not name or not text:
        return False
    text_low = text.lower()
    name_low = name.lower()
    # Whole word match
    pattern = r"\b" + re.escape(name_low) + r"\b"
    if re.search(pattern, text_low):
        return True
    # Fallback for compound names: check first token
    # Only if name contains hyphen or space and is not a single short word
    if "-" in name or " " in name:
        # Get first token (split by hyphen or space)
        first_token = re.split(r"[- ]", name_low)[0]
        # Avoid false positives: ignore if first token is a stopword or too short
        if len(first_token) >= 2 and first_token not in _STOPWORDS:
            pattern2 = r"\b" + re.escape(first_token) + r"\b"
            if re.search(pattern2, text_low):
                return True
    return False


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph(state) -> nx.DiGraph:
    """
    Build the dependency graph from a MemoryState.

    Node attributes
    ───────────────
    type      — "task" | "goal" | "entity" | "fact" | "reasoning"
                | "preference" | "identity"
    label     — short human-readable label (≤60 chars)
    salience  — score from salience scorer (0.0 if not yet scored)
    tier      — 1 | 2 | 3  (0 if not yet tiered)
    data      — reference to the original Pydantic object

    Edge attributes
    ───────────────
    type      — EDGE_REQUIRES | EDGE_SUPPORTS | EDGE_CONTRADICTS
    reason    — short explanation string
    """

    G = nx.DiGraph()

    # ── 1. Add all nodes ───────────────────────────────────────────────────────

    def _add(items, node_type: str):
        for item in items:
            nid = getattr(item, "memory_id", None)
            if not nid:
                logger.warning(
                    "Skipping %s item with no memory_id: %s", node_type, item
                )
                continue
            G.add_node(
                nid,
                type=node_type,
                label=_text_of(item)[:60],
                salience=getattr(item, "salience_score", 0.0),
                tier=getattr(item, "tier", 0),
                data=item,
            )

    _add(getattr(state, "identities",       []), "identity")
    _add(getattr(state, "preferences",      []), "preference")
    _add(getattr(state, "tasks",            []), "task")
    _add(getattr(state, "goals",            []), "goal")
    _add(getattr(state, "entities",         []), "entity")
    _add(getattr(state, "facts",            []), "fact")
    _add(getattr(state, "reasoning_chains", []), "reasoning")

    logger.info("Graph — nodes added: %d", G.number_of_nodes())

    # ── 1.5. Link identity and entity nodes with matching names ────────────────────────
    identity_map: dict[str, list[str]] = {}
    entity_map_for_link: dict[str, list[str]] = {}
    for nid, attrs in G.nodes(data=True):
        node_type = attrs["type"]
        name = getattr(attrs["data"], "name", "")
        if not name:
            continue
        name_low = name.lower()
        if node_type == "identity":
            identity_map.setdefault(name_low, []).append(nid)
        elif node_type == "entity":
            entity_map_for_link.setdefault(name_low, []).append(nid)

    for name in set(identity_map.keys()) & set(entity_map_for_link.keys()):
        for id_nid in identity_map[name]:
            for en_nid in entity_map_for_link[name]:
                if id_nid == en_nid:
                    continue
                if not G.has_edge(id_nid, en_nid):
                    G.add_edge(
                        id_nid, en_nid,
                        type=EDGE_REQUIRES,
                        reason="identity and entity refer to the same thing"
                    )
                if not G.has_edge(en_nid, id_nid):
                    G.add_edge(
                        en_nid, id_nid,
                        type=EDGE_REQUIRES,
                        reason="identity and entity refer to the same thing"
                    )

    # ── 2. Build entity lookup map ─────────────────────────────────────────────
    # name.lower() → memory_id
    entity_map: dict[str, str] = {
        getattr(attrs["data"], "name", "").lower(): nid
        for nid, attrs in G.nodes(data=True)
        if attrs["type"] == "entity" and getattr(attrs["data"], "name", "")
    }

    # ── 3. REQUIRES — source mentions entity name ──────────────────────────────
    # Applied to: tasks, goals, reasoning chains, facts, preferences
    requires_types = {"task", "goal", "reasoning", "fact", "preference", "identity"}

    for nid, attrs in G.nodes(data=True):
        if attrs["type"] not in requires_types:
            continue
        combined = _text_of(attrs["data"]) + " " + _source_of(attrs["data"])

        for ename, eid in entity_map.items():
            if eid == nid:
                continue
            if _mentions(combined, ename):
                if not G.has_edge(nid, eid):
                    G.add_edge(
                        nid, eid,
                        type=EDGE_REQUIRES,
                        reason=f"{attrs['type']} mentions entity '{ename}'"
                    )

    # ── 4. SUPPORTS — token overlap edges ─────────────────────────────────────

    # 4a. fact → goal  (fact provides background for a goal)
    fact_nodes = [n for n, a in G.nodes(data=True) if a["type"] == "fact"]
    goal_nodes = [n for n, a in G.nodes(data=True) if a["type"] == "goal"]

    for fid in fact_nodes:
        f_tokens = _tokenise(_text_of(G.nodes[fid]["data"]))
        for gid in goal_nodes:
            g_tokens = _tokenise(_text_of(G.nodes[gid]["data"]))
            overlap  = f_tokens & g_tokens
            if len(overlap) >= 2:
                if not G.has_edge(fid, gid):
                    G.add_edge(
                        fid, gid,
                        type=EDGE_SUPPORTS,
                        reason=f"fact shares tokens with goal: {overlap}"
                    )

    # 4b. reasoning → task  (reasoning explains a task decision)
    reasoning_nodes = [n for n, a in G.nodes(data=True) if a["type"] == "reasoning"]
    task_nodes      = [n for n, a in G.nodes(data=True) if a["type"] == "task"]

    for rid in reasoning_nodes:
        r_tokens = _tokenise(_text_of(G.nodes[rid]["data"]))
        for tid in task_nodes:
            t_tokens = _tokenise(_text_of(G.nodes[tid]["data"]))
            overlap  = r_tokens & t_tokens
            if len(overlap) >= 2:
                if not G.has_edge(rid, tid):
                    G.add_edge(
                        rid, tid,
                        type=EDGE_SUPPORTS,
                        reason=f"reasoning overlaps with task: {overlap}"
                    )

    # 4c. preference → task  (preference explains tech choice in task)
    pref_nodes = [n for n, a in G.nodes(data=True) if a["type"] == "preference"]

    for pid in pref_nodes:
        pval = _text_of(G.nodes[pid]["data"]).lower()
        if not pval:
            continue
        for tid in task_nodes:
            if _mentions(_text_of(G.nodes[tid]["data"]), pval):
                if not G.has_edge(pid, tid):
                    G.add_edge(
                        pid, tid,
                        type=EDGE_SUPPORTS,
                        reason=f"preference '{pval}' appears in task"
                    )

    # ── 5. NEXT_STEP sequencing edges between tasks ────────────────────────────
    task_label_map: dict[str, str] = {
        _text_of(G.nodes[tid]["data"]).lower().strip(): tid
        for tid in task_nodes
    }

    for tid in task_nodes:
        nxt = getattr(G.nodes[tid]["data"], "next_step", None)
        if not nxt:
            continue
        nxt_lower = nxt.lower().strip()

        # Exact match
        if nxt_lower in task_label_map and task_label_map[nxt_lower] != tid:
            target = task_label_map[nxt_lower]
            if not G.has_edge(tid, target):
                G.add_edge(tid, target, type=EDGE_SUPPORTS,
                           reason="task next_step sequence")
        else:
            # Fuzzy: target label contains next_step hint
            for label, target_id in task_label_map.items():
                if target_id != tid and nxt_lower[:30] in label:
                    if not G.has_edge(tid, target_id):
                        G.add_edge(tid, target_id, type=EDGE_SUPPORTS,
                                   reason="task next_step sequence (fuzzy)")
                    break

    # ── 6. CONTRADICTS — same-category preference conflicts ───────────────────
    for i, p1 in enumerate(pref_nodes):
        for p2 in pref_nodes[i + 1:]:
            d1 = G.nodes[p1]["data"]
            d2 = G.nodes[p2]["data"]
            c1 = getattr(d1, "category", None)
            c2 = getattr(d2, "category", None)
            v1 = _text_of(d1).lower()
            v2 = _text_of(d2).lower()
            if c1 and c2 and c1 == c2 and v1 != v2:
                # Later memory_id wins (lexicographically — uuid v4 is random,
                # so use list order: p2 was added after p1)
                if not G.has_edge(p2, p1):
                    G.add_edge(
                        p2, p1,
                        type=EDGE_CONTRADICTS,
                        reason=f"same category '{c1}': '{v2}' overrides '{v1}'"
                    )

    total = G.number_of_edges()
    counts = {
        EDGE_REQUIRES:    sum(1 for *_, d in G.edges(data=True) if d.get("type") == EDGE_REQUIRES),
        EDGE_SUPPORTS:    sum(1 for *_, d in G.edges(data=True) if d.get("type") == EDGE_SUPPORTS),
        EDGE_CONTRADICTS: sum(1 for *_, d in G.edges(data=True) if d.get("type") == EDGE_CONTRADICTS),
    }
    logger.info("Graph — edges: %d  %s", total, counts)

    return G


# ── Must-include computation ───────────────────────────────────────────────────

def get_must_include(
    G:        nx.DiGraph,
    seed_ids: list[str]
) -> tuple[set, list]:
    """
    Walk all REQUIRES edges reachable from seed_ids.

    Returns
    ───────
    must_include   — set of node IDs the packer cannot drop
    promoted_nodes — IDs that were below seed tier but pulled in by deps
    """
    must     = set(seed_ids)
    promoted = []

    for nid in list(seed_ids):
        if nid not in G:
            continue
        for src, tgt, edge_data in G.out_edges(nid, data=True):
            if edge_data.get("type") != EDGE_REQUIRES:
                continue
            # Collect tgt + all its descendants via any edge type
            try:
                reachable = nx.descendants(G, tgt)
            except nx.NetworkXError:
                reachable = set()
            reachable.add(tgt)

            for dep in reachable:
                if dep not in must:
                    promoted.append(dep)
                    logger.info(
                        "Promoted  %-40s  (required by '%s')",
                        G.nodes[dep].get("label", dep)[:40],
                        G.nodes[nid].get("label", nid)[:40],
                    )
            must.update(reachable)

    return must, promoted


# ── Semantic anchors ───────────────────────────────────────────────────────────

def semantic_anchors(G: nx.DiGraph, top_n: int = 5) -> list:
    """
    Return the top_n nodes with the highest in-degree.

    High in-degree = many other items point to this node = semantic anchor.
    Dropping anchors breaks coherence for multiple streams at once.
    """
    ranked = sorted(
        G.nodes(data=True),
        key=lambda item: G.in_degree(item[0]),
        reverse=True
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


# ── Main pipeline entry point ──────────────────────────────────────────────────

def analyse(
    state,
    tier1_ids:      list[str],
    tier2_ids:      Optional[list[str]] = None,
    anchor_top_n:   int = 5,
) -> GraphResult:
    """
    Full dependency graph analysis.

    Seed set for must-include = tier1_ids + all task IDs from tier2_ids.
    This ensures tasks (which have entity REQUIRES edges) always trigger
    dependency promotion even when they score in Tier 2.

    Parameters
    ──────────
    state         — MemoryState object
    tier1_ids     — memory_ids of Tier 1 items (score >= 0.7)
    tier2_ids     — memory_ids of Tier 2 items (score >= 0.4); tasks are
                    added to the seed set automatically
    anchor_top_n  — how many semantic anchors to return

    Returns
    ───────
    GraphResult with graph, must_include, anchors, edge_summary, promoted_nodes
    """
    G = build_graph(state)

    # Build seed: Tier 1 + Tier 2 tasks
    seed = list(tier1_ids)

    if tier2_ids:
        for nid in tier2_ids:
            if nid in G and G.nodes[nid].get("type") == "task":
                if nid not in seed:
                    seed.append(nid)
                    logger.info(
                        "Added Tier 2 task to seed: %s",
                        G.nodes[nid].get("label", nid)[:50]
                    )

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


# ── Export for PCP transport layer ────────────────────────────────────────────

def export_json(result: GraphResult) -> dict:
    """
    Serialise the graph into a JSON-safe dict.

    The Portable Context Package carries a compact edge list —
    not the full NetworkX object (which is not JSON-serialisable).

    Usage
    ─────
    graph_dict  = export_json(result)
    json_string = json.dumps(graph_dict)   # pass to visualiser or PCP
    """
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
                "reason": data.get("reason", ""),
            }
            for src, tgt, data in G.edges(data=True)
        ],
        "must_include":   list(result.must_include),
        "anchors":        result.anchors,
        "promoted_nodes": result.promoted_nodes,
        "edge_summary":   result.edge_summary,
    }


# ── Pretty printer ─────────────────────────────────────────────────────────────

def print_graph_report(result: GraphResult):
    """Terminal output that mirrors the salience scorer style."""
    G = result.graph

    print("\n===== DEPENDENCY GRAPH =====")
    print(f"Nodes : {G.number_of_nodes()}")
    print(
        f"Edges : {G.number_of_edges()}  "
        f"(requires={result.edge_summary.get('requires', 0)}, "
        f"supports={result.edge_summary.get('supports', 0)}, "
        f"contradicts={result.edge_summary.get('contradicts', 0)})"
    )

    print("\n--- Semantic anchors (high in-degree) ---")
    if result.anchors:
        for a in result.anchors:
            print(
                f"  [{a['type']:<12}]  "
                f"in-degree={a['in_degree']}  "
                f"{a['label'][:50]}"
            )
    else:
        print("  (none — graph may be too sparse)")

    print(f"\n--- Must-include set ---")
    print(f"  {len(result.must_include)} items locked for packer")

    if result.promoted_nodes:
        print(f"\n--- Promoted nodes ({len(result.promoted_nodes)}) ---")
        for nid in result.promoted_nodes:
            label = G.nodes[nid].get("label", nid)[:50]
            ntype = G.nodes[nid].get("type",  "?")
            print(f"  [{ntype:<12}]  {label}")
    else:
        print("\n--- Promoted nodes ---")
        print("  (none — all dependencies already in seed set)")

    print("============================\n")