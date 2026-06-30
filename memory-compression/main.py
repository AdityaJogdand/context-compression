import json
import logging
import traceback

logging.basicConfig(level=logging.WARNING)


def main():
    demo_mode = False
    try:
        from pipeline.extraction_pipeline import ExtractionPipeline
        from pipeline.aggregator import MemoryAggregator
        from sce.salience_scorer import SalienceScorer
        from sce.dependency_graph import analyse, print_graph_report, export_json
        from utils.visualize_dependency_graph import visualize_dependency_graph
    except Exception as exc:
        print("Warning: full pipeline imports failed:", exc)
        traceback.print_exc()
        demo_mode = True

    if demo_mode:
        return

    # ──────────────────────────────────────────────────────────────────────────
    # Load conversation
    # ──────────────────────────────────────────────────────────────────────────

    with open(
        "data/sample_conversations/conversation_1.txt",
        "r",
        encoding="utf-8"
    ) as f:
        conversation = f.read()

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 1 — Extraction
    # ──────────────────────────────────────────────────────────────────────────

    pipeline   = ExtractionPipeline()
    aggregator = MemoryAggregator()

    raw    = pipeline.run(conversation)
    memory = aggregator.aggregate(raw)

    print("\n===== MEMORY STATE =====")
    print(memory.model_dump_json(indent=2))
    print("========================\n")

    with open("data/outputs/memory_state.json", "w", encoding="utf-8") as f:
        f.write(memory.model_dump_json(indent=2))

    print("Saved → data/outputs/memory_state.json")

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 2a — Salience Scoring
    # ──────────────────────────────────────────────────────────────────────────

    scorer = SalienceScorer()
    scored = scorer.score(memory)

    print("\n===== SALIENCE SCORES =====")
    print(f"{'Tier':<5} {'Score':<8} {'Type':<24} {'Value'}")
    print("-" * 75)

    for item in scored:
        tier = scorer.get_tier(item.salience_score)
        print(
            f"T{tier:<4}"
            f"{item.salience_score:<8.4f}"
            f"[{item.item_type:<22}] "
            f"{item.value[:55]}"
        )

    print("===========================\n")

    tier1_items = [i for i in scored if scorer.get_tier(i.salience_score) == 1]
    tier2_items = [i for i in scored if scorer.get_tier(i.salience_score) == 2]
    tier3_items = [i for i in scored if scorer.get_tier(i.salience_score) == 3]

    print(f"Tier 1 (must-have):    {len(tier1_items)} items")
    print(f"Tier 2 (nice-to-have): {len(tier2_items)} items")
    print(f"Tier 3 (droppable):    {len(tier3_items)} items")
    print(f"Total:                 {len(scored)} items\n")

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 2b — Dependency Graph
    # ──────────────────────────────────────────────────────────────────────────

    tier1_ids = [i.memory_id for i in tier1_items]
    tier2_ids = [i.memory_id for i in tier2_items]

    # Pass tier2_ids so task nodes from Tier 2 are added to the seed set.
    # This ensures entity REQUIRES edges from tasks trigger promotion.
    graph_result = analyse(
        state     = memory,
        tier1_ids = tier1_ids,
        tier2_ids = tier2_ids,
    )

    print_graph_report(graph_result)

    print("===== GRAPH SUMMARY =====")
    print(f"Nodes:         {graph_result.graph.number_of_nodes()}")
    print(f"Edges:         {graph_result.graph.number_of_edges()}")
    print(f"Must-include:  {len(graph_result.must_include)}")
    print(f"Promoted:      {len(graph_result.promoted_nodes)}")
    print(f"Anchors:       {len(graph_result.anchors)}")
    print("=========================\n")

    # Save graph JSON for downstream stages (packer, visualiser)
    graph_data = export_json(graph_result)

    with open("data/outputs/dependency_graph.json", "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=2)

    print("Saved → data/outputs/dependency_graph.json")

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 2c — Visualisation
    # ──────────────────────────────────────────────────────────────────────────

    try:
        # Pass the NetworkX DiGraph object — visualiser needs the graph directly
        out_path = visualize_dependency_graph(graph_result.graph)
        print(f"Saved interactive visualisation → {out_path}")
    except Exception as exc:
        print(f"Failed to generate visualisation: {exc}")


if __name__ == "__main__":
    main()