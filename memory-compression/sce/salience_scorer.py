from dataclasses import dataclass, field
from typing import List
from collections import defaultdict

from schemas.memory_schema import MemoryState


# ── Type weights ───────────────────────────────────────────────────────────────

TYPE_WEIGHTS = {
    # Stream 2 — tasks
    "task_blocked":        1.00,
    "task_in_progress":    0.85,
    "task_planned":        0.65,
    "task_completed":      0.25,

    # Stream 2 — goals
    "goal":                0.70,

    # Stream 4 — reasoning
    "reasoning_chain":     0.80,

    # Stream 3 — entities by type
    "entity_project":      0.60,
    "entity_concept":      0.55,
    "entity_technology":   0.65,
    "entity_person":       0.55,
    "entity_organization": 0.45,
    "entity_location":     0.20,
    "entity_unknown":      0.35,

    # Stream 3 — facts by type
    "fact_technical":      0.40,
    "fact_project":        0.30,
    "fact_personal":       0.25,
    "fact_general":        0.20,

    # Stream 1 — preferences and identity
    "preference":          0.30,    # non-zero floor
    "identity":            0.25,
}

# Fixed ceiling — prevents max(scores) collapsing the spread
FIXED_CEILING = 1.2


@dataclass
class ScoredItem:
    memory_id:          str
    stream:             str
    item_type:          str
    value:              str
    type_weight:        float
    confidence:         float
    cross_stream_count: int
    salience_score:     float
    raw_item:           object = field(repr=False)


class SalienceScorer:
    """
    Scores every item in a MemoryState by salience.

    Formula:
        raw   = (type_weight * confidence) + (cross_stream_count * 0.2)
        score = min(raw / FIXED_CEILING, 1.0)

    Fixed ceiling normalisation keeps scores stable across conversations
    instead of collapsing to the max of the current batch.
    """

    def score(self, memory: MemoryState) -> List[ScoredItem]:
        raw_items    = self._collect(memory)
        cross_stream = self._compute_cross_stream(raw_items)

        for item in raw_items:
            key                     = self._normalize(item.value)
            csc                     = cross_stream.get(key, 0)
            item.cross_stream_count = csc
            raw                     = (item.type_weight * item.confidence) + (csc * 0.2)
            item.salience_score     = round(min(raw / FIXED_CEILING, 1.0), 4)

        raw_items.sort(key=lambda x: x.salience_score, reverse=True)
        return raw_items

    def get_tier(self, score: float) -> int:
        """
        Tier 1 — must have     (score >= 0.7)
        Tier 2 — nice to have  (score >= 0.4)
        Tier 3 — droppable     (score <  0.4)
        """
        if score >= 0.7:
            return 1
        elif score >= 0.4:
            return 2
        else:
            return 3

    # ── Collection ─────────────────────────────────────────────────────────────

    def _collect(self, memory: MemoryState) -> List[ScoredItem]:
        items = []

        # Stream 1 — identity
        for item in memory.identities:
            items.append(self._make(
                memory_id=item.memory_id,          # fixed: was item.evidence
                stream="stream1",
                item_type="identity",
                value=item.value,
                confidence=0.9,
                raw_item=item
            ))

        # Stream 1 — preferences
        for item in memory.preferences:
            items.append(self._make(
                memory_id=item.memory_id,
                stream="stream1",
                item_type="preference",
                value=item.value,
                confidence=item.confidence,
                raw_item=item
            ))

        # Stream 2 — tasks
        for item in memory.tasks:
            item_type = f"task_{item.status.replace('-', '_')}"
            if item_type not in TYPE_WEIGHTS:
                item_type = "task_planned"
            items.append(self._make(
                memory_id=item.memory_id,
                stream="stream2",
                item_type=item_type,
                value=item.task,
                confidence=item.confidence,
                raw_item=item
            ))

        # Stream 2 — goals
        for item in memory.goals:
            items.append(self._make(
                memory_id=item.memory_id,
                stream="stream2",
                item_type="goal",
                value=item.value,
                confidence=item.confidence,
                raw_item=item
            ))

        # Stream 3 — entities
        for item in memory.entities:
            item_type = f"entity_{item.entity_type.lower()}"
            if item_type not in TYPE_WEIGHTS:
                item_type = "entity_unknown"
            items.append(self._make(
                memory_id=item.memory_id,
                stream="stream3",
                item_type=item_type,
                value=item.name,
                confidence=item.confidence,
                raw_item=item
            ))

        # Stream 3 — facts
        for item in memory.facts:
            item_type = f"fact_{item.fact_type.lower()}"
            if item_type not in TYPE_WEIGHTS:
                item_type = "fact_general"
            items.append(self._make(
                memory_id=item.memory_id,
                stream="stream3",
                item_type=item_type,
                value=item.value,
                confidence=item.confidence,
                raw_item=item
            ))

        # Stream 4 — reasoning chains
        for item in memory.reasoning_chains:
            items.append(self._make(
                memory_id=item.memory_id,
                stream="stream4",
                item_type="reasoning_chain",
                value=item.conclusion,
                confidence=item.confidence,
                raw_item=item
            ))

        return items

    # ── Cross-stream reference count ───────────────────────────────────────────

    def _compute_cross_stream(self, items: List[ScoredItem]) -> dict:
        value_to_streams = defaultdict(set)

        for item in items:
            key = self._normalize(item.value)
            value_to_streams[key].add(item.stream)

        all_keys = list(value_to_streams.keys())
        for item in items:
            item_key = self._normalize(item.value)
            for other_key in all_keys:
                if other_key != item_key and (
                    other_key in item_key or item_key in other_key
                ):
                    value_to_streams[item_key].update(
                        value_to_streams[other_key]
                    )

        return {k: len(v) for k, v in value_to_streams.items()}

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _normalize(self, value: str) -> str:
        return value.lower().strip()

    def _make(
        self,
        memory_id:  str,
        stream:     str,
        item_type:  str,
        value:      str,
        confidence: float,
        raw_item:   object
    ) -> ScoredItem:
        return ScoredItem(
            memory_id=memory_id,
            stream=stream,
            item_type=item_type,
            value=value,
            type_weight=TYPE_WEIGHTS.get(item_type, 0.35),
            confidence=confidence,
            cross_stream_count=0,
            salience_score=0.0,
            raw_item=raw_item
        )