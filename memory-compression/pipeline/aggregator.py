import logging

from schemas.memory_schema import (
    MemoryState, Preference, Task, Goal,
    Entity, Fact, ReasoningChain
)
from schemas.identity import Identity

logging.basicConfig(level=logging.WARNING)


class MemoryAggregator:

    def aggregate(self, extraction_result: dict) -> MemoryState:

        memory = MemoryState()

        # ── Stream 1: Identity ─────────────────────────────────────────────────

        for item in self._get_list(extraction_result, "identity", "identity"):
            memory.identities.append(Identity(
                value=item.get("value", ""),
                identity_type=item.get("identity_type", ""),
                evidence=item.get("evidence", "")
            ))

        # ── Stream 1: Preferences ──────────────────────────────────────────────

        seen_preferences = set()
        for item in self._get_list(extraction_result, "preferences", "preferences"):
            value = item.get("value", "").strip()
            if not value or value.lower() in seen_preferences:
                continue
            seen_preferences.add(value.lower())
            memory.preferences.append(Preference(
                value=value,
                category=item.get("category", "general"),
                confidence=0.9,
                source=item.get("evidence")
            ))

        # ── Stream 2: Tasks ────────────────────────────────────────────────────

        seen_tasks = set()
        for item in self._get_list(extraction_result, "tasks", "tasks"):
            task = item.get("task", "").strip()
            if not task or task.lower() in seen_tasks:
                continue
            seen_tasks.add(task.lower())
            evidence = self._coerce_str(item.get("evidence", ""))
            memory.tasks.append(Task(
                task_id=item.get("id", "T0"),
                task=task,
                status=item.get("status", "in-progress"),
                subtasks_done=item.get("subtasks_done", []),
                next_step=item.get("next"),
                confidence=0.85,
                source=evidence
            ))

        # ── Stream 2: Goals ────────────────────────────────────────────────────

        seen_goals = set()
        preference_values = {p.value.lower() for p in memory.preferences}
        task_values       = {t.task.lower() for t in memory.tasks}

        for item in self._get_list(extraction_result, "goals", "goals"):
            value = item.get("value", "").strip()
            if not value or value.lower() in seen_goals:
                continue
            if any(pv in value.lower() for pv in preference_values):
                continue
            if any(tv in value.lower() for tv in task_values):
                continue
            seen_goals.add(value.lower())
            memory.goals.append(Goal(
                value=value,
                status="active",
                confidence=0.85,
                source=item.get("evidence")
            ))

        # ── Stream 3: Entities ─────────────────────────────────────────────────

        seen_entities = set()
        for item in self._get_list(extraction_result, "entities", "entities"):
            name = item.get("name", "").strip()
            if not name or name.lower() in seen_entities:
                continue
            seen_entities.add(name.lower())
            memory.entities.append(Entity(
                name=name,
                entity_type=item.get("entity_type", "unknown"),
                confidence=0.9,
                source=item.get("evidence")
            ))

        # ── Stream 3: Facts ────────────────────────────────────────────────────

        identity_values    = {i.value.lower() for i in memory.identities}
        preference_evidence = {p.source.lower() for p in memory.preferences if p.source}

        for item in self._get_list(extraction_result, "facts", "facts"):
            value = item.get("value", "").strip()
            if not value:
                continue
            subject = item.get("subject", "").lower()
            if subject in identity_values:
                continue
            if item.get("evidence", "").lower() in preference_evidence:
                continue
            memory.facts.append(Fact(
                value=value,
                fact_type=item.get("fact_type", "general"),
                subject=item.get("subject"),
                confidence=0.8,
                source=item.get("evidence")
            ))

        # ── Stream 4: Reasoning chains ─────────────────────────────────────────

        seen_conclusions = set()
        for item in self._get_list(extraction_result, "reasoning", "reasoning_chains"):
            conclusion = item.get("conclusion", "").strip()
            if not conclusion or conclusion.lower() in seen_conclusions:
                continue

            # Fix — steps must be a list of strings
            steps = item.get("steps", [])
            if isinstance(steps, str):
                steps = [steps]
            steps = [s for s in steps if isinstance(s, str)]

            if len(steps) < 2:
                logging.warning(
                    "Dropped reasoning chain (< 2 steps): %s", conclusion
                )
                continue

            seen_conclusions.add(conclusion.lower())
            evidence = self._coerce_str(item.get("evidence", ""))

            try:
                memory.reasoning_chains.append(ReasoningChain(
                    conclusion=conclusion,
                    reasoning_type=item.get("reasoning_type", "inferential"),
                    steps=steps,
                    confidence=0.8,
                    source=evidence
                ))
            except Exception as e:
                logging.warning(
                    "Dropped reasoning chain: %s | reason: %s", conclusion, e
                )

        return memory

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _get_list(self, result: dict, top_key: str, inner_key: str) -> list:
        top = result.get(top_key, {})
        if isinstance(top, dict):
            return top.get(inner_key, [])
        return []

    def _coerce_str(self, value) -> str:
        if isinstance(value, list):
            return " ".join(value)
        return str(value) if value else ""