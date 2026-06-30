from extractors.preference_extractor import PreferenceExtractor
from extractors.identity_extractor import IdentityExtractor
from extractors.task_extractor import TaskExtractor
from extractors.goal_extractor import GoalExtractor
from extractors.entity_extractor import EntityExtractor
from extractors.fact_extractor import FactExtractor
from extractors.reasoning_extractor import ReasoningExtractor
from utils.conversation_parser import (
    get_user_turns,
    get_assistant_turns,
    get_full_conversation
)


class ExtractionPipeline:

    def __init__(self):
        # Stream 1 — User preferences & persona
        self.preference_extractor = PreferenceExtractor()
        self.identity_extractor = IdentityExtractor()

        # Stream 2 — Active tasks & goals
        self.task_extractor = TaskExtractor()
        self.goal_extractor = GoalExtractor()

        # Stream 3 — Key entities & facts
        self.entity_extractor = EntityExtractor()
        self.fact_extractor = FactExtractor()

        # Stream 4 — Reasoning chains
        self.reasoning_extractor = ReasoningExtractor()

    def run(self, conversation: str) -> dict:

        user_turns      = get_user_turns(conversation)
        assistant_turns = get_assistant_turns(conversation)
        full            = get_full_conversation(conversation)

        return {
            # Stream 1 — user-only (identity and prefs come from user)
            "preferences": self.preference_extractor.extract(user_turns),
            "identity":    self.identity_extractor.extract(user_turns),

            # Stream 2 — user-only (tasks and goals are user intent)
            "tasks":       self.task_extractor.extract(user_turns),
            "goals":       self.goal_extractor.extract(user_turns),

            # Stream 3 — full conversation (entities/facts appear in both)
            "entities":    self.entity_extractor.extract(full),
            "facts":       self.fact_extractor.extract(full),

            # Stream 4 — assistant-only (reasoning lives in assistant turns)
            "reasoning":   self.reasoning_extractor.extract(assistant_turns),
        }