from utils.llm_client import generate_json


class PreferenceExtractor:

    def __init__(self):
        with open("prompts/preference_prompt.txt", "r", encoding="utf-8") as f:
            self.prompt_template = f.read()

    def extract(self, conversation: str) -> dict:
        prompt = self.prompt_template.replace("__CONVERSATION__", conversation)
        return generate_json(prompt)