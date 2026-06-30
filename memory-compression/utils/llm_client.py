import json
import re
from ollama import chat


def generate_json(prompt: str) -> dict:
    """
    Call local Ollama model and return parsed JSON.
    Handles pure JSON, markdown-wrapped JSON, and JSON embedded in text.
    """

    response = chat(
        model="llama3.2",
        format="json",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    text = response["message"]["content"].strip()

    print("\n===== MODEL OUTPUT =====")
    print(text)
    print("========================\n")

    # Attempt direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: extract first JSON object from text
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise ValueError(
        f"Model did not return valid JSON.\nRaw output:\n{text}"
    )