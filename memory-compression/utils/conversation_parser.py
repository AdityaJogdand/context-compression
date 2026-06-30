from typing import List, Dict


def parse_turns(conversation: str) -> List[Dict[str, str]]:
    """
    Parse a tagged conversation into a list of turns.
    Each turn: {"role": "user" | "assistant", "content": "..."}
    """
    turns = []
    current_role = None
    current_lines = []

    for line in conversation.splitlines():
        line = line.strip()
        if not line:
            continue

        if line.startswith("[USER]:"):
            if current_role and current_lines:
                turns.append({
                    "role": current_role,
                    "content": " ".join(current_lines).strip()
                })
            current_role = "user"
            current_lines = [line[len("[USER]:"):].strip()]

        elif line.startswith("[ASSISTANT]:"):
            if current_role and current_lines:
                turns.append({
                    "role": current_role,
                    "content": " ".join(current_lines).strip()
                })
            current_role = "assistant"
            current_lines = [line[len("[ASSISTANT]:"):].strip()]

        else:
            current_lines.append(line)

    if current_role and current_lines:
        turns.append({
            "role": current_role,
            "content": " ".join(current_lines).strip()
        })

    return turns


def get_user_turns(conversation: str) -> str:
    """Return only user turns as plain text."""
    turns = parse_turns(conversation)
    return "\n".join(t["content"] for t in turns if t["role"] == "user")


def get_assistant_turns(conversation: str) -> str:
    """Return only assistant turns as plain text."""
    turns = parse_turns(conversation)
    return "\n".join(t["content"] for t in turns if t["role"] == "assistant")


def get_full_conversation(conversation: str) -> str:
    """Return full conversation with role tags preserved."""
    return conversation