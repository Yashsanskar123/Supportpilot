"""Context-window strategy for conversation history.

The LLM never receives the whole conversation. We keep:
  * the most recent ``max_messages`` messages, dropping the oldest until they fit ``max_tokens``;
  * if older messages were dropped, the customer's first message (truncated) as an "earlier topic"
    anchor so the original problem is not lost.
Token counts use the same lightweight estimate as chunking (not the model's tokenizer).
"""

from __future__ import annotations

from app.rag.chunking import count_tokens

FIRST_MESSAGE_CHARS = 300


def trim_history(
    history: list[dict[str, str]], max_messages: int = 8, max_tokens: int = 1200
) -> list[dict[str, str]]:
    if not history:
        return []
    recent = history[-max_messages:]
    while len(recent) > 1 and sum(count_tokens(m["content"]) for m in recent) > max_tokens:
        recent = recent[1:]
    dropped = len(history) - len(recent)
    if dropped > 0:
        first_user = next((m for m in history if m["role"] == "user"), None)
        if first_user is not None and first_user not in recent:
            anchor = {"role": "user", "content": "[Earlier topic] " + first_user["content"][:FIRST_MESSAGE_CHARS]}
            return [anchor] + recent
    return recent
