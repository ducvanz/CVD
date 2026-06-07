"""
Short-Term Memory — maintains the active chat buffer H_short_t.
Token-limited sliding window of recent conversation turns.
"""
import logging

logger = logging.getLogger(__name__)

# Rough token estimate: 1 token ≈ 4 characters
CHARS_PER_TOKEN = 4


class ShortTermMemory:
    """
    Short-term (in-session) memory buffer.
    Stores raw conversation turns within the token limit τ_token.
    """

    def __init__(self, token_limit: int = 2000):
        self.token_limit = token_limit
        self._turns: list[dict] = []  # List of {role, content}

    def add_turn(self, role: str, content: str):
        """Add a turn to the short-term memory."""
        self._turns.append({"role": role, "content": content})

    def is_over_limit(self) -> bool:
        """Check if current history exceeds token limit."""
        return self.num_tokens() > self.token_limit

    def get_text(self) -> str:
        """Return full history as formatted text."""
        lines = []
        for t in self._turns:
            role = t["role"].capitalize()
            lines.append(f"{role}: {t['content']}")
        return "\n".join(lines)

    def get_recent_turns(self, n: int = 5) -> list[dict]:
        """Return the N most recent turns."""
        return self._turns[-n:] if len(self._turns) > n else list(self._turns)

    def num_turns(self) -> int:
        return len(self._turns)

    def num_tokens(self) -> int:
        """Estimate token count from character length."""
        total_chars = sum(len(t["content"]) for t in self._turns)
        return total_chars // CHARS_PER_TOKEN

    def clear(self):
        """Clear memory (called after memo creation)."""
        self._turns = []

    def __len__(self):
        return len(self._turns)
