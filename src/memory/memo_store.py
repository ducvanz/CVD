"""
MemoStore — MemoChat-inspired structured memo creation and persistence.

Memo structure (Table I from report):
  - id: unique identifier
  - topic: main keyword(s) for retrieval
  - summary: concise text summary
  - dialogue: raw conversation excerpt
  - session_id: conversation session
  - turn_range: [start_turn, end_turn]
  - created_at: timestamp
"""
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path

from src.utils.llm_client import call_llm

logger = logging.getLogger(__name__)

MEMO_CREATION_PROMPT = """You are a conversation memory assistant. Summarize the following conversation segment into a structured memo.

Conversation to summarize:
{history}

Create a structured memo with EXACTLY this JSON format (no other text):
{{
  "topic": "2-5 keyword phrase describing the main topic",
  "summary": "2-4 sentence summary capturing key facts, decisions, and context. Be specific.",
  "key_entities": ["person1", "place1", "concept1"],
  "key_facts": ["fact1", "fact2", "fact3"]
}}

Rules:
- topic: short, searchable keyword phrase (e.g., "quantum physics explanation", "Paris travel plans")
- summary: preserve specific names, dates, numbers — avoid vague language
- key_entities: named entities mentioned (people, places, organizations, concepts)
- key_facts: 2-5 concrete facts stated in the conversation
"""


class MemoStore:
    """
    Manages creation, storage, and retrieval of structured conversation memos.
    Implements M (Memos Database) from the report.
    """

    def __init__(self, config):
        self.config = config
        self._memos: list[dict] = []
        self._db_path = Path(config.memo_db_path)

        # Load existing memos if available
        self._load_from_disk()

    def create_memo(self, history_text: str, session_id: str) -> dict:
        """
        Summarize history_text into a structured memo via LLM.
        mk = Summarize(H_short_t)
        """
        prompt = MEMO_CREATION_PROMPT.format(history=history_text)

        try:
            response = call_llm(
                prompt=prompt,
                model=self.config.llm_model,
                max_tokens=512,
                temperature=0.0,
            )
            memo_data = self._parse_memo_response(response)
        except Exception as e:
            logger.warning(f"Memo LLM creation failed, using fallback: {e}")
            memo_data = self._fallback_create_memo(history_text)

        memo = {
            "id": str(uuid.uuid4())[:8],
            "session_id": session_id,
            "topic": memo_data.get("topic", "general"),
            "summary": memo_data.get("summary", history_text[:300]),
            "key_entities": memo_data.get("key_entities", []),
            "key_facts": memo_data.get("key_facts", []),
            "dialogue": history_text[-800:],  # Keep last 800 chars of raw dialogue
            "created_at": time.time(),
        }

        self._memos.append(memo)
        self._save_to_disk()
        logger.debug(f"Memo stored: id={memo['id']}, topic='{memo['topic']}'")
        return memo

    def get_all(self) -> list[dict]:
        return list(self._memos)

    def size(self) -> int:
        return len(self._memos)

    def clear(self):
        self._memos = []

    def get_by_id(self, memo_id: str) -> dict | None:
        for m in self._memos:
            if m["id"] == memo_id:
                return m
        return None

    def _parse_memo_response(self, response: str) -> dict:
        """Parse JSON memo from LLM response."""
        response = re.sub(r'```(?:json)?\s*', '', response).strip().rstrip('`')
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                return json.loads(match.group())
            raise ValueError("Could not parse memo JSON")

    def _fallback_create_memo(self, history_text: str) -> dict:
        """Create a basic memo without LLM when API fails."""
        words = history_text.split()
        topic = " ".join(words[:5]) if words else "conversation"
        summary = history_text[:200].replace("\n", " ")
        return {
            "topic": topic,
            "summary": summary,
            "key_entities": [],
            "key_facts": [],
        }

    def _save_to_disk(self):
        """Persist memos to JSON file."""
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._db_path, "w", encoding="utf-8") as f:
                json.dump(self._memos, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save memos to disk: {e}")

    def _load_from_disk(self):
        """Load existing memos from disk."""
        if self._db_path.exists():
            try:
                with open(self._db_path, "r", encoding="utf-8") as f:
                    self._memos = json.load(f)
                logger.debug(f"Loaded {len(self._memos)} memos from {self._db_path}")
            except Exception as e:
                logger.warning(f"Failed to load memos from disk: {e}")
                self._memos = []
