"""
Boundary Detector — HingeMem-inspired event boundary detection.

Detects event shifts via:
  - Semantic similarity drop between consecutive turns
  - Entity set mismatch
  - Token overflow fallback
"""
import logging
import re
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.memory.short_term import ShortTermMemory
    from src.pipeline.compression_pipeline import PipelineConfig

logger = logging.getLogger(__name__)


class BoundaryType(Enum):
    CONTINUE = "continue"
    HARD_SHIFT = "hard_shift"
    SOFT_SHIFT = "soft_shift"
    TOKEN_OVERFLOW = "token_overflow"


class BoundaryDetector:
    """
    Detects event boundaries in conversation using rule-based heuristics.

    Event state E_t = {e_person, e_time, e_location, e_topic}
    A boundary fires when ΔE ≠ 0 (state shift detected).
    """

    def __init__(self, config):
        self.config = config
        self._prev_entities: set = set()
        self._prev_turn_text: str = ""

    def detect(self, current_query: str, short_term_memory) -> BoundaryType:
        """
        Detect boundary type for the current query.

        Returns BoundaryType based on:
        - Token overflow  → TOKEN_OVERFLOW
        - High entity mismatch + low semantic sim → HARD_SHIFT
        - Moderate signals → SOFT_SHIFT
        - Otherwise → CONTINUE
        """
        # Token overflow always triggers
        if short_term_memory.is_over_limit():
            return BoundaryType.TOKEN_OVERFLOW

        history = short_term_memory.get_text()
        if not history.strip():
            self._prev_turn_text = current_query
            return BoundaryType.CONTINUE

        # Rule-based heuristics (lightweight, no LLM call)
        entity_shift = self._entity_mismatch_score(current_query, history)
        semantic_shift = self._semantic_shift_score(current_query, self._prev_turn_text)

        logger.debug(f"Boundary scores — entity_shift={entity_shift:.2f}, semantic_shift={semantic_shift:.2f}")

        self._prev_turn_text = current_query

        if entity_shift > self.config.entity_mismatch_threshold and semantic_shift > (1 - self.config.semantic_similarity_threshold):
            return BoundaryType.HARD_SHIFT
        elif entity_shift > 0.3 or semantic_shift > 0.3:
            return BoundaryType.SOFT_SHIFT
        else:
            return BoundaryType.CONTINUE

    # ── Heuristic helpers ────────────────────────────────────────────────────

    def _entity_mismatch_score(self, query: str, history: str) -> float:
        """
        Simple entity mismatch: ratio of new entities in query not in history.
        Uses naive NP-like token extraction (proper nouns, capitalized words).
        """
        query_entities = self._extract_keywords(query)
        history_entities = self._extract_keywords(history)

        if not query_entities:
            return 0.0

        overlap = query_entities & history_entities
        mismatch = len(query_entities - overlap) / len(query_entities)
        return mismatch

    def _semantic_shift_score(self, query: str, prev_text: str) -> float:
        """
        Lightweight Jaccard-based semantic distance between current query
        and the previous turn. Range [0, 1]: 0 = identical, 1 = disjoint.
        """
        if not prev_text:
            return 0.0

        a = set(self._tokenize(query))
        b = set(self._tokenize(prev_text))
        if not a and not b:
            return 0.0
        union = a | b
        intersection = a & b
        jaccard_sim = len(intersection) / len(union)
        return 1.0 - jaccard_sim  # Convert similarity → distance

    @staticmethod
    def _extract_keywords(text: str) -> set:
        """Extract potential named entities: capitalized words, numbers, dates."""
        tokens = re.findall(r'\b[A-Z][a-z]+\b|\b\d{4}\b|\b[A-Z]{2,}\b', text)
        return set(tokens)

    @staticmethod
    def _tokenize(text: str) -> list:
        """Simple whitespace + lowercase tokenizer."""
        return re.findall(r'\b\w+\b', text.lower())
