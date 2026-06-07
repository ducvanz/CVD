"""
Entity Extractor — extracts semantic anchors (E_t) from current query + short-term history.
E_t = Extract(u_t, H_short_t)
"""
import json
import logging
import re
from typing import Optional

from src.utils.llm_client import call_llm

logger = logging.getLogger(__name__)

ENTITY_EXTRACTION_PROMPT = """You are an entity extraction assistant for a conversational RAG system.

Given the current user query and recent conversation history, extract the KEY ENTITIES that should be used as semantic anchors for memory retrieval.

Entities to extract:
- Person names (people, characters)
- Location names (places, cities, countries)
- Time references (dates, periods, "yesterday", "last week")
- Topic keywords (main subjects being discussed)
- Object/concept names (specific things being referred to)

Return ONLY a JSON object in this exact format:
{{
  "persons": ["name1", "name2"],
  "locations": ["place1"],
  "times": ["time_ref1"],
  "topics": ["topic1", "topic2"],
  "objects": ["thing1"]
}}

Current Query: {query}

Recent History (last 5 turns):
{history}
"""


class EntityExtractor:
    """
    Extracts named entities and topic keywords from current query + context.
    These entities serve as semantic anchors (E_t) for memory retrieval.
    """

    def __init__(self, config):
        self.config = config

    def extract(self, query: str, short_term_history: str) -> list[str]:
        """
        Extract entities from query + history.
        Returns flat list of entity strings for vector search.
        """
        prompt = ENTITY_EXTRACTION_PROMPT.format(
            query=query,
            history=short_term_history or "(no history yet)",
        )

        try:
            response = call_llm(
                prompt=prompt,
                model=self.config.llm_model,
                max_tokens=256,
                temperature=0.0,
            )
            entities_dict = self._parse_response(response)
            return self._flatten_entities(entities_dict)
        except Exception as e:
            logger.warning(f"Entity extraction failed, using fallback: {e}")
            return self._fallback_extract(query)

    def _parse_response(self, response: str) -> dict:
        """Parse JSON response from LLM."""
        # Strip markdown code blocks if present
        response = re.sub(r'```(?:json)?\s*', '', response).strip().rstrip('`')
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON object from response
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                return json.loads(match.group())
            return {}

    def _flatten_entities(self, entities_dict: dict) -> list[str]:
        """Flatten entity dict into a list of strings."""
        flat = []
        for category in ["persons", "locations", "times", "topics", "objects"]:
            items = entities_dict.get(category, [])
            if isinstance(items, list):
                flat.extend([str(e).strip() for e in items if e])
        return list(set(flat))  # Deduplicate

    def _fallback_extract(self, query: str) -> list[str]:
        """Simple regex-based fallback when LLM fails."""
        # Extract capitalized words and quoted strings
        capitalized = re.findall(r'\b[A-Z][a-z]{2,}\b', query)
        quoted = re.findall(r'"([^"]+)"', query)
        words = [w for w in query.lower().split() if len(w) > 4][:5]
        return list(set(capitalized + quoted + words))
