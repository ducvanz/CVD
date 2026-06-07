"""
Query Rewriter — Step 4 of Compression-Centric Pipeline.
q*_t = f_theta(u_t, H_short_t, M*_t)

Rewrites the raw user query into a standalone, self-contained query
by injecting context from short-term history and retrieved memos.
"""
import logging

from src.utils.llm_client import call_llm

logger = logging.getLogger(__name__)

REWRITE_PROMPT = """You are a query reformulation assistant for a multi-turn conversational RAG system.

Your task is to rewrite the user's current query into a COMPLETE, STANDALONE query that:
1. Resolves all pronouns and co-references (e.g., "he", "it", "that", "there" → actual names/entities)
2. Includes all necessary context from conversation history
3. Is self-contained — can be understood WITHOUT reading the full conversation
4. Preserves the original intent and all specifics of the question
5. Does NOT add new information or change the meaning

## Recent Conversation History (short-term memory):
{short_term_history}

## Relevant Long-term Memory (retrieved memos):
{retrieved_memos}

## Current User Query:
{query}

## Instructions:
- If the query is already self-contained and unambiguous, return it as-is.
- If pronouns or omitted subjects exist, resolve them using the history/memos.
- Output ONLY the rewritten query — no explanation, no prefix, no quotes.

Rewritten Query:"""


class QueryRewriter:
    """
    Rewrites ambiguous multi-turn queries into standalone queries.
    Implements f_theta(u_t, H_short_t, M*_t) → q*_t
    """

    def __init__(self, config):
        self.config = config

    def rewrite(
        self,
        original_query: str,
        short_term_history: list[dict],
        retrieved_memos: list[dict],
    ) -> str:
        """
        Rewrite the query using short-term history and retrieved memos.

        Args:
            original_query: Raw user query u_t
            short_term_history: List of recent {role, content} turns
            retrieved_memos: List of retrieved memo dicts from vector store

        Returns:
            Rewritten standalone query q*_t
        """
        history_text = self._format_history(short_term_history)
        memos_text = self._format_memos(retrieved_memos)

        # If no context available, return as-is
        if not history_text and not memos_text:
            logger.debug("No context available, returning original query.")
            return original_query

        prompt = REWRITE_PROMPT.format(
            short_term_history=history_text or "(empty)",
            retrieved_memos=memos_text or "(no relevant memos found)",
            query=original_query,
        )

        try:
            rewritten = call_llm(
                prompt=prompt,
                model=self.config.llm_model,
                max_tokens=512,
                temperature=0.0,
            )
            rewritten = rewritten.strip().strip('"\'')
            if not rewritten:
                return original_query
            return rewritten
        except Exception as e:
            logger.warning(f"Query rewrite failed, returning original: {e}")
            return original_query

    def _format_history(self, turns: list[dict]) -> str:
        if not turns:
            return ""
        lines = []
        for t in turns:
            role = t.get("role", "user").capitalize()
            content = t.get("content", "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def _format_memos(self, memos: list[dict]) -> str:
        if not memos:
            return ""
        lines = []
        for i, memo in enumerate(memos, 1):
            topic = memo.get("topic", "Unknown topic")
            summary = memo.get("summary", "")
            lines.append(f"[Memo {i} — {topic}]: {summary}")
        return "\n".join(lines)
