"""
Compression-Centric Pipeline for Multi-turn Conversational RAG
Based on: MemoChat + HingeMem entity-based retrieval
"""
import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from src.memory.memo_store import MemoStore
from src.memory.short_term import ShortTermMemory
from src.pipeline.boundary_detector import BoundaryDetector, BoundaryType
from src.pipeline.entity_extractor import EntityExtractor
from src.pipeline.query_rewriter import QueryRewriter
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for Compression-Centric Pipeline."""
    # Token limits
    short_term_token_limit: int = 2000       # τ_token: max tokens in active chat
    top_k_memos: int = 5                      # K: number of memos to retrieve

    # LLM settings — model ID cho OpenAI-compatible hoặc Groq API
    llm_model: str = "llama-3.3-70b-versatile"
    max_tokens: int = 1024
    temperature: float = 0.0

    # Embedding settings
    embedding_model: str = "text-embedding-3-small"  # OpenAI
    embedding_dim: int = 1536

    # HingeMem boundary thresholds
    semantic_similarity_threshold: float = 0.6
    entity_mismatch_threshold: float = 0.5

    # Paths
    vector_db_path: str = "./data/vector_db"
    memo_db_path: str = "./data/memo_db.json"


@dataclass
class TurnInput:
    """Input for a single conversation turn."""
    turn_id: int
    query: str
    session_id: str = "default"


@dataclass
class TurnOutput:
    """Output for a single conversation turn."""
    turn_id: int
    original_query: str
    rewritten_query: str
    retrieved_memos: list
    entities: list
    memo_created: bool = False
    answer: Optional[str] = None


class CompressionCentricPipeline:
    """
    Compression-Centric Pipeline (Approach 2 from report).

    Flow per turn:
        1. Dual Gating Logic  (HingeMem boundary + token threshold)
           → if triggered: Summarize H_short → Memo → Store in M
        2. Entity Extraction  E_t = Extract(u_t, H_short_t)
        3. Memory Retrieval   M*_t = g_phi(E_t, M)
        4. Query Rewrite      q*_t = f_theta(u_t, H_short_t, M*_t)
    """

    def __init__(self, config: PipelineConfig):
        self.config = config

        # Components
        self.boundary_detector = BoundaryDetector(config)
        self.short_term_memory = ShortTermMemory(config.short_term_token_limit)
        self.memo_store = MemoStore(config)
        self.entity_extractor = EntityExtractor(config)
        self.vector_store = VectorStore(config)
        self.query_rewriter = QueryRewriter(config)

    def process_turn(self, turn_input: TurnInput) -> TurnOutput:
        """Process one conversation turn through the pipeline."""
        logger.debug(f"[Turn {turn_input.turn_id}] Query: {turn_input.query[:80]}...")

        memo_created = False

        # ── Step 1: Dual Gating Logic ─────────────────────────────────────────
        boundary_type = self.boundary_detector.detect(
            current_query=turn_input.query,
            short_term_memory=self.short_term_memory,
        )
        token_overflow = self.short_term_memory.is_over_limit()

        if boundary_type in (BoundaryType.HARD_SHIFT, BoundaryType.TOKEN_OVERFLOW) or token_overflow:
            logger.debug(f"[Turn {turn_input.turn_id}] Triggering memo creation (boundary={boundary_type})")
            self._create_and_store_memo(turn_input.session_id)
            memo_created = True

        # ── Step 2: Entity Extraction ─────────────────────────────────────────
        entities = self.entity_extractor.extract(
            query=turn_input.query,
            short_term_history=self.short_term_memory.get_text(),
        )
        logger.debug(f"[Turn {turn_input.turn_id}] Entities: {entities}")

        # ── Step 3: Memory Retrieval ──────────────────────────────────────────
        retrieved_memos = []
        if self.memo_store.size() > 0:
            retrieved_memos = self.vector_store.search(
                query_entities=entities,
                query_text=turn_input.query,
                top_k=self.config.top_k_memos,
            )
            logger.debug(f"[Turn {turn_input.turn_id}] Retrieved {len(retrieved_memos)} memos")

        # ── Step 4: Query Rewrite ─────────────────────────────────────────────
        rewritten_query = self.query_rewriter.rewrite(
            original_query=turn_input.query,
            short_term_history=self.short_term_memory.get_recent_turns(n=5),
            retrieved_memos=retrieved_memos,
        )
        logger.debug(f"[Turn {turn_input.turn_id}] Rewritten: {rewritten_query[:100]}...")

        # Update short-term memory with current turn
        self.short_term_memory.add_turn(
            role="user",
            content=turn_input.query,
        )

        return TurnOutput(
            turn_id=turn_input.turn_id,
            original_query=turn_input.query,
            rewritten_query=rewritten_query,
            retrieved_memos=retrieved_memos,
            entities=entities,
            memo_created=memo_created,
        )

    def add_assistant_response(self, response: str):
        """Add assistant response to short-term memory."""
        self.short_term_memory.add_turn(role="assistant", content=response)

    def reset_session(self):
        """Reset pipeline state for a new conversation session."""
        self.short_term_memory.clear()
        self.memo_store.clear()
        self.vector_store.clear()
        logger.info("Pipeline session reset.")

    def _create_and_store_memo(self, session_id: str):
        """Summarize H_short → create structured memo → store."""
        history_text = self.short_term_memory.get_text()
        if not history_text.strip():
            return

        memo = self.memo_store.create_memo(
            history_text=history_text,
            session_id=session_id,
        )
        embedding = self.vector_store.embed_memo(memo)
        self.vector_store.add(memo, embedding)
        self.short_term_memory.clear()
        logger.debug(f"Memo created: topic='{memo.get('topic', '')}', id={memo.get('id', '')}")

    def get_pipeline_state(self) -> dict:
        """Return current state snapshot for debugging / evaluation."""
        return {
            "short_term_turns": self.short_term_memory.num_turns(),
            "short_term_tokens": self.short_term_memory.num_tokens(),
            "memo_count": self.memo_store.size(),
            "vector_store_size": self.vector_store.size(),
        }
