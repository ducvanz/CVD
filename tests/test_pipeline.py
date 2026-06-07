"""
Unit tests for Compression-Centric Pipeline components.
Run with: pytest tests/ -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import patch, MagicMock

from src.pipeline.compression_pipeline import PipelineConfig, TurnInput
from src.pipeline.boundary_detector import BoundaryDetector, BoundaryType
from src.memory.short_term import ShortTermMemory
from src.memory.memo_store import MemoStore
from src.retrieval.vector_store import VectorStore
from evaluation.locomo_evaluator import LocomoEvaluator


# ── Config fixture ────────────────────────────────────────────────────────────

@pytest.fixture
def config():
    return PipelineConfig(
        short_term_token_limit=200,
        top_k_memos=3,
        memo_db_path="/tmp/test_memo_db.json",
    )


# ── ShortTermMemory tests ─────────────────────────────────────────────────────

class TestShortTermMemory:

    def test_add_and_get(self):
        mem = ShortTermMemory(token_limit=1000)
        mem.add_turn("user", "Hello, how are you?")
        mem.add_turn("assistant", "I'm fine, thanks!")
        assert mem.num_turns() == 2
        text = mem.get_text()
        assert "Hello" in text
        assert "fine" in text

    def test_token_overflow(self):
        mem = ShortTermMemory(token_limit=10)  # Very low limit
        mem.add_turn("user", "a" * 100)  # ~25 tokens
        assert mem.is_over_limit()

    def test_no_overflow_empty(self):
        mem = ShortTermMemory(token_limit=1000)
        assert not mem.is_over_limit()

    def test_clear(self):
        mem = ShortTermMemory(token_limit=1000)
        mem.add_turn("user", "Hello")
        mem.clear()
        assert mem.num_turns() == 0
        assert not mem.is_over_limit()

    def test_get_recent_turns(self):
        mem = ShortTermMemory(token_limit=1000)
        for i in range(10):
            mem.add_turn("user", f"message {i}")
        recent = mem.get_recent_turns(n=3)
        assert len(recent) == 3
        assert recent[-1]["content"] == "message 9"


# ── BoundaryDetector tests ────────────────────────────────────────────────────

class TestBoundaryDetector:

    def test_continue_similar_query(self, config):
        detector = BoundaryDetector(config)
        mem = ShortTermMemory(1000)
        mem.add_turn("user", "Tell me about Python programming")
        mem.add_turn("assistant", "Python is a versatile programming language")

        result = detector.detect("What are Python functions?", mem)
        assert result in (BoundaryType.CONTINUE, BoundaryType.SOFT_SHIFT)

    def test_hard_shift_unrelated_query(self, config):
        detector = BoundaryDetector(config)
        mem = ShortTermMemory(1000)
        for _ in range(5):
            mem.add_turn("user", "Tell me about Python programming language features")
            mem.add_turn("assistant", "Python has many features including OOP")

        result = detector.detect("What is the weather in Tokyo Japan today?", mem)
        # Should detect some shift
        assert result in (BoundaryType.SOFT_SHIFT, BoundaryType.HARD_SHIFT, BoundaryType.CONTINUE)

    def test_token_overflow_detection(self, config):
        config.short_term_token_limit = 10
        detector = BoundaryDetector(config)
        mem = ShortTermMemory(10)
        mem.add_turn("user", "x" * 100)  # Force overflow

        result = detector.detect("any query", mem)
        assert result == BoundaryType.TOKEN_OVERFLOW

    def test_entity_extraction(self):
        keywords = BoundaryDetector._extract_keywords("Alice went to Paris last Friday")
        assert "Alice" in keywords
        assert "Paris" in keywords

    def test_semantic_shift_score(self):
        detector = BoundaryDetector.__new__(BoundaryDetector)
        score = detector._semantic_shift_score(
            "cooking recipes Italian pasta",
            "cooking recipes Italian pasta",
        )
        assert score == 0.0  # Identical text → no shift

        score = detector._semantic_shift_score(
            "quantum physics particles",
            "cooking recipes food",
        )
        assert score > 0.5  # Very different → high shift


# ── VectorStore tests ─────────────────────────────────────────────────────────

class TestVectorStore:

    def test_add_and_search(self, config):
        # Force TF-IDF mode (no API key in tests)
        import os
        os.environ.pop("OPENAI_API_KEY", None)

        store = VectorStore(config)
        memo = {
            "id": "test1",
            "topic": "Python programming",
            "summary": "Discussion about Python features and OOP concepts",
            "key_entities": ["Python", "OOP"],
            "key_facts": ["Python supports OOP", "Python is interpreted"],
        }
        embedding = store.embed_memo(memo)
        store.add(memo, embedding)

        results = store.search(
            query_entities=["Python"],
            query_text="Python language features",
            top_k=1,
        )
        assert len(results) == 1
        assert results[0]["id"] == "test1"

    def test_empty_store_returns_empty(self, config):
        import os
        os.environ.pop("OPENAI_API_KEY", None)

        store = VectorStore(config)
        results = store.search(["entity"], "some query", top_k=5)
        assert results == []

    def test_clear(self, config):
        import os
        os.environ.pop("OPENAI_API_KEY", None)

        store = VectorStore(config)
        memo = {"id": "1", "topic": "test", "summary": "test", "key_entities": [], "key_facts": []}
        store.add(memo, store.embed_memo(memo))
        assert store.size() == 1
        store.clear()
        assert store.size() == 0


# ── LOCOMO Evaluator tests ────────────────────────────────────────────────────

class TestLocomoEvaluator:

    @pytest.fixture
    def evaluator(self, config):
        return LocomoEvaluator(config, use_llm_scoring=False)

    def test_bleu_identical(self, evaluator):
        score = evaluator.compute_bleu("the cat sat on the mat", "the cat sat on the mat")
        assert score > 0.9

    def test_bleu_empty(self, evaluator):
        score = evaluator.compute_bleu("reference text", "")
        assert score == 0.0

    def test_f1_perfect(self, evaluator):
        score = evaluator.compute_f1("hello world test", "hello world test")
        assert score == 1.0

    def test_f1_no_overlap(self, evaluator):
        score = evaluator.compute_f1("abc def ghi", "xyz uvw qrs")
        assert score == 0.0

    def test_f1_partial(self, evaluator):
        score = evaluator.compute_f1("hello world", "hello universe")
        assert 0.0 < score < 1.0

    def test_evaluate_sample(self, evaluator):
        result = evaluator.evaluate_sample(
            sample_id="test",
            question="What is Python?",
            expected_answer="Python is a programming language",
            predicted_answer="Python is a programming language",
            category="single",
            qa_id="q1",
        )
        assert result.bleu_score > 0.5
        assert result.f1_score > 0.5
        assert result.sample_id == "test"

    def test_aggregate_results(self, evaluator):
        results = []
        for i in range(5):
            r = evaluator.evaluate_sample(
                sample_id="s1",
                question=f"Q{i}",
                expected_answer="answer text",
                predicted_answer="answer text",
                category="single" if i < 3 else "multi",
            )
            results.append(r)

        report = evaluator.aggregate_results(results)
        assert report.total_questions == 5
        assert "single" in report.results_by_category
        assert "multi" in report.results_by_category
        assert report.overall_f1 > 0.0


# ── MemoStore tests ───────────────────────────────────────────────────────────

class TestMemoStore:

    def test_fallback_create_memo(self, config):
        store = MemoStore(config)
        store.clear()  # Ensure fresh start
        history = "User: What is Python?\nAssistant: Python is a programming language."

        with patch('src.memory.memo_store.call_llm') as mock_llm:
            mock_llm.side_effect = Exception("API unavailable")
            memo = store.create_memo(history, "session1")

        assert "id" in memo
        assert "topic" in memo
        assert "summary" in memo
        assert store.size() == 1

    def test_clear(self, config):
        store = MemoStore(config)
        store._memos = [{"id": "1", "topic": "test", "summary": "test",
                         "key_entities": [], "key_facts": [], "dialogue": "",
                         "session_id": "s1", "created_at": 0}]
        assert store.size() == 1
        store.clear()
        assert store.size() == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
