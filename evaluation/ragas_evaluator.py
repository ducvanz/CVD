"""
RAGAS Metrics Evaluator — Context Recall and Context Precision.
Based on Section V.C of the report.

Metrics:
  - context_recall: ratio of retrieved contexts covering ground truth
  - context_precision@K: precision weighted by rank position
"""
import logging
import re
from dataclasses import dataclass, field

from src.utils.llm_client import call_llm

logger = logging.getLogger(__name__)


@dataclass
class RagasResult:
    """RAGAS evaluation result for a single QA turn."""
    qa_id: str
    context_recall: float = 0.0
    context_precision: float = 0.0
    retrieved_contexts: list = field(default_factory=list)
    reference_contexts: list = field(default_factory=list)


CONTEXT_RECALL_PROMPT = """Given a question and ground truth answer, determine how many of the reference contexts are covered by the retrieved contexts.

Question: {question}
Ground Truth Answer: {ground_truth}

Retrieved Contexts:
{retrieved}

For each sentence in the ground truth, determine if it is covered by the retrieved contexts.
Return ONLY a JSON: {{"covered": N, "total": M}} where N = covered sentences, M = total sentences."""

CONTEXT_PRECISION_PROMPT = """Given a question and ground truth, determine if the retrieved context at position {rank} is relevant.

Question: {question}
Ground Truth: {ground_truth}
Context at rank {rank}: {context}

Return ONLY JSON: {{"relevant": true/false}}"""


class RagasEvaluator:
    """
    Implements RAGAS-style context recall and precision metrics.
    See equations (4) and (5) in the report.
    """

    def __init__(self, config, use_llm: bool = True):
        self.config = config
        self.use_llm = use_llm

    def evaluate(
        self,
        qa_id: str,
        question: str,
        ground_truth: str,
        retrieved_memos: list[dict],
        reference_contexts: list[str] = None,
    ) -> RagasResult:
        """
        Compute RAGAS metrics for a single QA instance.

        Args:
            qa_id: QA pair identifier
            question: User question
            ground_truth: Expected answer
            retrieved_memos: List of retrieved memo dicts
            reference_contexts: Optional gold contexts for comparison
        """
        retrieved_texts = [
            f"{m.get('topic', '')}: {m.get('summary', '')}"
            for m in retrieved_memos
        ]

        recall = self.compute_context_recall(question, ground_truth, retrieved_texts)
        precision = self.compute_context_precision(question, ground_truth, retrieved_texts)

        return RagasResult(
            qa_id=qa_id,
            context_recall=recall,
            context_precision=precision,
            retrieved_contexts=retrieved_texts,
            reference_contexts=reference_contexts or [],
        )

    def compute_context_recall(
        self,
        question: str,
        ground_truth: str,
        retrieved_contexts: list[str],
    ) -> float:
        """
        Context Recall = retrieved sentences / total reference sentences
        Equation (4) from report.
        """
        if not retrieved_contexts or not ground_truth:
            return 0.0

        if self.use_llm:
            return self._llm_context_recall(question, ground_truth, retrieved_contexts)
        else:
            return self._token_context_recall(ground_truth, retrieved_contexts)

    def compute_context_precision(
        self,
        question: str,
        ground_truth: str,
        retrieved_contexts: list[str],
    ) -> float:
        """
        Context Precision@K — precision weighted by rank.
        Equation (5) from report.
        """
        if not retrieved_contexts:
            return 0.0

        if self.use_llm:
            return self._llm_context_precision(question, ground_truth, retrieved_contexts)
        else:
            return self._token_context_precision(ground_truth, retrieved_contexts)

    def aggregate(self, results: list[RagasResult]) -> dict:
        """Aggregate RAGAS results across multiple evaluations."""
        if not results:
            return {"context_recall": 0.0, "context_precision": 0.0, "n": 0}

        return {
            "context_recall": sum(r.context_recall for r in results) / len(results),
            "context_precision": sum(r.context_precision for r in results) / len(results),
            "n": len(results),
        }

    # ── LLM-based implementations ─────────────────────────────────────────────

    def _llm_context_recall(self, question: str, ground_truth: str, retrieved: list[str]) -> float:
        retrieved_text = "\n".join(f"[{i+1}] {ctx}" for i, ctx in enumerate(retrieved))
        prompt = CONTEXT_RECALL_PROMPT.format(
            question=question,
            ground_truth=ground_truth,
            retrieved=retrieved_text,
        )
        try:
            response = call_llm(prompt, model=self.config.llm_model, max_tokens=64, temperature=0.0)
            import json
            response = re.sub(r'```(?:json)?\s*', '', response).strip().rstrip('`')
            data = json.loads(response)
            covered = float(data.get("covered", 0))
            total = float(data.get("total", 1))
            return covered / max(total, 1)
        except Exception as e:
            logger.warning(f"LLM context recall failed: {e}")
            return self._token_context_recall(ground_truth, retrieved)

    def _llm_context_precision(self, question: str, ground_truth: str, retrieved: list[str]) -> float:
        import json
        relevant_at_k = []
        for rank, ctx in enumerate(retrieved, 1):
            prompt = CONTEXT_PRECISION_PROMPT.format(
                question=question,
                ground_truth=ground_truth,
                rank=rank,
                context=ctx,
            )
            try:
                response = call_llm(prompt, model=self.config.llm_model, max_tokens=32, temperature=0.0)
                response = re.sub(r'```(?:json)?\s*', '', response).strip().rstrip('`')
                data = json.loads(response)
                is_relevant = bool(data.get("relevant", False))
            except Exception:
                is_relevant = False
            relevant_at_k.append(is_relevant)

        return self._compute_precision_at_k(relevant_at_k)

    # ── Token-based fallback implementations ─────────────────────────────────

    def _token_context_recall(self, ground_truth: str, retrieved: list[str]) -> float:
        """Token overlap-based recall fallback."""
        gt_tokens = set(self._tokenize(ground_truth))
        if not gt_tokens:
            return 0.0
        retrieved_text = " ".join(retrieved)
        retrieved_tokens = set(self._tokenize(retrieved_text))
        overlap = len(gt_tokens & retrieved_tokens)
        return overlap / len(gt_tokens)

    def _token_context_precision(self, ground_truth: str, retrieved: list[str]) -> float:
        """Token overlap-based precision@K fallback."""
        gt_tokens = set(self._tokenize(ground_truth))
        if not gt_tokens:
            return 0.0

        relevant_at_k = []
        for ctx in retrieved:
            ctx_tokens = set(self._tokenize(ctx))
            overlap = len(gt_tokens & ctx_tokens) / max(len(gt_tokens), 1)
            relevant_at_k.append(overlap > 0.2)

        return self._compute_precision_at_k(relevant_at_k)

    @staticmethod
    def _compute_precision_at_k(relevant_at_k: list[bool]) -> float:
        """Compute precision@K with ranking weight (equation 5)."""
        if not relevant_at_k:
            return 0.0
        num_relevant = sum(relevant_at_k)
        if num_relevant == 0:
            return 0.0

        weighted_sum = 0.0
        for k, is_relevant in enumerate(relevant_at_k, 1):
            if is_relevant:
                precision_at_k = sum(relevant_at_k[:k]) / k
                weighted_sum += precision_at_k

        return weighted_sum / num_relevant

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        return [t for t in text.split() if len(t) > 2]
