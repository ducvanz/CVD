"""
LOCOMO Evaluator — implements BLEU, F1, and LLM-based scoring.
Based on evaluation methodology described in the report (Section V).

Metrics:
  - BLEU score: n-gram overlap
  - F1 score: token-level precision/recall
  - LLM score: semantic correctness judged by Claude
"""
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from src.utils.llm_client import call_llm

logger = logging.getLogger(__name__)


@dataclass
class TurnResult:
    """Result for a single QA evaluation."""
    sample_id: str
    qa_id: str
    category: str
    question: str
    expected_answer: str
    predicted_answer: str
    bleu_score: float = 0.0
    f1_score: float = 0.0
    llm_score: float = 0.0
    rewritten_query: str = ""


@dataclass
class EvaluationReport:
    """Aggregated evaluation report across all samples."""
    total_questions: int = 0
    results_by_category: dict = field(default_factory=dict)
    overall_bleu: float = 0.0
    overall_f1: float = 0.0
    overall_llm_score: float = 0.0
    pipeline_stats: dict = field(default_factory=dict)
    all_results: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "EVALUATION REPORT — Compression-Centric Pipeline",
            "=" * 60,
            f"Total Questions: {self.total_questions}",
            f"Overall BLEU:     {self.overall_bleu:.4f}",
            f"Overall F1:       {self.overall_f1:.4f}",
            f"Overall LLM Score:{self.overall_llm_score:.4f}",
            "",
            "Results by Category:",
        ]
        for cat, metrics in self.results_by_category.items():
            n = metrics.get("count", 0)
            bleu = metrics.get("bleu", 0)
            f1 = metrics.get("f1", 0)
            llm = metrics.get("llm_score", 0)
            lines.append(f"  {cat:15s}: n={n:3d}  BLEU={bleu:.4f}  F1={f1:.4f}  LLM={llm:.4f}")

        if self.pipeline_stats:
            lines.extend(["", "Pipeline Statistics:"])
            for k, v in self.pipeline_stats.items():
                lines.append(f"  {k}: {v}")

        lines.append("=" * 60)
        return "\n".join(lines)


LLM_JUDGE_PROMPT = """You are an objective QA evaluator. Score how well the predicted answer matches the expected answer.

Question: {question}
Expected Answer: {expected}
Predicted Answer: {predicted}

Score from 0.0 to 1.0 where:
  1.0 = Completely correct, same meaning
  0.8 = Mostly correct, minor omissions
  0.6 = Partially correct, key info present
  0.4 = Some relevant info but mostly wrong
  0.2 = Barely relevant
  0.0 = Completely wrong or irrelevant

Return ONLY a JSON object: {{"score": 0.X, "reason": "one sentence explanation"}}"""


class LocomoEvaluator:
    """
    Evaluates RAG pipeline on LOCOMO benchmark.
    Implements the 3-step evaluation from Section V.B of the report.
    """

    def __init__(self, config, use_llm_scoring: bool = True):
        self.config = config
        self.use_llm_scoring = use_llm_scoring

    # ── Public API ────────────────────────────────────────────────────────────

    def evaluate_sample(
        self,
        sample_id: str,
        question: str,
        expected_answer: str,
        predicted_answer: str,
        category: str = "single",
        qa_id: str = "",
        rewritten_query: str = "",
    ) -> TurnResult:
        """Evaluate a single QA prediction."""
        bleu = self.compute_bleu(expected_answer, predicted_answer)
        f1 = self.compute_f1(expected_answer, predicted_answer)
        llm_score = 0.0

        if self.use_llm_scoring:
            try:
                llm_score = self.compute_llm_score(question, expected_answer, predicted_answer)
            except Exception as e:
                logger.warning(f"LLM scoring failed for qa_id={qa_id}: {e}")
                llm_score = (bleu + f1) / 2  # Fallback to average

        return TurnResult(
            sample_id=sample_id,
            qa_id=qa_id,
            category=category,
            question=question,
            expected_answer=expected_answer,
            predicted_answer=predicted_answer,
            bleu_score=bleu,
            f1_score=f1,
            llm_score=llm_score,
            rewritten_query=rewritten_query,
        )

    def aggregate_results(self, results: list[TurnResult]) -> EvaluationReport:
        """Aggregate individual results into a report."""
        if not results:
            return EvaluationReport()

        report = EvaluationReport(total_questions=len(results))

        # Group by category
        by_cat: dict[str, list[TurnResult]] = {}
        for r in results:
            by_cat.setdefault(r.category, []).append(r)

        for cat, cat_results in by_cat.items():
            report.results_by_category[cat] = {
                "count": len(cat_results),
                "bleu": sum(r.bleu_score for r in cat_results) / len(cat_results),
                "f1": sum(r.f1_score for r in cat_results) / len(cat_results),
                "llm_score": sum(r.llm_score for r in cat_results) / len(cat_results),
            }

        report.overall_bleu = sum(r.bleu_score for r in results) / len(results)
        report.overall_f1 = sum(r.f1_score for r in results) / len(results)
        report.overall_llm_score = sum(r.llm_score for r in results) / len(results)
        report.all_results = results

        return report

    # ── Metric implementations ────────────────────────────────────────────────

    def compute_bleu(self, reference: str, hypothesis: str, max_n: int = 4) -> float:
        """Compute BLEU score (up to 4-gram) between reference and hypothesis."""
        ref_tokens = self._tokenize(reference)
        hyp_tokens = self._tokenize(hypothesis)

        if not hyp_tokens or not ref_tokens:
            return 0.0

        # Brevity penalty
        bp = min(1.0, math.exp(1 - len(ref_tokens) / max(len(hyp_tokens), 1)))

        precisions = []
        for n in range(1, max_n + 1):
            ref_ngrams = Counter(self._ngrams(ref_tokens, n))
            hyp_ngrams = Counter(self._ngrams(hyp_tokens, n))

            if not hyp_ngrams:
                precisions.append(0.0)
                continue

            clipped = sum(min(count, ref_ngrams.get(gram, 0)) for gram, count in hyp_ngrams.items())
            precision = clipped / sum(hyp_ngrams.values())
            precisions.append(precision)

        if not precisions or any(p == 0 for p in precisions):
            return 0.0

        log_avg = sum(math.log(p) for p in precisions) / len(precisions)
        return bp * math.exp(log_avg)

    def compute_f1(self, reference: str, hypothesis: str) -> float:
        """
        Compute token-level F1 score.
        F1 = 2 * precision * recall / (precision + recall)
        """
        ref_tokens = Counter(self._tokenize(reference))
        hyp_tokens = Counter(self._tokenize(hypothesis))

        if not ref_tokens or not hyp_tokens:
            return 0.0

        common = sum((ref_tokens & hyp_tokens).values())
        if common == 0:
            return 0.0

        precision = common / sum(hyp_tokens.values())
        recall = common / sum(ref_tokens.values())
        return 2 * precision * recall / (precision + recall)

    def compute_llm_score(self, question: str, expected: str, predicted: str) -> float:
        """Use Claude to judge answer correctness semantically."""
        prompt = LLM_JUDGE_PROMPT.format(
            question=question,
            expected=expected,
            predicted=predicted,
        )

        response = call_llm(
            prompt=prompt,
            model=self.config.llm_model,
            max_tokens=128,
            temperature=0.0,
        )

        # Parse score from response
        response = re.sub(r'```(?:json)?\s*', '', response).strip().rstrip('`')
        try:
            data = json.loads(response)
            return float(data.get("score", 0.0))
        except (json.JSONDecodeError, ValueError):
            match = re.search(r'"score"\s*:\s*([0-9.]+)', response)
            if match:
                return float(match.group(1))
            return 0.0

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase word tokenizer, removes punctuation."""
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        return [t for t in text.split() if t]

    @staticmethod
    def _ngrams(tokens: list[str], n: int) -> list[tuple]:
        return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
