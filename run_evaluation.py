"""
Main Evaluation Runner for Compression-Centric Pipeline on LOCOMO.

Usage:
    python run_evaluation.py --data path/to/locomo.json [options]

Steps (from Section V.B):
  1. Simulate conversation context from LOCOMO dataset
  2. Apply RAG pipeline to process each QA question
  3. Aggregate results and compute BLEU, F1, LLM score + RAGAS metrics
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from evaluation.locomo_evaluator import LocomoEvaluator, EvaluationReport
from evaluation.locomo_loader import LocomoLoader, LocomoSample, ConversationTurn
from evaluation.ragas_evaluator import RagasEvaluator
from src.pipeline.compression_pipeline import CompressionCentricPipeline, PipelineConfig, TurnInput
from src.utils.llm_client import call_llm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger(__name__)


def generate_answer(pipeline: CompressionCentricPipeline, rewritten_query: str, config: PipelineConfig) -> str:
    """Generate final answer from the rewritten query using Claude."""
    system_prompt = (
        "You are a helpful assistant answering questions about past conversations. "
        "Answer concisely and specifically. If you don't know, say so."
    )
    try:
        answer = call_llm(
            prompt=rewritten_query,
            model=config.llm_model,
            max_tokens=256,
            temperature=0.0,
            system_prompt=system_prompt,
        )
        return answer.strip()
    except Exception as e:
        logger.warning(f"Answer generation failed: {e}")
        return ""


def build_context_from_conversation(
    conversations: list[ConversationTurn],
    pipeline: CompressionCentricPipeline,
) -> None:
    """
    Step 1: Simulate conversation context.
    Feed conversation turns into the pipeline to build up memo store.
    """
    total_turns = len(conversations)
    logger.info(f"Building context from {total_turns} conversation turns...")

    for i, turn in enumerate(conversations):
        if not turn.text.strip():
            continue

        turn_input = TurnInput(
            turn_id=i,
            query=turn.text,
            session_id=f"ctx_{i}",
        )
        turn_output = pipeline.process_turn(turn_input)
        pipeline.add_assistant_response("")  # Placeholder for context building

        if total_turns > 0:
            pct = (i + 1) / total_turns * 100
            if (i + 1) % max(1, total_turns // 20) == 0 or i == total_turns - 1:
                print(f"  Context build: {i + 1}/{total_turns} turns ({pct:.1f}%)", end="\r", flush=True)

        if turn_output.memo_created:
            print(f"\n  Memo created at turn {i + 1}")

    if total_turns > 0:
        print()

    state = pipeline.get_pipeline_state()
    logger.info(f"Context built: {state['memo_count']} memos, {state['short_term_turns']} active turns")


def evaluate_sample(
    sample: LocomoSample,
    pipeline: CompressionCentricPipeline,
    locomo_evaluator: LocomoEvaluator,
    ragas_evaluator: RagasEvaluator,
    config: PipelineConfig,
    categories: list[str] = None,
    start_index: int = 0,
    total_qas: int = 0,
) -> tuple[list, list, int]:
    """
    Evaluate all QA pairs from a single LOCOMO sample.
    Returns (locomo_results, ragas_results, completed_qas).
    """
    locomo_results = []
    ragas_results = []
    completed = start_index

    qa_pairs = sample.qa_pairs
    if categories:
        qa_pairs = [qa for qa in qa_pairs if qa.category in categories]

    for qa in qa_pairs:
        if not qa.question.strip() or not qa.answer.strip():
            continue

        try:
            # Step 2: Apply RAG pipeline to the QA question
            qa_input = TurnInput(
                turn_id=0,
                query=qa.question,
                session_id=sample.sample_id,
            )
            turn_output = pipeline.process_turn(qa_input)

            # Generate answer from rewritten query
            predicted_answer = generate_answer(pipeline, turn_output.rewritten_query, config)

            # Step 3: Evaluate with LOCOMO metrics
            result = locomo_evaluator.evaluate_sample(
                sample_id=sample.sample_id,
                question=qa.question,
                expected_answer=qa.answer,
                predicted_answer=predicted_answer,
                category=qa.category,
                qa_id=qa.qa_id or "",
                rewritten_query=turn_output.rewritten_query,
            )
            locomo_results.append(result)

            # RAGAS metrics
            ragas_result = ragas_evaluator.evaluate(
                qa_id=qa.qa_id or "",
                question=qa.question,
                ground_truth=qa.answer,
                retrieved_memos=turn_output.retrieved_memos,
            )
            ragas_results.append(ragas_result)

            completed += 1
            if total_qas > 0:
                pct = completed / total_qas * 100
                print(f"\rEvaluation progress: {completed}/{total_qas} QA ({pct:.1f}%)", end="", flush=True)

            logger.info(
                f"  [{qa.category}] BLEU={result.bleu_score:.3f} "
                f"F1={result.f1_score:.3f} LLM={result.llm_score:.3f}"
            )

        except Exception as e:
            logger.exception(f"Failed to evaluate QA {qa.qa_id}")

    if total_qas > 0:
        print()
    return locomo_results, ragas_results, completed


def save_results(
    locomo_report: EvaluationReport,
    ragas_agg: dict,
    all_locomo_results: list,
    all_ragas_results: list,
    output_dir: str,
):
    """Save all results to output directory."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Summary report
    summary_path = output_path / "evaluation_summary.txt"
    with open(summary_path, "w") as f:
        f.write(locomo_report.summary())
        f.write("\n\nRAGAS Metrics:\n")
        f.write(f"  Context Recall:    {ragas_agg['context_recall']:.4f}\n")
        f.write(f"  Context Precision: {ragas_agg['context_precision']:.4f}\n")
        f.write(f"  N evaluated:       {ragas_agg['n']}\n")

    # Detailed results JSON
    results_path = output_path / "detailed_results.json"
    with open(results_path, "w") as f:
        json.dump(
            {
                "locomo": [
                    {
                        "sample_id": r.sample_id,
                        "qa_id": r.qa_id,
                        "category": r.category,
                        "question": r.question,
                        "expected": r.expected_answer,
                        "predicted": r.predicted_answer,
                        "rewritten_query": r.rewritten_query,
                        "bleu": r.bleu_score,
                        "f1": r.f1_score,
                        "llm_score": r.llm_score,
                    }
                    for r in all_locomo_results
                ],
                "ragas": [
                    {
                        "qa_id": r.qa_id,
                        "context_recall": r.context_recall,
                        "context_precision": r.context_precision,
                    }
                    for r in all_ragas_results
                ],
                "aggregate": {
                    "overall_bleu": locomo_report.overall_bleu,
                    "overall_f1": locomo_report.overall_f1,
                    "overall_llm_score": locomo_report.overall_llm_score,
                    "context_recall": ragas_agg["context_recall"],
                    "context_precision": ragas_agg["context_precision"],
                    "by_category": locomo_report.results_by_category,
                },
            },
            f, indent=2, ensure_ascii=False,
        )

    logger.info(f"Results saved to {output_path}")
    logger.info(f"  Summary: {summary_path}")
    logger.info(f"  Details: {results_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Compression-Centric Pipeline on LOCOMO")
    parser.add_argument("--data", required=True, help="Path to LOCOMO dataset JSON file")
    parser.add_argument("--output", default="./results", help="Output directory for results")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples to evaluate (for testing)")
    parser.add_argument("--categories", nargs="+",
                        choices=["single", "multi", "temporal", "world", "adversarial"],
                        help="Filter QA categories to evaluate")
    parser.add_argument("--no-llm-scoring", action="store_true",
                        help="Skip LLM-based scoring (faster, cheaper)")
    parser.add_argument("--no-ragas", action="store_true", help="Skip RAGAS evaluation")
    parser.add_argument("--token-limit", type=int, default=2000,
                        help="Short-term memory token limit (τ_token)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of memos to retrieve (K)")
    parser.add_argument("--model", default="llama-3.3-70b-versatile",
                        help="LLM model ID (OpenAI-compatible or Groq model). Ví dụ: qwen3:8b, llama-3.3-70b-versatile")
    parser.add_argument("--quiet", action="store_true",
                        help="Giảm log nội bộ và chỉ in tiến độ + kết quả chính")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.getLogger().setLevel(getattr(logging, args.log_level))
    if args.quiet:
        logging.getLogger("src").setLevel(logging.WARNING)
        logging.getLogger("evaluation").setLevel(logging.WARNING)

    # Check API key: either OPENAI_API_KEY or GROQ/GROK API key(s)
    if not os.getenv("OPENAI_API_KEY") and not os.getenv("GROQ_API_KEY") and not os.getenv("GROQ_API_KEYS") and not os.getenv("GROK_API_KEY") and not os.getenv("GROK_API_KEYS"):
        logger.error(
            "OpenAI hoặc Groq/Grok API key chưa được set!"
            " Nếu dùng qwen3:8b, thiết lập OPENAI_API_KEY và optional OPENAI_API_BASE."
        )
        sys.exit(1)

    # Initialize config and components
    config = PipelineConfig(
        short_term_token_limit=args.token_limit,
        top_k_memos=args.top_k,
        llm_model=args.model,
        memo_db_path=str(Path(args.output) / "memo_db.json"),
    )

    locomo_evaluator = LocomoEvaluator(config, use_llm_scoring=not args.no_llm_scoring)
    ragas_evaluator = RagasEvaluator(config, use_llm=not args.no_ragas)

    # Load dataset
    logger.info(f"Loading LOCOMO dataset from {args.data}...")
    loader = LocomoLoader(args.data)
    samples = loader.load(max_samples=args.max_samples)
    logger.info(f"Loaded {len(samples)} samples")

    # Print category stats
    stats = loader.get_category_stats(samples)
    logger.info(f"QA category distribution: {stats}")

    total_qas = sum(
        len([qa for qa in sample.qa_pairs if not args.categories or qa.category in args.categories])
        for sample in samples
    )
    print(f"Evaluation progress: 0/{total_qas} QA (0.0%)")

    # Run evaluation
    all_locomo_results = []
    all_ragas_results = []
    completed_qas = 0
    start_time = time.time()

    for idx, sample in enumerate(samples):
        logger.info(f"\n{'='*50}")
        logger.info(f"Sample {idx+1}/{len(samples)}: {sample.sample_id}")
        logger.info(f"  Turns: {len(sample.conversations)}, QA pairs: {len(sample.qa_pairs)}")

        # Fresh pipeline for each conversation
        pipeline = CompressionCentricPipeline(config)

        # Step 1: Build context from conversation
        build_context_from_conversation(sample.conversations, pipeline)

        # Steps 2-3: Evaluate QA pairs
        locomo_res, ragas_res, completed_qas = evaluate_sample(
            sample=sample,
            pipeline=pipeline,
            locomo_evaluator=locomo_evaluator,
            ragas_evaluator=ragas_evaluator,
            config=config,
            categories=args.categories,
            start_index=completed_qas,
            total_qas=total_qas,
        )
        all_locomo_results.extend(locomo_res)
        all_ragas_results.extend(ragas_res)

        # Progress update
        if locomo_res:
            avg_bleu = sum(r.bleu_score for r in locomo_res) / len(locomo_res)
            avg_f1 = sum(r.f1_score for r in locomo_res) / len(locomo_res)
            logger.info(f"  Sample avg: BLEU={avg_bleu:.3f}, F1={avg_f1:.3f}")

    elapsed = time.time() - start_time
    logger.info(f"\nEvaluation complete in {elapsed:.1f}s")

    # Aggregate and report
    locomo_report = locomo_evaluator.aggregate_results(all_locomo_results)
    ragas_agg = ragas_evaluator.aggregate(all_ragas_results)

    # Print summary
    print("\n" + locomo_report.summary())
    print(f"\nRAGAS Metrics:")
    print(f"  Context Recall:    {ragas_agg['context_recall']:.4f}")
    print(f"  Context Precision: {ragas_agg['context_precision']:.4f}")

    # Save results
    save_results(locomo_report, ragas_agg, all_locomo_results, all_ragas_results, args.output)


if __name__ == "__main__":
    main()
