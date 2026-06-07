"""
Interactive Demo — test the Compression-Centric Pipeline with manual input.

Usage:
    python demo.py
    python demo.py --mock   # Use mock mode (no API key needed)
"""
import argparse
import os
import sys
from pathlib import Path

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline.compression_pipeline import CompressionCentricPipeline, PipelineConfig, TurnInput


def print_banner():
    print("=" * 65)
    print("  Compression-Centric RAG Pipeline — Interactive Demo")
    print("=" * 65)
    print("Commands: 'quit' to exit, 'state' to show pipeline state,")
    print("          'reset' to reset session, 'history' to show memos")
    print("=" * 65)


def run_demo(mock: bool = False):
    print_banner()

    config = PipelineConfig(
        short_term_token_limit=500 if mock else 2000,
        top_k_memos=3,
    )
    pipeline = CompressionCentricPipeline(config)

    turn_id = 0
    while True:
        try:
            user_input = input(f"\n[Turn {turn_id}] You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting demo.")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            break
        elif user_input.lower() == "state":
            state = pipeline.get_pipeline_state()
            print(f"\n Pipeline State:")
            for k, v in state.items():
                print(f"    {k}: {v}")
            continue
        elif user_input.lower() == "reset":
            pipeline.reset_session()
            turn_id = 0
            print("Session reset.")
            continue
        elif user_input.lower() == "history":
            memos = pipeline.memo_store.get_all()
            print(f"\n Stored Memos ({len(memos)}):")
            for m in memos:
                print(f"  [{m['id']}] Topic: {m['topic']}")
                print(f"         Summary: {m['summary'][:100]}...")
            continue

        # Process turn
        turn_input = TurnInput(turn_id=turn_id, query=user_input, session_id="demo")
        output = pipeline.process_turn(turn_input)

        print(f"\n Entities extracted: {output.entities}")
        print(f" Retrieved memos:    {len(output.retrieved_memos)}")
        if output.memo_created:
            print(f" ✓ New memo created from previous context")

        if output.rewritten_query != user_input:
            print(f"\n Rewritten query:")
            print(f"   Original:  {output.original_query}")
            print(f"   Rewritten: {output.rewritten_query}")
        else:
            print(f"\n Query unchanged (already self-contained)")

        # Simulate assistant response
        mock_response = f"[Mock response to: {output.rewritten_query[:60]}...]"
        pipeline.add_assistant_response(mock_response)
        print(f"\n Assistant: {mock_response}")

        turn_id += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Run without API (no rewriting)")
    args = parser.parse_args()

    if not args.mock and not os.getenv("ANTHROPIC_API_KEY"):
        print("Warning: ANTHROPIC_API_KEY not set. LLM calls will fail.")
        print("Use --mock flag for demo without API key.\n")

    run_demo(mock=args.mock)
