"""
LOCOMO Dataset Loader
Loads and preprocesses the LOCOMO benchmark for multi-turn RAG evaluation.

Dataset: https://github.com/snap-research/locomo
Structure:
  - sample_id: conversation identifier
  - conversation: list of turns with datetime info
  - qa: list of QA pairs with category labels
  - session_summary: short summary of conversation
  - observation: detailed observations

QA Categories:
  1. single   - requires 1 session to answer
  2. multi    - requires multiple sessions
  3. temporal - requires temporal reasoning
  4. world    - requires world/commonsense knowledge
  5. adversarial - designed to trick the model
"""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """A single turn in the LOCOMO conversation."""
    speaker: str
    text: str
    date_time: Optional[str] = None
    session_id: Optional[int] = None


@dataclass
class QAPair:
    """A QA pair from the LOCOMO benchmark."""
    question: str
    answer: str
    evidence_turns: list[int] = field(default_factory=list)
    category: str = "single"  # single, multi, temporal, world, adversarial
    qa_id: Optional[str] = None


@dataclass
class LocomoSample:
    """A single LOCOMO sample (one long conversation + QA pairs)."""
    sample_id: str
    conversations: list[ConversationTurn]
    qa_pairs: list[QAPair]
    session_summary: str = ""
    observations: list[str] = field(default_factory=list)


class LocomoLoader:
    """
    Loader for the LOCOMO dataset.
    Handles the JSON format from snap-research/locomo.
    """

    # Map LOCOMO category names to standardized labels
    CATEGORY_MAP = {
        "single_session": "single",
        "multi_session": "multi",
        "temporal": "temporal",
        "commonsense": "world",
        "adversarial": "adversarial",
        # Alternate naming conventions in dataset
        "single": "single",
        "multi": "multi",
    }

    def __init__(self, data_path: str):
        self.data_path = Path(data_path)

    def load(self, max_samples: Optional[int] = None) -> list[LocomoSample]:
        """
        Load LOCOMO dataset from JSON file.

        Args:
            max_samples: Limit number of samples (for testing)

        Returns:
            List of LocomoSample objects
        """
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"LOCOMO dataset not found at {self.data_path}.\n"
                f"Download from: https://github.com/snap-research/locomo\n"
                f"Expected path: {self.data_path}"
            )

        with open(self.data_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # Handle both list and dict formats
        if isinstance(raw_data, dict):
            samples_raw = list(raw_data.values())
        else:
            samples_raw = raw_data

        if max_samples:
            samples_raw = samples_raw[:max_samples]

        samples = []
        for raw in samples_raw:
            try:
                sample = self._parse_sample(raw)
                samples.append(sample)
            except Exception as e:
                logger.warning(f"Failed to parse sample {raw.get('sample_id', '?')}: {e}")

        logger.info(f"Loaded {len(samples)} LOCOMO samples from {self.data_path}")
        return samples

    def _parse_sample(self, raw: dict) -> LocomoSample:
        """Parse a single LOCOMO sample from raw dict."""
        sample_id = str(raw.get("sample_id", raw.get("id", "unknown")))

        # Parse conversations
        # Prefer the explicit 'conversation' field when present, otherwise
        # fall back to the raw sample for legacy formats.
        conv_field = raw.get('conversation', raw.get('conversations', raw))
        conversations = self._parse_conversations(conv_field)

        # Parse QA pairs
        qa_pairs = self._parse_qa(raw.get("qa", []))

        # Parse session summary
        session_summary = raw.get("session_summary", "")
        if isinstance(session_summary, list):
            session_summary = " ".join(session_summary)

        # Parse observations
        observations = raw.get("observation", [])
        if isinstance(observations, str):
            observations = [observations]

        return LocomoSample(
            sample_id=sample_id,
            conversations=conversations,
            qa_pairs=qa_pairs,
            session_summary=session_summary,
            observations=observations or [],
        )

    def _parse_conversations(self, raw_convs) -> list[ConversationTurn]:
        """Parse conversation turns from various LOCOMO formats."""
        turns = []
        # If raw_convs is a list, assume it's the expected conversation list
        if isinstance(raw_convs, list):
            for item in raw_convs:
                if isinstance(item, dict):
                    # Handle nested session structure
                    if "dialog" in item:
                        session_id = item.get("session_id") or item.get("id")
                        for turn in item["dialog"]:
                            turns.append(ConversationTurn(
                                speaker=turn.get("speaker", turn.get("role", "unknown")),
                                text=turn.get("text", turn.get("content", "")),
                                date_time=item.get("date_time") or item.get("timestamp"),
                                session_id=session_id,
                            ))
                    else:
                        # Flat turn format
                        turns.append(ConversationTurn(
                            speaker=item.get("speaker", item.get("role", "unknown")),
                            text=item.get("text", item.get("content", item.get("utterance", ""))),
                            date_time=item.get("date_time") or item.get("timestamp"),
                            session_id=item.get("session_id"),
                        ))

        # If raw_convs is a dict (full sample), detect document keys like D1,D2...
        elif isinstance(raw_convs, dict):
            # Some LOCOMO variants store conversation as a dict with sessions:
            # e.g., keys like 'session_1', 'session_2', and metadata keys
            import re
            session_keys = [k for k in raw_convs.keys() if isinstance(k, str) and re.match(r'^session_\d+$', k)]
            if session_keys:
                # Sort session keys in order
                session_keys = sorted(session_keys)
                for sk in session_keys:
                    session = raw_convs.get(sk)
                    # session expected to be a list of turn dicts
                    if isinstance(session, list):
                        for turn in session:
                            if isinstance(turn, dict):
                                turns.append(ConversationTurn(
                                    speaker=turn.get('speaker', turn.get('role', 'unknown')),
                                    text=turn.get('text', turn.get('content', '')),
                                    date_time=raw_convs.get(f"{sk}_date_time") or raw_convs.get('date_time'),
                                    session_id=sk,
                                ))
                    else:
                        # fallback: treat as text
                        turns.append(ConversationTurn(speaker=sk, text=str(session), session_id=sk))
                return turns

            # Otherwise, look for keys that match D{number} pattern
            # Look for keys that match D{number} pattern
            doc_keys = [k for k in raw_convs.keys() if isinstance(k, str) and k.upper().startswith('D')]
            if doc_keys:
                # Sort keys in lexical/numeric order
                def key_sort(k):
                    try:
                        return int(k[1:])
                    except Exception:
                        return k

                doc_keys = sorted(doc_keys, key=key_sort)
                for dk in doc_keys:
                    val = raw_convs.get(dk)
                    # If val is a string, treat as single turn
                    if isinstance(val, str):
                        turns.append(ConversationTurn(speaker=dk, text=val, session_id=None))
                    # If list, try to extract text entries
                    elif isinstance(val, list):
                        for entry in val:
                            if isinstance(entry, dict):
                                text = entry.get('text') or entry.get('content') or entry.get('utterance') or str(entry)
                                speaker = entry.get('speaker', dk)
                                turns.append(ConversationTurn(speaker=speaker, text=text, session_id=None))
                            else:
                                turns.append(ConversationTurn(speaker=dk, text=str(entry), session_id=None))
                    # If dict, try common fields
                    elif isinstance(val, dict):
                        if 'dialog' in val and isinstance(val['dialog'], list):
                            for entry in val['dialog']:
                                speaker = entry.get('speaker', dk) if isinstance(entry, dict) else dk
                                text = entry.get('text', entry.get('content', '')) if isinstance(entry, dict) else str(entry)
                                turns.append(ConversationTurn(speaker=speaker, text=text, session_id=None))
                        else:
                            # Serialize dict to text as fallback
                            turns.append(ConversationTurn(speaker=dk, text=json.dumps(val, ensure_ascii=False), session_id=None))

        return [t for t in turns if t.text.strip()]

    def _parse_qa(self, raw_qa) -> list[QAPair]:
        """Parse QA pairs from various LOCOMO formats."""
        qa_pairs = []

        if isinstance(raw_qa, list):
            for i, item in enumerate(raw_qa):
                if isinstance(item, dict):
                    question = item.get("question", item.get("q", ""))
                    answer = item.get("answer", item.get("a", item.get("ground_truth", "")))

                    # Normalize answer
                    if isinstance(answer, list):
                        answer = " ".join(str(a) for a in answer)

                    category_raw = item.get("category", item.get("type", "single"))
                    category = self.CATEGORY_MAP.get(str(category_raw).lower(), "single")

                    evidence = item.get("evidence", item.get("evidence_turns", []))
                    if isinstance(evidence, (int, str)):
                        evidence = [evidence]

                    qa_pairs.append(QAPair(
                        question=str(question),
                        answer=str(answer),
                        evidence_turns=evidence or [],
                        category=category,
                        qa_id=item.get("id", f"qa_{i}"),
                    ))

        return [qa for qa in qa_pairs if qa.question.strip()]

    def get_category_stats(self, samples: list[LocomoSample]) -> dict:
        """Get QA pair counts by category."""
        stats = {}
        for sample in samples:
            for qa in sample.qa_pairs:
                stats[qa.category] = stats.get(qa.category, 0) + 1
        return stats

    def conversations_to_text(self, conversations: list[ConversationTurn]) -> str:
        """Convert conversation turns to plain text."""
        lines = []
        for turn in conversations:
            prefix = f"[{turn.date_time}] " if turn.date_time else ""
            lines.append(f"{prefix}{turn.speaker}: {turn.text}")
        return "\n".join(lines)
