from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""
    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(str(item)) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality score in [0, 5] for offline mode."""
    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0
    recall = recall_points(cleaned, expected)
    score = recall * 4.0
    if "chưa có thông tin" not in _norm(cleaned) and len(cleaned) >= 12:
        score += 1.0
    elif len(cleaned) >= 4:
        score += 0.5
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over conversations using fresh recall threads per question."""
    users = sorted({str(conv.get("user_id", "default")) for conv in conversations})
    initial_memory = sum(agent.memory_file_size(u) for u in users)

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        user_id = str(conv.get("user_id", "default"))
        train_thread = f"{agent_name}::{conv_id}::train::{conv_idx}"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            msg = turn["content"] if isinstance(turn, dict) else str(turn)
            agent.reply(user_id, train_thread, msg)

        for q_idx, q in enumerate(conv.get("recall_questions", [])):
            question = str(q["question"])
            expected = [str(x) for x in q.get("expected_contains", [])]
            recall_thread = f"{agent_name}::{conv_id}::recall::{conv_idx}::{q_idx}"
            used_threads.append(recall_thread)

            res = agent.reply(user_id, recall_thread, question)
            answer = str(res.get("response", ""))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(t) for t in used_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(t) for t in used_threads)
    compactions = sum(agent.compaction_count(t) for t in used_threads)
    final_memory = sum(agent.memory_file_size(u) for u in users)
    memory_growth_bytes = max(0, final_memory - initial_memory)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a Markdown comparison table."""
    header = (
        "| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall "
        "| Response quality | Memory growth (bytes) | Compactions |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} "
            f"| {row.recall_score:.3f} | {row.response_quality:.2f} "
            f"| {row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)
        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]
    return f"### {title}\n\n{format_rows(rows)}"


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites."""
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(root / "lab/raw-data/conversations.json")
    stress = load_conversations(root / "lab/raw-data/advanced_long_context.json")

    print(_run_suite("Standard Benchmark (10 conversations / 101 turns / 14 recall)", standard, config))
    print()
    print(_run_suite("Long-Context Stress Benchmark (1 conversation / 16 turns / 3 recall)", stress, config))


if __name__ == "__main__":
    main()
