from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized character length."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw:
            raise ValueError("user_id must not be empty")
        if ".." in raw or "/" in raw or "\\" in raw or ":" in raw or "\x00" in raw:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        safe = re.sub(r"[^A-Za-z0-9._-]", "_", raw)
        if safe != raw:
            digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
            folder = f"{safe}_{digest}"
        else:
            folder = safe

        root_resolved = self.root_dir.resolve()
        target = (root_resolved / folder / "User.md").resolve()
        if not target.is_relative_to(root_resolved):
            raise ValueError(f"Path escapes root_dir for user_id: {user_id!r}")
        return target

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size


_QUESTION_MARKERS = (
    "phải không",
    "đúng không",
    "không?",
    "là gì",
    "ở đâu",
    "bao nhiêu",
    "khi nào",
    "tại sao",
    "vì sao",
    "như thế nào",
    "ai vậy",
)

_TEMPORARY_NOISE_MARKERS = (
    "đi họp",
    "công tác",
    "du lịch",
    "ghé qua",
    "tạm thời",
    "chuyến đi",
    "câu đùa",
    "nói đùa",
    "đùa thôi",
)

_NEGATION_MARKERS = (
    "không còn",
    "không sống",
    "không ở",
    "chứ không",
    "không phải",
    "chỉ là",
)

_LOW_CONFIDENCE_MARKERS = (
    "có lẽ",
    "hình như",
    "chắc là",
    "có thể",
    "nghe nói",
    "đoán là",
    "chưa chắc",
)


def score_fact_confidence(clause: str) -> float:
    """Return a deterministic confidence score in [0.0, 1.0] for a declarative clause."""
    lowered = normalize_text(clause).casefold()
    if any(marker in lowered for marker in _LOW_CONFIDENCE_MARKERS):
        return 0.45
    return 0.90


def _is_question(sentence: str) -> bool:
    lowered = normalize_text(sentence).casefold()
    if lowered.endswith("?"):
        return True
    return any(marker in lowered for marker in _QUESTION_MARKERS)


def _clean_value(raw: str) -> str:
    value = normalize_text(raw).strip(" .,!?:;\"'")
    value = re.split(r"\s+(?:chứ|nhưng|và\s+mình|và\s+tôi|nên|vì)\b", value, maxsplit=1, flags=re.IGNORECASE)[0]
    return value.strip(" .,!?:;\"'")


def _extract_location_from_clause(clause: str) -> str | None:
    lowered = clause.casefold()
    if any(marker in lowered for marker in _TEMPORARY_NOISE_MARKERS):
        return None
    if any(neg in lowered for neg in _NEGATION_MARKERS):
        return None
    has_live_cue = any(
        cue in lowered
        for cue in (
            "sống ở",
            "đang ở",
            "mình ở",
            "tôi ở",
            "ở tại",
            "chuyển sang",
            "chuyển đến",
            "chuyển ra",
            "chuyển vào",
            "nhà ở",
            "quê ở",
        )
    )
    locs = find_known_locations(clause)
    if locs and has_live_cue:
        return locs[-1][0]
    match = re.search(
        r"(?:đang\s+sống\s+ở|sống\s+ở|đang\s+ở|(?:mình|tôi)\s+ở|chuyển\s+(?:sang|đến|ra|vào)(?:\s+sống)?\s+ở|nhà\s+ở)\s+([^\.,;!?]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if match:
        candidate = _clean_value(match.group(1))
        if candidate:
            return candidate
    return None


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract stable profile facts paired with deterministic confidence scores."""
    updates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        clauses = [normalize_text(c) for c in re.split(r"[,;]+|\s+(?=chứ\b)", sentence, flags=re.IGNORECASE) if c.strip()]
        for clause in clauses:
            lowered = clause.casefold()
            if any(marker in lowered for marker in _TEMPORARY_NOISE_MARKERS):
                continue

            conf = score_fact_confidence(clause)

            # Name
            name_match = re.search(
                r"(?:tên\s+(?:của\s+)?(?:mình|tôi)\s+là|(?:mình|tôi)\s+tên\s+là|(?:mình|tôi)\s+tên|gọi\s+(?:mình|tôi)\s+là)\s+([^\.,;!?]+)",
                clause,
                flags=re.IGNORECASE,
            )
            if name_match and not any(neg in lowered for neg in _NEGATION_MARKERS):
                name_val = _clean_value(name_match.group(1))
                if name_val:
                    updates["name"] = (name_val, conf)

            # Location
            loc_val = _extract_location_from_clause(clause)
            if loc_val:
                updates["location"] = (loc_val, conf)

            # Profession
            if not any(neg in lowered for neg in _NEGATION_MARKERS):
                prof_match = re.search(
                    r"(?:nghề\s+(?:nghiệp\s+)?(?:của\s+)?(?:mình|tôi)\s+(?:vẫn\s+|hiện\s+)?là|công\s+việc\s+(?:của\s+)?(?:mình|tôi)\s+là|(?:mình|tôi)\s+(?:đang\s+)?làm(?:\s+nghề)?)\s+([^\.,;!?]+)",
                    clause,
                    flags=re.IGNORECASE,
                )
                if prof_match:
                    prof_val = _clean_value(prof_match.group(1))
                    if prof_val:
                        updates["profession"] = (prof_val, conf)

            # Response style
            style_match = re.search(
                r"(?:trả\s+lời|phong\s+cách\s+trả\s+lời|style\s+trả\s+lời)\s+(?:theo\s+kiểu\s+|là\s+)?([^\.,;!?]+)",
                clause,
                flags=re.IGNORECASE,
            )
            if style_match and not any(neg in lowered for neg in _NEGATION_MARKERS):
                style_val = _clean_value(style_match.group(1))
                if style_val:
                    updates["response_style"] = (style_val, conf)

            # Interests
            interest_match = re.search(
                r"(?:quan\s+tâm\s+(?:đến|tới)|thích\s+tìm\s+hiểu(?:\s+về)?|đam\s+mê)\s+([^\.,;!?]+)",
                clause,
                flags=re.IGNORECASE,
            )
            if interest_match and not any(neg in lowered for neg in _NEGATION_MARKERS):
                interest_val = _clean_value(interest_match.group(1))
                if interest_val:
                    updates["interests"] = (interest_val, conf)

            # Favorite drink
            drink_match = re.search(
                r"(?:thích\s+uống|đồ\s+uống\s+yêu\s+thích\s+là)\s+([^\.,;!?]+)",
                clause,
                flags=re.IGNORECASE,
            )
            if drink_match and not any(neg in lowered for neg in _NEGATION_MARKERS):
                drink_val = _clean_value(drink_match.group(1))
                if drink_val:
                    updates["favorite_drink"] = (drink_val, conf)

            # Favorite food
            food_match = re.search(
                r"(?:thích\s+ăn|món\s+(?:ăn\s+)?yêu\s+thích\s+là)\s+([^\.,;!?]+)",
                clause,
                flags=re.IGNORECASE,
            )
            if food_match and not any(neg in lowered for neg in _NEGATION_MARKERS):
                food_val = _clean_value(food_match.group(1))
                if food_val:
                    updates["favorite_food"] = (food_val, conf)

            # Pet
            pet_match = re.search(
                r"(?:nuôi\s+(?:một\s+)?|thú\s+cưng\s+(?:của\s+(?:mình|tôi)\s+)?là\s+)([^\.,;!?]+)",
                clause,
                flags=re.IGNORECASE,
            )
            if pet_match and not any(neg in lowered for neg in _NEGATION_MARKERS):
                pet_val = _clean_value(pet_match.group(1))
                if pet_val:
                    updates["pet"] = (pet_val, conf)

    return updates


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable user profile facts from declarative sentences, handling corrections and noise."""
    return {k: v for k, (v, _conf) in extract_profile_updates_with_confidence(message).items()}


def _format_summary_item(role: str, content: str, max_chars: int = 120) -> str:
    cleaned = normalize_text(content)
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return f"- {role}: {cleaned}"


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving extracted stable facts."""
    if not messages:
        return ""

    facts: dict[str, str] = {}
    items: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", ""))
        if not content.strip():
            continue
        if role == "user":
            facts.update(extract_profile_updates(content))
        items.append(_format_summary_item(role, content))

    lines: list[str] = []
    if facts:
        fact_parts = [f"{k}={v}" for k, v in facts.items()]
        lines.append("Facts: " + "; ".join(fact_parts))

    if max_items > 0 and items:
        selected = items[-max_items:]
        lines.extend(selected)

    return "\n".join(lines).strip()


@dataclass
class CompactMemoryManager:
    """Compact memory manager keeping recent messages in full and summarizing older turns."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _thread_tokens(self, thread_state: dict[str, object]) -> int:
        total = estimate_tokens(str(thread_state.get("summary", "")))
        for msg in thread_state.get("messages", []):
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _merge_summaries(self, previous_summary: str, older_messages: list[dict[str, str]]) -> str:
        prior_facts_line = ""
        prior_notes: list[str] = []
        for line in (previous_summary or "").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("Facts:"):
                prior_facts_line = stripped
            else:
                prior_notes.append(stripped)

        new_summary = summarize_messages(older_messages, max_items=4)
        new_facts_line = ""
        new_notes: list[str] = []
        for line in new_summary.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("Facts:"):
                new_facts_line = stripped
            else:
                new_notes.append(stripped)

        # Merge facts so earlier stable facts are never lost across repeated compactions.
        merged_facts: dict[str, str] = {}
        for facts_line in (prior_facts_line, new_facts_line):
            if not facts_line:
                continue
            body = facts_line[len("Facts:") :].strip()
            for part in body.split(";"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    merged_facts[k.strip()] = v.strip()

        merged_lines: list[str] = []
        if merged_facts:
            merged_lines.append("Facts: " + "; ".join(f"{k}={v}" for k, v in merged_facts.items()))

        combined_notes = (prior_notes + new_notes)[-4:]
        merged_lines.extend(combined_notes)
        return "\n".join(merged_lines).strip()

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._thread_tokens(thread_state) > self.threshold_tokens:
            keep = max(0, self.keep_messages)
            if keep == 0:
                older = list(messages)
                recent: list[dict[str, str]] = []
            elif len(messages) > keep:
                older = messages[:-keep]
                recent = messages[-keep:]
            else:
                older = []
                recent = messages

            if older:
                thread_state["summary"] = self._merge_summaries(str(thread_state.get("summary", "")), older)
                thread_state["messages"] = recent
                thread_state["compactions"] = int(thread_state.get("compactions", 0)) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread_state = self.state[thread_id]
        return {
            "messages": [dict(m) for m in thread_state["messages"]],  # type: ignore[index]
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
