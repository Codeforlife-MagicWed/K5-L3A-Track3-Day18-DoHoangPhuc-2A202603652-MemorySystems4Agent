from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        decay_max_idle_turns: int | None = None,
        protected_keys: tuple[str, ...] = ("name",),
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.decay_max_idle_turns = decay_max_idle_turns
        self.protected_keys = protected_keys
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None
        if not force_offline and self.config.live_mode and self.config.model.has_credentials:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""
        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _read_profile_facts(self, user_id: str) -> dict[str, str]:
        content = self.profile_store.read_text(user_id)
        facts: dict[str, str] = {}
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("- ") and ":" in stripped:
                key, val = stripped[2:].split(":", 1)
                k = key.strip()
                v = val.strip()
                if k and v:
                    facts[k] = v
        return facts

    def _persist_profile_updates(self, user_id: str, updates: dict[str, str]) -> None:
        if not updates:
            return
        facts = self._read_profile_facts(user_id)
        facts.update(updates)
        self._write_profile_facts(user_id, facts)

    def _write_profile_facts(self, user_id: str, facts: dict[str, str]) -> None:
        if not facts:
            self.profile_store.write_text(user_id, "")
            return
        lines = ["# User Profile", ""]
        for key, val in facts.items():
            lines.append(f"- {key}: {val}")
        self.profile_store.write_text(user_id, "\n".join(lines) + "\n")

    def _apply_memory_decay(self, user_id: str, updated_keys: set[str]) -> list[str]:
        """Advance user turn counter and prune stale non-protected facts when decay is enabled."""
        if self.decay_max_idle_turns is None:
            return []
        meta_path = self.profile_store.path_for(user_id).with_name("User.decay.json")
        meta = {"turn": 0, "last_seen": {}}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        current_turn = int(meta.get("turn", 0)) + 1
        last_seen: dict[str, int] = {str(k): int(v) for k, v in meta.get("last_seen", {}).items()}
        facts = self._read_profile_facts(user_id)

        for key in facts:
            if key in updated_keys or key not in last_seen:
                last_seen[key] = current_turn

        pruned: list[str] = []
        for key in list(facts.keys()):
            if key in self.protected_keys:
                continue
            if current_turn - last_seen.get(key, current_turn) > self.decay_max_idle_turns:
                del facts[key]
                last_seen.pop(key, None)
                pruned.append(key)

        if pruned:
            self._write_profile_facts(user_id, facts)

        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps({"turn": current_turn, "last_seen": last_seen}, indent=2), encoding="utf-8")
        return pruned

    def _prepare_user_turn(self, user_id: str, thread_id: str, message: str) -> None:
        scored = extract_profile_updates_with_confidence(message)
        updates = {
            key: value
            for key, (value, confidence) in scored.items()
            if confidence >= self.config.confidence_threshold
        }
        self._persist_profile_updates(user_id, updates)
        self._apply_memory_decay(user_id, set(updates.keys()))
        self.compact_memory.append(thread_id, "user", message)

    def _finalize_turn(
        self,
        thread_id: str,
        message: str,
        response_text: str,
        prompt_tokens: int,
        mode: str,
    ) -> dict[str, Any]:
        self.compact_memory.append(thread_id, "assistant", response_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": mode,
        }

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        self._prepare_user_turn(user_id, thread_id, message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response_text = self._offline_response(user_id, thread_id, message)
        return self._finalize_turn(thread_id, message, response_text, prompt_tokens, "offline")

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        self._prepare_user_turn(user_id, thread_id, message)
        profile_text = self.profile_store.read_text(user_id).strip()
        ctx = self.compact_memory.context(thread_id)
        system_parts = ["Bạn là trợ lý AI có trí nhớ dài hạn và trí nhớ nén."]
        if profile_text:
            system_parts.append(f"Hồ sơ người dùng (User.md):\n{profile_text}")
        if ctx.get("summary"):
            system_parts.append(f"Tóm tắt hội thoại trước đó:\n{ctx['summary']}")

        lc_messages = [
            {"role": "system", "content": "\n\n".join(system_parts)},
            *list(ctx.get("messages", [])),  # type: ignore[arg-type]
        ]
        ai_message = self.langchain_agent.invoke(lc_messages)
        response_text = message_text(ai_message).strip() or "Mình đã ghi nhận."
        usage_prompt = input_tokens_from_usage([ai_message])
        prompt_tokens = (
            usage_prompt
            if usage_prompt is not None
            else self._estimate_prompt_context_tokens(user_id, thread_id)
        )
        return self._finalize_turn(thread_id, message, response_text, prompt_tokens, "live")

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        total = estimate_tokens(profile_text)
        total += estimate_tokens(str(ctx.get("summary", "")))
        for msg in ctx.get("messages", []):  # type: ignore[union-attr]
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self._read_profile_facts(user_id)
        lowered = normalize_text(message).casefold()
        is_question = "?" in lowered or any(
            kw in lowered
            for kw in ("gì", "đâu", "nào", "nhớ", "biết", "nhắc lại", "phải không", "đúng không", "kể lại")
        )
        if not is_question:
            if extract_profile_updates(message):
                return "Mình đã cập nhật thông tin vào hồ sơ lâu dài của bạn."
            return "Mình đã ghi nhận."

        matched: list[str] = []
        if any(kw in lowered for kw in ("tên", "là ai")) and "name" in facts:
            matched.append(f"Bạn tên là {facts['name']}")
        if any(kw in lowered for kw in ("ở đâu", "sống", "nơi ở", "thành phố", "địa điểm")) and "location" in facts:
            matched.append(f"Bạn đang sống ở {facts['location']}")
        if any(kw in lowered for kw in ("nghề", "làm gì", "công việc")) and "profession" in facts:
            matched.append(f"Nghề nghiệp của bạn là {facts['profession']}")
        if any(kw in lowered for kw in ("style", "phong cách", "trả lời")) and "response_style" in facts:
            matched.append(f"Phong cách trả lời bạn thích là {facts['response_style']}")
        if any(kw in lowered for kw in ("quan tâm", "sở thích", "chủ đề", "kỹ thuật")) and "interests" in facts:
            matched.append(f"Bạn quan tâm đến {facts['interests']}")
        if any(kw in lowered for kw in ("uống", "đồ uống", "nước")) and "favorite_drink" in facts:
            matched.append(f"Đồ uống yêu thích của bạn là {facts['favorite_drink']}")
        if any(kw in lowered for kw in ("ăn", "món")) and "favorite_food" in facts:
            matched.append(f"Món ăn yêu thích của bạn là {facts['favorite_food']}")
        if any(kw in lowered for kw in ("thú cưng", "nuôi", "chó", "mèo")) and "pet" in facts:
            matched.append(f"Thú cưng của bạn là {facts['pet']}")

        if matched:
            return ". ".join(matched) + "."

        if facts:
            summary = "; ".join(f"{k}: {v}" for k, v in facts.items())
            return f"Theo hồ sơ của bạn: {summary}."

        ctx = self.compact_memory.context(thread_id)
        if ctx.get("summary"):
            return f"Theo tóm tắt hội thoại: {ctx['summary']}"

        return "Mình chưa có thông tin này trong hồ sơ của bạn."

    def _maybe_build_langchain_agent(self):
        """Build chat model for optional live mode using `self.config.model`."""
        return build_chat_model(self.config.model)
