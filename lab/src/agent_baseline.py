from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model, input_tokens_from_usage, message_text
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None
        if not force_offline and self.config.live_mode and self.config.model.has_credentials:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting (within-thread memory only)."""
        if self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _generate_offline_answer(self, messages: list[dict[str, str]], message: str) -> str:
        facts: dict[str, str] = {}
        for msg in messages:
            if msg.get("role") == "user":
                facts.update(extract_profile_updates(msg.get("content", "")))

        lowered = normalize_text(message).casefold()
        is_question = "?" in lowered or any(
            kw in lowered
            for kw in ("gì", "đâu", "nào", "nhớ", "biết", "phải không", "đúng không", "kể lại", "tóm tắt")
        )
        if not is_question:
            return "Mình đã ghi nhận trong cuộc trò chuyện hiện tại."

        matched: list[str] = []
        if any(kw in lowered for kw in ("tên", "là ai")) and "name" in facts:
            matched.append(f"Bạn tên là {facts['name']}")
        if any(kw in lowered for kw in ("ở đâu", "sống", "nơi ở", "thành phố", "địa điểm")) and "location" in facts:
            matched.append(f"Bạn đang sống ở {facts['location']}")
        if any(kw in lowered for kw in ("nghề", "làm gì", "công việc")) and "profession" in facts:
            matched.append(f"Nghề nghiệp của bạn là {facts['profession']}")
        if any(kw in lowered for kw in ("style", "phong cách", "trả lời")) and "response_style" in facts:
            matched.append(f"Phong cách trả lời bạn muốn là {facts['response_style']}")
        if any(kw in lowered for kw in ("quan tâm", "sở thích", "chủ đề")) and "interests" in facts:
            matched.append(f"Bạn quan tâm đến {facts['interests']}")
        if any(kw in lowered for kw in ("uống", "đồ uống", "nước")) and "favorite_drink" in facts:
            matched.append(f"Đồ uống yêu thích của bạn là {facts['favorite_drink']}")
        if any(kw in lowered for kw in ("ăn", "món")) and "favorite_food" in facts:
            matched.append(f"Món ăn yêu thích của bạn là {facts['favorite_food']}")
        if any(kw in lowered for kw in ("thú cưng", "nuôi", "chó", "mèo")) and "pet" in facts:
            matched.append(f"Thú cưng của bạn là {facts['pet']}")

        if matched:
            return ". ".join(matched) + "."

        if facts and any(kw in lowered for kw in ("nhớ", "biết gì", "thông tin", "hồ sơ")):
            summary = "; ".join(f"{k}: {v}" for k, v in facts.items())
            return f"Trong cuộc trò chuyện này mình biết: {summary}."

        return "Mình chưa có thông tin đó trong cuộc trò chuyện này."

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m.get("content", "")) for m in session.messages)
        response_text = self._generate_offline_answer(session.messages, message)

        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        lc_messages = [
            {"role": "system", "content": "Bạn là trợ lý AI hữu ích. Chỉ sử dụng ngữ cảnh trong phiên hiện tại."},
            *session.messages,
        ]
        ai_message = self.langchain_agent.invoke(lc_messages)
        response_text = message_text(ai_message).strip() or "Mình đã ghi nhận."

        usage_prompt = input_tokens_from_usage([ai_message])
        prompt_tokens = (
            usage_prompt
            if usage_prompt is not None
            else sum(estimate_tokens(m.get("content", "")) for m in session.messages)
        )

        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Build chat model for optional live mode using `self.config.model`."""
        return build_chat_model(self.config.model)
