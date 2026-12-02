from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    """Build an isolated config for tests with a low compact threshold."""
    base = load_config(Path(__file__).resolve().parents[3])
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=90,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, and edited once."""
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("minh") == ""
    path = store.write_text("minh", "- location: Huế\n- note: Huế rất đẹp\n")
    assert path.exists()
    assert store.edit_text("minh", "Huế", "Đà Nẵng") is True
    assert store.read_text("minh") == "- location: Đà Nẵng\n- note: Huế rất đẹp\n"
    assert store.edit_text("minh", "không có", "x") is False
    assert store.file_size("minh") > 0


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages."""
    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    manager.append("t1", "user", "Mình tên là Bảo Trâm.")
    for i in range(6):
        manager.append("t1", "user", f"Tin nhắn dài để kiểm tra nén lịch sử lần {i}. " * 4)

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 1
    assert len(ctx["messages"]) == 2
    assert "bảo trâm" in str(ctx["summary"]).casefold()


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions/instances and baseline does not."""
    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    base.reply("u1", "old_thread", "Mình tên là Hoàng Nam. Mình đang sống ở Cần Thơ.")
    adv.reply("u1", "old_thread", "Mình tên là Hoàng Nam. Mình đang sống ở Cần Thơ.")

    base_ans = base.reply("u1", "new_thread", "Mình tên gì và ở đâu?")["response"].casefold()
    adv_restarted = AdvancedAgent(cfg, force_offline=True)
    adv_ans = adv_restarted.reply("u1", "new_thread", "Mình tên gì và ở đâu?")["response"].casefold()

    assert "hoàng nam" not in base_ans and "cần thơ" not in base_ans
    assert "hoàng nam" in adv_ans and "cần thơ" in adv_ans


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""
    cfg = make_config(tmp_path)
    base = BaselineAgent(cfg, force_offline=True)
    adv = AdvancedAgent(cfg, force_offline=True)

    for i in range(18):
        msg = f"Lượt trao đổi dài thứ {i} về kiến trúc hệ thống và tối ưu bộ nhớ. " * 5
        base.reply("u_long", "long_t", msg)
        adv.reply("u_long", "long_t", msg)

    assert adv.compaction_count("long_t") > 0
    assert adv.prompt_token_usage("long_t") < base.prompt_token_usage("long_t")


def test_correction_and_noise_outside_dataset(tmp_path: Path) -> None:
    """Verify corrections overwrite old facts and jokes/meeting places are ignored."""
    cfg = make_config(tmp_path)
    adv = AdvancedAgent(cfg, force_offline=True)

    adv.reply("u2", "t1", "Mình đang sống ở Hải Phòng. Mình làm data analyst.")
    adv.reply("u2", "t1", "Mình không còn ở Hải Phòng, giờ mình chuyển sang sống ở Quy Nhơn.")
    adv.reply("u2", "t1", "Singapore chỉ là nơi đi họp. Designer chỉ là câu đùa, nghề của mình vẫn là data analyst.")

    ans = adv.reply("u2", "t2", "Hiện tại mình ở đâu và làm nghề gì?")["response"].casefold()
    assert "quy nhơn" in ans and "data analyst" in ans
    assert "hải phòng" not in ans and "singapore" not in ans and "designer" not in ans


def test_bonus_confidence_threshold_filters_tentative_facts(tmp_path: Path) -> None:
    """B1: low-confidence statements are ignored at threshold 0.7, but saved at 0.4."""
    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    permissive_cfg = replace(make_config(tmp_path / "permissive"), confidence_threshold=0.4)

    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    permissive_agent = AdvancedAgent(permissive_cfg, force_offline=True)

    strict_agent.reply("u_conf", "t1", "Mình tên là Minh Anh. Có lẽ mình đang sống ở Vũng Tàu.")
    permissive_agent.reply("u_conf", "t1", "Mình tên là Minh Anh. Có lẽ mình đang sống ở Vũng Tàu.")

    strict_ans = strict_agent.reply("u_conf", "t2", "Mình tên gì và ở đâu?")["response"].casefold()
    permissive_ans = permissive_agent.reply("u_conf", "t2", "Mình tên gì và ở đâu?")["response"].casefold()

    assert "minh anh" in strict_ans and "vũng tàu" not in strict_ans
    assert "minh anh" in permissive_ans and "vũng tàu" in permissive_ans


def test_bonus_controlled_memory_decay(tmp_path: Path) -> None:
    """B2: idle non-protected facts decay after max_idle_turns, while protected keys persist."""
    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True, decay_max_idle_turns=2, protected_keys=("name",))

    agent.reply("u_decay", "t1", "Mình tên là Gia Huy. Mình thích uống trà sữa.")
    agent.reply("u_decay", "t1", "Hôm nay thời tiết mát mẻ.")
    agent.reply("u_decay", "t1", "Mình đang đọc tài liệu.")
    # Turn 4: > 2 idle turns since turn 1, so favorite_drink decays while protected 'name' stays.
    ans = agent.reply("u_decay", "t2", "Mình tên gì và thích uống gì?")["response"].casefold()

    assert "gia huy" in ans
    assert "trà sữa" not in ans


def test_bonus_live_mode_routing_with_provider_config(tmp_path: Path, monkeypatch) -> None:
    """B3: verify live mode wires provider config, injects User.md, and reads usage metadata."""
    import agent_advanced
    import agent_baseline

    captured_calls: list[list[dict[str, str]]] = []

    class FakeAIMessage:
        def __init__(self, text: str, input_tokens: int) -> None:
            self.content = text
            self.usage_metadata = {"input_tokens": input_tokens}

    class FakeChatModel:
        def invoke(self, messages):
            captured_calls.append(messages)
            return FakeAIMessage("Phản hồi live từ provider giả lập.", input_tokens=42)

    monkeypatch.setattr(agent_baseline, "build_chat_model", lambda _cfg: FakeChatModel())
    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda _cfg: FakeChatModel())

    base_cfg = make_config(tmp_path)
    live_cfg = replace(
        base_cfg,
        live_mode=True,
        model=replace(base_cfg.model, api_key="test-key-not-secret"),
    )

    base = agent_baseline.BaselineAgent(live_cfg, force_offline=False)
    adv = agent_advanced.AdvancedAgent(live_cfg, force_offline=False)

    base_res = base.reply("u_live", "t1", "Xin chào")
    adv.reply("u_live", "t1", "Mình tên là Bảo Ngọc.")
    adv_res = adv.reply("u_live", "t2", "Mình tên gì?")

    assert base_res["mode"] == "live" and base_res["prompt_tokens"] == 42
    assert adv_res["mode"] == "live" and adv_res["prompt_tokens"] == 42
    assert "Bảo Ngọc" in captured_calls[-1][0]["content"]
