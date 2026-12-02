# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Đỗ Hoàng Phúc (`DoHoangPhuc`)
- **MSSV:** `2A202603652`
- **Link repo:** `https://github.com/Codeforlife-MagicWed/K5-L3B-Track3-Day18-DoHoangPhuc-2A202603652-MemorySystems4Agent`
- **Commit gốc trước khi làm bài:** `fab9df1` (cần cập nhật commit mới nhất sau khi push bài nộp)
- **Môi trường & lệnh chạy:**
  - OS: Windows
  - Python: `Python 3.12.4` (trong `.venv`)
  - Cài đặt & kiểm chứng:
    ```powershell
    python -m pip install -r lab/config/requirements.txt
    python lab/tools/check_frozen.py
    python lab/tools/test_lab.py lab/tests/autograder -q
    python lab/tools/test_lab.py lab/tests/student -q
    python lab/src/benchmark.py
    python lab/tools/test_lab.py -q
    ```

## Thiết kế CP1–CP3

- **Ước lượng token dùng chung (`estimate_tokens` trong `lab/src/memory_store.py`):** Chuỗi rỗng hoặc chỉ có khoảng trắng trả về `0`; chuỗi có nội dung tính theo công thức `(len(cleaned) + 3) // 4` (ổn định, xác định, dùng chung cho cả `BaselineAgent`, `AdvancedAgent` và `CompactMemoryManager`).
- **Lưu trữ hồ sơ bền vững (`UserProfileStore` trong `lab/src/memory_store.py`):**
  - `path_for(user_id)` kiểm tra chuỗi rỗng và chặn các ký tự thoát thư mục (`..`, `/`, `\`, `:`, `\x00`) bằng `ValueError`, chuẩn hóa tên user và kiểm tra `is_relative_to(root_dir.resolve())` để ánh xạ mỗi user vào `state/profiles/<user>/User.md` riêng biệt.
  - `read_text`, `write_text`, `edit_text` (thay đúng 1 lần xuất hiện, trả `True/False`), `file_size` (byte UTF-8).
  - `AdvancedAgent` lưu các fact dưới dạng danh sách Markdown (`- key: value` theo các trường trong `PROFILE_FIELDS`).
- **Trích xuất fact, xử lý đính chính và lọc nhiễu (`extract_profile_updates`):**
  - Dùng `split_sentences` và `find_known_locations` từ `lab/src/vi_text.py`.
  - Bỏ qua câu hỏi (`?` hoặc từ khóa nghi vấn như `"phải không"`, `"là gì"`, `"ở đâu"`).
  - Tách câu thành các vế, bỏ qua các vế chứa nhiễu hoặc phủ định (`"đi họp"`, `"công tác"`, `"câu đùa"`, `"không còn"`, `"không sống"`, `"không ở"`), nhờ đó khi user đính chính (ví dụ đổi nơi ở từ Đà Nẵng sang Huế hoặc giữ nghề nghiệp thật trước câu đùa), `User.md` chỉ cập nhật fact mới nhất và ghi đè fact cũ.
- **Ba lớp trí nhớ và Compact Memory (`CompactMemoryManager` & `summarize_messages`):**
  - Lớp 1 (within-session recent): Giữ nguyên văn `keep_messages` tin nhắn gần nhất theo từng `thread_id`.
  - Lớp 2 (compact summary): Khi tổng `estimate_tokens(summary) + sum(estimate_tokens(msg))` vượt `threshold_tokens`, nén các tin nhắn cũ thành `summary` và kế thừa dòng `Facts:` từ `summary` trước đó để không mất thông tin quan trọng qua nhiều lần nén, đồng thời tăng `compactions` riêng của thread đó.
  - Lớp 3 (persistent `User.md`): Đọc lại được khi khởi tạo `AdvancedAgent` mới từ cùng `state_dir` hoặc khi đổi sang `thread_id` mới.
- **Đối chứng (`BaselineAgent` trong `lab/src/agent_baseline.py`):** Chỉ lưu `SessionState` theo `thread_id` trên RAM, không tạo `User.md`, nhớ trong cùng thread nhưng quên ở thread mới.

## Hai bảng benchmark CP4

Nguồn log chạy thật: `lab/results/benchmark.txt`.

### Standard Benchmark (10 conversations / 101 turns / 14 recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3227 | 14229 | 0.000 | 0.61 | 0 | 0 |
| Advanced | 3180 | 18203 | 0.643 | 3.57 | 201 | 0 |

### Long-Context Stress Benchmark (1 conversation / 16 turns / 3 recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2728 | 22651 | 0.000 | 0.83 | 0 | 0 |
| Advanced | 2832 | 8148 | 0.333 | 2.33 | 268 | 11 |

- **Cách chuẩn hóa recall & công thức `heuristic_quality` (0–5):**
  - `recall_points(answer, expected)`: Chuẩn hóa Unicode `NFC` + `casefold()`; khớp đủ tất cả chuỗi kỳ vọng = `1.0`, khớp một phần = `0.5`, không khớp hoặc `expected` rỗng = `0.0`.
  - `heuristic_quality(answer, expected)`: `recall_points * 4.0 + (1.0 nếu câu trả lời dài >= 12 ký tự và không phải câu từ chối "chưa có thông tin", ngược lại +0.5 nếu >= 4 ký tự)`, giới hạn trong `[0, 5]`. Đây chỉ là heuristic offline đơn giản, không thay thế đánh giá ngữ nghĩa của LLM thật.
- **Phạm vi đếm & state sạch:** Mỗi suite dùng `tempfile.TemporaryDirectory()` riêng qua `dataclasses.replace(config, state_dir=Path(tmp_dir))`. Hỏi từng câu recall ngay sau mỗi conversation trên một thread mới riêng biệt; cộng cả training threads và recall threads vào các bộ đếm. Chạy `python lab/src/benchmark.py` **2 lần liên tiếp** cho kết quả giống hệt nhau.

## Phân tích và test CP5

- **Recall qua instance mới:** `AdvancedAgent` ghi fact ra `User.md` trên đĩa nên khi tạo instance mới với cùng `state_dir` và hỏi ở thread mới, agent đọc lại hồ sơ và trả lời đúng (Standard đạt `0.643`, Stress đạt `0.333`, trong khi Baseline đạt `0.000`).
- **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard):** Trong `Standard`, hội thoại ngắn nên chưa chạm ngưỡng compact (`Compactions = 0`). Ở mỗi lượt, `AdvancedAgent` phải nạp thêm nội dung `User.md` vào ngữ cảnh nên `Prompt tokens processed` (`18203`) cao hơn `Baseline` (`14229`).
- **Tác dụng của compact ở hội thoại dài (Stress):** Khi hội thoại dài, `Baseline` phải xử lý lại toàn bộ lịch sử tăng dần qua từng lượt (`22651` prompt tokens). `Advanced` kích hoạt nén **11 lần**, giữ lại phần recent + summary ngắn gọn nên tổng prompt giảm còn `8148` tokens (tiết kiệm ~64%).
- **Memory growth, rủi ro & giới hạn heuristic offline:**
  - `User.md` tăng nhẹ (`201` bytes ở Standard, `268` bytes ở Stress).
  - Rủi ro khi trích xuất heuristic: các câu khẳng định tự nhiên không theo mẫu cố định (ví dụ `"nơi ở hiện tại là Đà Nẵng"`, `"thích chạy bộ lúc 6 giờ sáng"`) hoặc câu trả lời cần tổng hợp tin tức dài có thể bị bỏ sót, dẫn đến recall ở Stress mới đạt `0.333` và Standard đạt `0.643`. Ngược lại, nếu trích xuất quá thoáng có thể ghi nhầm fact sai vào `User.md`.
  - Giới hạn so khớp chuỗi (`expected_contains`): chỉ kiểm tra sự xuất hiện từ khóa nên chưa đánh giá được độ tự nhiên hay tính đầy đủ ngữ nghĩa.
- **Test cá nhân (`lab/tests/student/test_agents.py`) và lỗi đã phát hiện:**
  - Đã hoàn thiện 4 test bắt buộc (`test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall`, `test_compact_reduces_prompt_load_on_long_thread`), 1 test correction/nhiễu ngoài dataset và 3 test cho phần bonus B1–B3.
  - **Lỗi từng gặp & cách sửa:** Khi chạy `test_advanced_user_isolation`, câu `"Mình ở Huế."` bị bỏ sót vì bộ cue ban đầu chỉ kiểm tra `"sống ở"`, `"đang ở"` mà thiếu `"mình ở"`. Sau khi bổ sung `"mình ở"`, `"tôi ở"` vào `_extract_location_from_clause` trong `memory_store.py` và chạy lại, toàn bộ `27` test autograder, `8` test cá nhân và tổng cộng `55` test (`test_lab.py -q`) đều pass.
  - Log kiểm chứng: `lab/results/pytest-core.txt`, `lab/results/pytest-student.txt`, `lab/results/benchmark.txt`.

## Bonus và tự đánh giá

- **B1 — Confidence threshold có tác dụng (+3đ):**
  - Đã triển khai `score_fact_confidence()` và `extract_profile_updates_with_confidence()` trong `lab/src/memory_store.py`, đồng thời lọc trong `AdvancedAgent._reply_offline` theo `self.config.confidence_threshold` (mặc định `0.7`).
  - Câu khẳng định rõ ràng đạt `0.90` (được ghi vào `User.md`), còn câu phỏng đoán chứa `"có lẽ"`, `"hình như"`, `"chắc là"`, ... chỉ đạt `0.45`.
  - **Đối chứng trước/sau** trong `test_bonus_confidence_threshold_filters_tentative_facts`: với `"Mình tên là Minh Anh. Có lẽ mình đang sống ở Vũng Tàu."`, ở `confidence_threshold=0.7` agent chỉ lưu `Minh Anh` (bỏ `Vũng Tàu`); khi hạ ngưỡng xuống `0.4` agent lưu cả hai.
- **B2 — Memory decay có kiểm soát (+3đ):**
  - Đã triển khai cơ chế suy giảm theo số lượt nhàn rỗi xác định (`decay_max_idle_turns` và `protected_keys=("name",)` trong `AdvancedAgent._apply_memory_decay`), lưu metadata lượt truy cập tại `User.decay.json` cạnh `User.md`.
  - **Kiểm chứng xác định** trong `test_bonus_controlled_memory_decay`: với `decay_max_idle_turns=2`, sau 2 lượt không nhắc lại, `favorite_drink` (`trà sữa`) bị loại bỏ để tránh phình hồ sơ, trong khi khóa được bảo vệ `name` (`Gia Huy`) vẫn giữ nguyên.
  - **Tác động & rủi ro:** Giúp giảm kích thước `User.md` và loại bỏ sở thích nhất thời, nhưng có rủi ro **quên nhầm fact còn đúng** nếu người dùng không nhắc lại các thông tin ít thay đổi (như nơi ở hoặc nghề nghiệp) trong nhiều lượt liên tiếp nếu không đưa chúng vào `protected_keys`.
- **B3 — Live mode (+4đ):**
  - Đã triển khai `_maybe_build_langchain_agent()` (dùng `build_chat_model(self.config.model)`) và `_reply_live()` trong cả `BaselineAgent` và `AdvancedAgent`, sử dụng `message_text()` và `input_tokens_from_usage()` từ `lab/src/model_provider.py`.
  - Khi `force_offline=False`, `config.live_mode=True` và `config.model.has_credentials()` đúng, `AdvancedAgent` tự động nạp `User.md` + `summary` + `recent` vào prompt gửi cho provider, còn người chấm vẫn chạy toàn bộ core tests ở chế độ offline mà không cần API key.
  - **Kiểm chứng & so sánh offline/live:** Đã kiểm chứng cả bằng test mock (`test_bonus_live_mode_routing_with_provider_config`) và chạy thật với Google Gemini (`LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.5-flash-lite`), lưu log đã xóa secret tại `lab/results/live-comparison.txt`:
    - Trong cùng kịch bản dạy fact + đính chính nơi ở (Đà Nẵng → Huế) rồi hỏi ở phiên mới: **Offline Advanced** (`prompt_tokens=27`, `mem_bytes=56`) và **Live Gemini Advanced** (`prompt_tokens=59`, `mem_bytes=56`) đều trả lời đúng `Minh Khoa` và `Huế`; trong khi **Baseline** ở cả hai chế độ đều quên.
    - So với chế độ **offline** (xác định 100%, miễn phí, 0 độ trễ mạng nhưng câu trả lời cứng theo mẫu), chế độ **live** diễn đạt tự nhiên và hiểu ngữ nghĩa tốt hơn, nhưng phát sinh **chi phí API theo token** (`59` vs `27` prompt tokens ở lượt recall), có độ trễ mạng và phụ thuộc nhà cung cấp model.
- **Tự đánh giá:**
  - **Phần bắt buộc:** `100/100` (`C1–C10` đầy đủ bằng chứng).
  - **Bonus riêng:** `10/10` (`B1: +3/3`, `B2: +3/3`, `B3: +4/4`).

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI & tài liệu sử dụng:** Sử dụng trợ lý AI trong IDE (Antigravity) để tổng hợp đề bài, gợi ý cấu trúc code cho `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`, `test_agents.py` và rà soát lỗi. Tất cả code, test và log đều được tự chạy kiểm chứng trực tiếp trên máy cá nhân bằng `.venv`.
- **Tài liệu tham khảo:** Các file hướng dẫn trong `docs/` (`RULES.md`, `CHECKPOINTS.md`, `contracts.md`, `student_guide.md`, `RUBRIC.md`, `SUBMISSION.md`).
- **Khó khăn:** Thiết kế rule tiếng Việt sao cho vừa tách được đính chính (`không còn ở X, chuyển sang Y`) vừa không nhận nhầm địa điểm đi họp hay nghề nghiệp nói đùa trong cùng một câu.
