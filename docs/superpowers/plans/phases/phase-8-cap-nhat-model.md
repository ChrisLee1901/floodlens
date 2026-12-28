# Phase 8: Cập nhật model có kiểm soát

**Mục tiêu:** Model mới phải chứng minh không tệ hơn, chạy bóng, rồi mới thay; hỏng thì quay lại được.
**Phụ thuộc:** Phase 6, 7. **Song song:** 8.1 ∥ 8.2.
**Xong khi:** có một lần thay model và một lần rollback thật, kèm bằng chứng.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** Phase 6 và 7 đã merge; Kaggle CLI trên máy còn đăng nhập.

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-8-cap-nhat-model.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md và file phase này.
Chỉ mở spec/research khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-8` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Sang phase kế theo bản đồ trong mục lục plan.

---

### Task 8.1: Cổng duyệt 🤖

**Files:** Create `src/floodlens/gate.py`, `configs/gate.toml`; Modify `.github/workflows/ci.yml`; Test `tests/test_gate.py`

**Interfaces:** `decide(champion: Metrics, candidate: Metrics, cfg) -> Verdict` với `PROMOTE`, `HOLD`, `REJECT` và danh sách lý do.

- [ ] Khoảng tin cậy: bootstrap theo cặp, lấy mẫu theo tile.
- [ ] Luật: `REJECT` nếu cận trên khoảng tin cậy của hiệu flood IoU trên `vn_dev` dưới 0, hoặc `dry_fp_raw` trên 5% và cao hơn bản đang chạy, hoặc file trên 25 MB. `PROMOTE` nếu cận dưới > -0,01 và không vi phạm gì. Còn lại `HOLD`.
- [ ] `vn_dev` bị dùng nhiều lần sẽ mất giá trị: ghi tiếp số lần dùng vào `experiments/dev_uses.csv` (đã có từ Phase 2). Không dùng `vn_test` cho cổng.
- [ ] Test: model giống hệt, model hỏng toàn bộ, model chỉ hỏng ruộng lúa, thiếu số liệu (`HOLD`).
- [ ] PR đổi `models/production.json` bắt buộc qua cổng: `model-gate` là job trong `ci-ok`, tự bỏ qua khi `models/` không đổi.

### Task 8.2: Huấn luyện lại bằng một lệnh 🤖

**Files:** Create `scripts/retrain.py`, `configs/train/`; Modify `docs/runbook.md`

- [ ] `uv run python scripts/retrain.py <cấu hình>`: kiểm quota, chạy Kaggle bằng `kaggle_run.py`, tải model, kiểm SHA-256, nạp thử, đăng Release nháp, mở PR đổi `models/shadow.json`. Chạy trên máy nên không cần để token Kaggle trên GitHub.
- [ ] Không tự huấn luyện theo lịch: quota có hạn, và chưa có nhãn mới thì train lại không ích gì. Runbook ghi khi nào nên train lại.

### Task 8.3: Chạy bóng, thay, quay lại 🤖

**Files:** Modify `src/floodlens/pipeline.py`, `.github/workflows/live.yml`; Create `.github/workflows/rollback.yml`

- [ ] `models/shadow.json`: bản ứng viên chạy cùng lượt, kết quả chỉ hiện ở trang Vận hành. Bản bóng lỗi không ảnh hưởng bản chính.
- [ ] Sau ít nhất 5 lượt bóng không lỗi và mỗi lượt chênh diện tích ≤ max(1 km², 20%), workflow đẩy nhánh đề cử; Claude mở PR.
- [ ] `rollback.yml` nhận tên bản cũ, kiểm SHA-256, đẩy nhánh đổi lại, Claude mở PR; lượt bị ảnh hưởng được chạy lại và ghi rõ bản model. Test rollback từ model 4+K kênh về model 4 kênh.
- [ ] Diễn thật: ứng viên là cùng trọng số nhưng lượng tử lại bằng bộ hiệu chỉnh khác, ghi rõ là **diễn tập**, vì model seed khác dễ dừng ở `HOLD`. Thay, rồi quay lại. Lưu link PR và thời gian.
