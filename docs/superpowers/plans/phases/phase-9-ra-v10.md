# Phase 9: Diễn tập và phát hành v1.0

**Mục tiêu:** Bằng chứng hệ thống chịu được sự cố, và bộ tài liệu dùng khi phỏng vấn.
**Phụ thuộc:** Phase 6, 7, 8. **Song song:** 9.1 ∥ 9.2.
**Xong khi:** tag `v1.0.0`, README và demo khớp số liệu thật.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** Phase 6, 7, 8 đã merge.

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-9-ra-v10.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md và file phase này.
Chỉ mở spec/research khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-9` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Dự án hoàn tất; Phase 10 là tùy chọn.

---

### Task 9.1: Bốn bài diễn tập 🤖

**Files:** Create `docs/drills.md`, `tests/test_drills.py`

| Bài | Giả lập | Phải xảy ra |
|---|---|---|
| Mất nguồn ảnh | STAC trả lỗi 503 | `no_data`, web giữ bản cũ và ghi tuổi, có issue |
| Ảnh lệch 4 dB | Nhân hệ số vào ảnh thử | `low_confidence`, `drift_vv` |
| Model hỏng | Sai SHA-256 | Chạy `change_rule`, `model_missing` |
| Lỡ 3 ngày | Tắt lịch | Làm bù đủ, không trùng |

- [ ] Chạy ở nhánh và dữ liệu thử, không làm bẩn sổ thật. Ghi thời gian phát hiện và phục hồi.

### Task 9.2: Kiểm toàn bộ 🤖

- [ ] `/code-review` toàn repo, `security-review`, và subagent `opus` đối chiếu mọi con số trong README, web, CV với file kết quả.
- [ ] Rà từ ngữ theo luật cứng 7. Kiểm ghi nguồn và giấy phép của mọi bộ dữ liệu, gói web, bản đồ nền.
- [ ] Thử lại README từ thư mục sạch, trên điện thoại 390 px, và khi chưa đăng nhập GitHub.

### Task 9.3: Phát hành 🤖

- [ ] Đủ 5 lượt thật tự động (Phase 6) và bằng chứng thay/rollback (Phase 8). Thiếu thì đợi, không ghi khống.
- [ ] Cập nhật README, `docs/cv.md` với số vận hành thật: số lượt, tỉ lệ thành công, độ trễ. Gắn `v1.0.0`.
- [ ] Thêm dự án vào trang portfolio `ChrisLee1901.github.io`: 👤 chỉ hỏi đồng ý một lần, vì quyền tự làm không gồm repo đó.
