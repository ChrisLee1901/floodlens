# Phase 6: Tự chạy khi có ảnh mới

**Mục tiêu:** Mỗi lượt Sentinel-1 qua 4 vùng được xử lý và lên web, không cần người.
**Phụ thuộc:** v0.1. **Song song:** ∥ Task 7.1.
**Xong khi:** 5 lượt thật liên tiếp được xử lý tự động, có link lần chạy.

> **Giới hạn thời gian (ADR 0004):** quá mốc thì không đánh fail và không loại chỉ vì chậm. Nâng mức, ghi số đo thật, rồi tối ưu. Xem mục "Giới hạn thời gian" trong `00-shared.md`.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** đã phát hành `v0.1.0`.

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-6-chay-dinh-ky.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md và file phase này.
Chỉ mở spec/research khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-6` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Sang phase kế theo bản đồ trong mục lục plan.

---

### Task 6.1: Sổ các lượt đã xử lý 🤖

**Files:** Create `src/floodlens/ledger.py`; Test `tests/test_ledger.py`

**Interfaces:** `Ledger.load(path)`, `.pending(scenes) -> list[Scene]`, `.record(result: PassResult)`, `.save()`. Định dạng JSONL, một dòng mỗi lần thử, ở nhánh `state`.

- [ ] Test: chạy lại không xử lý hai lần; bỏ lỡ 3 ngày thì lần sau làm bù đủ, cũ trước; lượt `read_failed` thử lại tối đa 5 lần rồi dừng; dòng cuối bị cắt không làm hỏng sổ.
- [ ] Lượt trễ (ảnh lên kho muộn) vẫn được nhận: tìm lùi 14 ngày mỗi lần chạy.

### Task 6.2: Workflow theo lịch 🤖

**Files:** Create `.github/workflows/live.yml`

- [ ] Chạy 6 giờ một lần, phút lẻ, cộng `workflow_dispatch`. Dùng ảnh GHCR theo digest ghi trong repo, không dùng `latest`.
- [ ] Không có lượt mới thì kết thúc sớm, không triển khai lại. `concurrency` không hủy lần đang chạy. Timeout 60 phút.
- [ ] Model có kênh phụ thì đọc lớp đã lưu sẵn từ Release `aux-<vùng>`; mỗi tháng một lần tính lại thống kê nhiều ngày. Thiếu thì theo luật `aux_missing` ở Task 2B.2.
- [ ] Mask lưu vào Release theo tháng `data-YYYY-MM`; sổ commit vào nhánh `state`; web nhận 90 ngày gần nhất và 10 ảnh radar mới nhất mỗi vùng.
- [ ] Ghi sổ **sau** khi đăng file xong, để lần chạy hỏng giữa chừng được làm lại.
- [ ] Lịch bị GitHub tắt sau 60 ngày không hoạt động: mỗi lần chạy gọi API bật lại chính workflow này; ghi vào runbook cách bật tay.

### Task 6.3: Màn hình hiện tại 🤖

**Files:** Modify `web/src/MapView.tsx`; Create `web/src/LiveStatus.tsx`; Test `web/e2e/live.spec.ts`

- [ ] Chuyển được giữa "Mới nhất" và "Phát lại 2025". Mỗi vùng ghi giờ chụp và tuổi ảnh.
- [ ] Ảnh cũ hơn 8 ngày: hiện "dữ liệu cũ". `low_confidence`: viền gạch và lý do bằng chữ thường.
- [ ] Mùa khô không có lũ là bình thường: có câu giải thích và nút sang phần phát lại.
