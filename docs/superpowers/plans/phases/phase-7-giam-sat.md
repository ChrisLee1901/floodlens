# Phase 7: Giám sát và drift

**Mục tiêu:** Biết khi nào kết quả không đáng tin, trước khi người xem nhận ra.
**Phụ thuộc:** 7.1 cần Phase 3; 7.2-7.3 cần Phase 6. **Song song:** 7.1 ∥ Phase 6.
**Xong khi:** trang Vận hành công khai, và lỗi giả lập tự mở rồi tự đóng issue.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** Phase 6 đã merge (riêng Task 7.1 chỉ cần Phase 3).

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-7-giam-sat.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md và file phase này.
Chỉ mở spec/research khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-7` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Sang phase kế theo bản đồ trong mục lục plan.

---

### Task 7.1: Mốc tham chiếu và phép đo drift 🤖

**Files:** Create `src/floodlens/monitor.py`, `scripts/build_reference.py`, `data/reference.json`; Test `tests/test_monitor.py`

- [ ] Mốc: phân vị 5/25/50/75/95 của VV và VH trên đất trồng, theo vùng x quỹ đạo x tháng, từ các lượt 2024-2025.
- [ ] `check(result, stats) -> list[str]`: `drift_vv`/`drift_vh` khi trung vị lệch quá 2 dB so với mốc cùng tháng; `rule_disagreement` khi `rule_iou < 0,3` và diện tích trên 5 km²; `area_jump` khi lũ vượt 5 lần mức cao nhất của 5 lượt trước và trên 20 km².
- [ ] Phát lại mùa 2025 để kiểm: trận lũ thật được giữ, chỉ hạ xuống `low_confidence` chứ không bị xóa. Ghi số lần báo mỗi tháng; ngưỡng đổi ở đây thì ghi ADR.

### Task 7.2: Trang Vận hành 🤖

**Files:** Create `web/src/ops/OpsPage.tsx`, `src/floodlens/ops_report.py`; Test tương ứng

- [ ] Hiện: các lượt gần nhất, tỉ lệ thành công 30 ngày, độ trễ từ lúc chụp tới lúc đăng, drift theo thời gian, bản model đang chạy.
- [ ] **Tỉ lệ báo nhầm ước tính:** trên lượt mà GFM không báo lũ ở vùng đó, diện tích đất trồng bị gắn cờ. Ghi rõ GFM không phải sự thật tuyệt đối và không có người kiểm.

### Task 7.3: Báo động bằng GitHub issue 🤖

**Files:** Create `.github/workflows/watch.yml`, `docs/runbook.md`

- [ ] Kiểm mỗi ngày: không có lượt mới quá 8 ngày, chạy hỏng 3 lần liên tiếp, dung lượng Pages trên 250 MB, nguồn ảnh đổi định dạng.
- [ ] Mỗi loại lỗi một issue có nhãn riêng; đã mở thì cập nhật, hết lỗi thì tự đóng. Test không tạo trùng.
- [ ] Runbook: mỗi báo động có nguyên nhân thường gặp và lệnh xử lý.
