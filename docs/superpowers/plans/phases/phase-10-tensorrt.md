# Phase 10 (tùy chọn): Benchmark TensorRT

**Mục tiêu:** Thêm bằng chứng tối ưu model, kỹ năng hay có trong tin tuyển camera AI.
**Phụ thuộc:** v1.0. **Song song:** không.
**Xong khi:** `docs/benchmark.md` có bảng tốc độ, độ trễ, bộ nhớ và flood IoU đo trên T4.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** đã phát hành `v1.0.0`; còn quota GPU.

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-10-tensorrt.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md và file phase này.
Chỉ mở spec/research khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-10` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Hết plan.

---

### Task 10.1: Đo tốc độ công bằng 🤖

- [ ] Trên một T4 của Kaggle: PyTorch FP32/AMP, ONNX Runtime CUDA, TensorRT FP16/INT8; batch 1 và 8; 50 lượt làm nóng, 500 lượt đo, báo p50/p95. Ghi phiên bản driver và gói.
- [ ] Mỗi cấu hình kèm flood IoU trên `vn_dev`; không báo tốc độ mà thiếu điểm.

### Task 10.2: Công bố 🤖

- [ ] `docs/benchmark.md`, cập nhật README, tag `v1.1.0`.
