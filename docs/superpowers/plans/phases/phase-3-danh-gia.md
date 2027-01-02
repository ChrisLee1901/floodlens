# Phase 3: Đánh giá đã khóa trước

**Mục tiêu:** Con số đưa vào CV, đo một lần trên trận lũ model chưa từng thấy.
**Phụ thuộc:** Phase 2B. **Song song:** 3.1 ∥ Phase 4.
**Xong khi:** `docs/results.md` và `docs/results.json` khớp nhau, có đủ baseline và phần giới hạn.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** Phase 2B đã merge; tập `vn_test` chưa ai mở.

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-3-danh-gia.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md và file phase này.
Chỉ mở spec/research khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-3` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Sang phase kế theo bản đồ trong mục lục plan.

---

### Task 3.1: Viết đề cương trước khi mở đề 🤖

**Files:** Create `experiments/protocol.md`, `src/floodlens/evaluate.py`; Test `tests/test_evaluate.py`

- [ ] Đề cương ghi: SHA-256, ngưỡng, hậu xử lý của **cả v1 và v2**; v2 là model chính, v1 chỉ để đo Phase 2B có ích thật không (không có v2 thì v1 là chính); danh sách 25 ô `vn_test`; chỉ số chính là flood IoU gộp, kèm riêng AOI05 và AOI06 (các AOI khác gần như nằm trong hai vùng này); baseline Otsu VH, `change_rule`, GFM; bootstrap theo tile; điều sẽ kết luận nếu khoảng tin cậy của hiệu số chứa 0 ("chưa đủ bằng chứng model tốt hơn").
- [ ] Ghi rõ điều đã biết trước: 23/25 ô nằm trong vùng AOI05/AOI06 đã được xem khi thử baseline ngày 28/12/2026; model chưa từng được train trên ô nào, kể cả ngày khác (`dry_train` không lấy vùng Huế). Vùng Huế có trong `dry_eval`, chỉ để đo báo nhầm mùa khô. Vùng được chọn theo loại nhãn, không theo điểm. README lặp lại câu này.
- [ ] Ghi thêm vào đề cương và cạnh kết quả: các lượt `dry_fp` của v2 ở Phase 2B đã dùng lượt Sentinel-1 mùa mưa 2025 ở Huế làm nền thống kê (2025-10-23, 10-26, 12-10, 12-19), trong đó 2025-10-26 có thể là ảnh "trước" của `vn_test`; không dùng nhãn hay điểm của `vn_test` (`data/README.md`).
- [ ] GFM lấy bằng `fetch_gfm.py` (Task 0.2). Điều khoản không cho dùng thì bỏ baseline này và nói rõ.
- [ ] `evaluate.py` từ chối đọc `vn_test` nếu thiếu cờ `--unlock` và tag `protocol-v1` chưa có trên GitHub. Test cả hai trường hợp.
- [ ] Gắn và push tag `protocol-v1`.

### Task 3.2: Mở `vn_test` một lần 🤖

- [ ] Notebook `evaluate` kiểm tag `protocol-v1` rồi **tự** tải nhãn và ảnh `vn_test` (notebook `data` luôn từ chối tập này). Chạy v1, v2, ba baseline, theo từng AOI và gộp; mỗi model đọc `inputs` và `postprocess` của chính nó, và trước khi mở tập này phải có test v1 (4 kênh) với v2 (4+K kênh) chạy được trong cùng một lần gọi; thêm hiệu số model trừ `change_rule` kèm khoảng tin cậy.
- [ ] Nếu v2 có kênh phụ, notebook `evaluate` dựng chúng cho `vn_test` bằng chính `aux_layers`, sau khi đã kiểm tag. Ô thiếu lớp phụ dùng `change_rule` như chạy thật và vẫn được tính điểm; ghi số ô.
- [ ] Chạy `vn_agree` và `dry_eval`, để ở bảng riêng. Cạnh `vn_agree` ghi: `dry_train` có ảnh mùa khô ở cùng vị trí.
- [ ] Báo hiệu số v2 trừ v1 kèm khoảng tin cậy. v2 kém v1 thì vẫn công bố, và không đổi model chính sau khi đã xem.
- [ ] Lỗi code thì sửa và chạy lại được, nhưng phải ghi lại trong `docs/results.md`. Không đổi model hay ngưỡng.
- [ ] Subagent `opus` tính lại các số chính từ ma trận nhầm lẫn thô.

### Task 3.3: Phân tích lỗi và kết luận 🤖

**Files:** Create `docs/results.md`, `docs/results.json`, `docs/error-analysis.md`

- [ ] Chia lỗi theo lớp phủ đất (ruộng, đô thị, rừng, đất ngập nước), theo cỡ cụm và theo khoảng cách tới sông.
- [ ] 12 hình: 4 đúng, 4 báo nhầm, 4 bỏ sót, chọn theo luật (điểm cao/thấp nhất), không chọn cho đẹp.
- [ ] Giới hạn phải nêu: một sự kiện, một miền, 25 ô; ảnh nhãn chụp lệch giờ với ảnh radar; không có người kiểm tay; radar kém trong đô thị và dưới tán cây.
- [ ] Chọn bản chạy thật: model nếu flood IoU gộp ≥ `change_rule` và `dry_fp_final` ≤ 5%; ngược lại là `change-rule-v1` (`kind: rule`). Cập nhật `models/production.json` và model card.
