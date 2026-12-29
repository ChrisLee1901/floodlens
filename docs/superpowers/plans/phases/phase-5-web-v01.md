# Phase 5: Web demo và ra mắt v0.1

**Mục tiêu:** Người lạ mở link, trong 30 giây thấy trận lũ 2025 hiện ra và hiểu model tốt tới đâu.
**Phụ thuộc:** 5.1 cần Phase 1; 5.2 cần 4.2; 5.3 cần 2.4 (làm bằng v1), đổi sang v2 sau 2B.7; 5.4-5.5 cần Phase 3, 4. **Song song:** 5.1 ∥ Phase 2; 5.2 ∥ 5.3.
**Xong khi:** trang Pages chạy, kiểm tra tiếp cận qua, tag `v0.1.0` đã phát hành.

> **Giới hạn thời gian (ADR 0004):** quá mốc thì không đánh fail và không loại chỉ vì chậm. Nâng mức, ghi số đo thật, rồi tối ưu. Xem mục "Giới hạn thời gian" trong `00-shared.md`.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** Phase 3 và 4 đã merge (riêng Task 5.1 chỉ cần Phase 1). 👤 nên có 10 phút để chọn thiết kế bằng `/design`, hoặc trả lời "bỏ qua".

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-5-web-v01.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md và file phase này.
Chỉ mở spec/research khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-5` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Đã có v0.1.0 thì cập nhật CV bằng `docs/cv.md`, rồi sang Phase 6.

---

### Task 5.1: Thiết kế 👤 (khoảng 10 phút) hoặc 🤖

- [ ] 👤 Gõ `/design` rồi dán đề bài dưới đây, chọn một hướng. Người dùng nói "bỏ qua" hoặc `/design` không dùng được thì subagent `opus` dùng skill `hallmark` tự chọn, ghi lý do. Trong lúc chờ, làm Task 5.2 phần dữ liệu.

```
Trang demo "floodlens": bản đồ nước lũ miền Trung Việt Nam từ ảnh radar vệ tinh, do model tự huấn luyện.
Người xem: nhà tuyển dụng và kỹ sư AI, có 30 giây. Song ngữ VI/EN, sáng/tối, dùng được trên điện thoại.
Màn 1 Bản đồ: chiếm gần hết màn hình, trượt thời gian qua trận lũ 10-11/2025, kéo so sánh trước/sau.
Màn 2 Độ tin cậy: model cạnh 3 cách làm khác, khoảng tin cậy, các ca sai.
Màn 3 Tự thử: chọn một ô ảnh, model chạy ngay trong trình duyệt, hiện thời gian chạy.
Màn 4 Vận hành: các lượt vệ tinh gần nhất, trạng thái, độ mới (làm ở v1.0, chừa chỗ).
Bốn lớp phân biệt được với người mù màu: nước lũ, nước thường xuyên, nước theo mùa, không có dữ liệu.
Luôn thấy dòng "Nghiên cứu cá nhân, không phải cảnh báo chính thức" và giờ chụp ảnh.
Cảm giác: bản đồ khoa học, yên tĩnh, chính xác. Tránh gradient tím, kính mờ, màu báo động giật gân.
Đưa ra 3 hướng khác hẳn nhau.
```

- [ ] 🤖 Ghi màu, chữ, khoảng cách, thành phần vào `docs/design-system.md`. Biểu đồ theo skill `dataviz`.

### Task 5.2: Bản đồ và phát lại 🤖

**Files:** Thay `web/` tạm của Task 4.4 bằng (Vite, React, TypeScript strict, MapLibre), `web/src/{MapView,Timeline,Legend}.tsx`, `web/src/i18n/{vi,en}.json`, `scripts/build_replay.py`; Test `web/src/**/*.test.tsx`, `web/e2e/map.spec.ts`

- [ ] `build_replay.py` chạy bản chạy thật cho 4 vùng, mọi lượt từ 15/10 tới 30/11/2025, đăng dữ liệu vào Release `replay-2025`; `pages.yml` tải về khi build.
- [ ] `base: "/floodlens/"`, điều hướng bằng hash. Bản đồ nền miễn phí, không cần khóa, kiểm điều khoản trước; nền không tải được thì lớp nước vẫn hiện.
- [ ] Lượt `no_data` hiện chữ "không có dữ liệu", không hiện bản đồ trống. Hiện giờ Việt Nam kèm UTC.
- [ ] Web và README luôn hiện `seasonal_km2` cạnh `flood_km2`, ghi rõ: lũ trên ruộng hay ngập trong 20/12-31/8 có thể hiện thành "nước theo mùa".
- [ ] Nhãn "Phát lại 2025" luôn thấy, không để người xem tưởng là hiện tại.
- [ ] Bảng số thay thế cho bản đồ, dùng được bằng bàn phím và trình đọc màn hình.

### Task 5.3: Chạy model trong trình duyệt 🤖

**Files:** Create `web/src/try/{TryPage.tsx,infer.worker.ts}`, `web/public/samples/`, `scripts/build_samples.py`; Test `web/e2e/try.spec.ts`

- [ ] 6 ô mẫu 512 x 512 từ `vn_dev` và `dry_eval`, có cả ca model sai. Mẫu đã chuẩn hóa sẵn bằng `floodlens.preprocess`, có đủ kênh phụ theo `inputs` trong `models/production.json`.
- [ ] `onnxruntime-web` WASM trong Web Worker, `numThreads=1`, chỉ tải khi mở màn này; WebGPU là tùy chọn nếu cho cùng kết quả.
- [ ] Trình duyệt không đọc được file từ GitHub Releases (thiếu header CORS): `pages.yml` tải ONNX lúc build, kiểm SHA-256, phục vụ cùng trang.
- [ ] Test: tỉ lệ điểm ảnh khác lớp so với Python dưới 0,5%; tile chạy ≤ 3 giây trên CI; tải model lỗi thì có nút thử lại.

### Task 5.4: Trang độ tin cậy và chất lượng 🤖

- [ ] Mọi con số đọc từ `docs/results.json`, không gõ tay. Hiện model thua ở đâu.
- [ ] Playwright ở 390 px và 1440 px: không tràn ngang; `prefers-reduced-motion` được tôn trọng. axe không có lỗi nghiêm trọng. Lighthouse: Performance ≥ 80 (có bản đồ), Accessibility ≥ 95.
- [ ] Chạy skill `design:accessibility-review`, sửa lỗi tìm được. Thêm job `web` vào `ci-ok`.

### Task 5.5: Ra mắt v0.1 🤖

- [ ] README tiếng Anh theo thứ tự: một câu nói rõ là gì, link demo, GIF, bảng kết quả có baseline, chạy bằng Docker trong 3 lệnh, link notebook Kaggle, sơ đồ kiến trúc (`diagram-design`), giới hạn, repo liên quan ở file research, ghi nguồn. Kèm `README.vi.md`.
- [ ] Thử README từ thư mục sạch. Chạy `/code-review` và `superpowers:verification-before-completion`.
- [ ] Gắn `v0.1.0`, mở demo thật kiểm lại, đặt mô tả, topic và homepage cho repo.
- [ ] Ghi `docs/cv.md`: 2 dòng CV tiếng Anh và 2 dòng tiếng Việt với **số đo thật**, thêm 10 câu hỏi phỏng vấn kèm trả lời (radar hoạt động ra sao, vì sao IoU, vì sao chia theo sự kiện, vì sao ruộng lúa gây nhầm).
