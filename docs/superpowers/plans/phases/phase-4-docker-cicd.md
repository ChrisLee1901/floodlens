# Phase 4: Suy luận, Docker, CI/CD

**Mục tiêu:** Một lệnh Docker biến một lượt vệ tinh thành dữ liệu cho web, và mọi thay đổi đều qua CI/CD.
**Phụ thuộc:** Phase 1. Dùng pre-release `model-probe-v0` cho tới khi có Phase 2. **Song song:** ∥ Phase 2, 3.
**Xong khi:** `docker run` theo README ra kết quả giống chạy trực tiếp; merge vào `main` tự đăng ảnh và Pages.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** Phase 1 đã merge.

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-4-docker-cicd.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md và file phase này.
Chỉ mở spec/research khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-4` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Sang phase kế theo bản đồ trong mục lục plan.

---

### Task 4.1: Suy luận ONNX 🤖

**Files:** Create `src/floodlens/infer.py`, `models/production.json` (trỏ tới `model-probe-v0`); Modify `src/floodlens/pipeline.py`; Test `tests/test_infer.py`

- [ ] Test bằng model ONNX giả trả hằng số: kết quả phủ kín vùng, không có đường nối ở mép cửa sổ, ảnh nhỏ hơn 512 vẫn chạy, vùng NaN ra 255.
- [ ] `kind: rule`: chạy `change_rule`, trạng thái `ok`. `kind: onnx` mà file thiếu hoặc sai SHA-256: chạy `change_rule`, ghi lý do `model_missing`, trạng thái `low_confidence`.
- [ ] Đo thời gian và RAM đỉnh trên một vùng 40 x 40 km; RAM dưới 8 GB.

### Task 4.2: Xuất dữ liệu cho web 🤖

**Files:** Create `src/floodlens/export_web.py`, `schemas/pass.schema.json`; Test `tests/test_export_web.py`

- [ ] Mỗi lượt: `mask.png` (bảng màu, nền trong suốt, EPSG:3857, bốn góc tọa độ), `radar.webp`, `pass.json` đúng schema. Mục lục `index.json`.
- [ ] Test: một điểm biết trước tọa độ nằm đúng ô ảnh sau khi đổi hệ chiếu, sai số tối đa 1 điểm ảnh.
- [ ] Ghi file ra thư mục tạm rồi đổi tên, để chạy dở không tạo mục hỏng.

### Task 4.3: Ảnh Docker 🤖

**Files:** Create `Dockerfile`, `.dockerignore`, `.github/workflows/image.yml`

- [ ] Nhiều tầng, chạy bằng user thường, không có `torch`; ảnh nén dưới 500 MB. Mount `/data`; không ghi ngoài thư mục đó.
- [ ] PR: build và chạy thử trên raster mẫu, không cần mạng. `main` và tag: đăng GHCR với nhãn SHA; quét lỗ hổng, lỗi mức critical có bản vá thì chặn.
- [ ] Sau lần đăng đầu: `docker logout ghcr.io` rồi tải ảnh khi không đăng nhập. Không được thì 👤 đổi package sang public trong Package settings.
- [ ] So SHA-256 của `mask.png` giữa Docker và chạy trực tiếp trên cùng runner.

### Task 4.4: Triển khai Pages và phát hành 🤖

**Files:** Create `.github/workflows/{pages,release}.yml`

- [ ] Tạo `web/` tạm một trang để có cái triển khai; Task 5.2 thay bằng web thật.
- [ ] `pages.yml` build web, ghép dữ liệu phát lại, triển khai từ artifact. Báo lỗi nếu trang vượt 300 MB.
- [ ] `release.yml` chạy khi có tag `v*`: kiểm phiên bản khớp `pyproject.toml`, tạo Release, gắn nhãn ảnh Docker.
- [ ] `concurrency` để hai lần triển khai không đè nhau.
