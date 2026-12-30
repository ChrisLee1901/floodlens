# Phase 0: Thử khả thi

**Mục tiêu:** Biết bằng số đo dự án có đáng làm không, trước khi dựng repo đầy đủ.
**Phụ thuộc:** không. **Thứ tự:** 0.1 → 0.2 → 0.3 → 0.4 → 0.5. Trong 0.2, phần đọc ảnh ∥ phần baseline.
**Xong khi:** `docs/adr/0001-kha-thi.md` có số thật và kết luận GO, ADJUST hoặc NO-GO.

> **Giới hạn thời gian (ADR 0004):** quá mốc thì không đánh fail và không loại chỉ vì chậm. Nâng mức, ghi số đo thật, rồi tối ưu. Xem mục "Giới hạn thời gian" trong `00-shared.md`.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** không cần gì thêm. `uvx kaggle quota` đang đăng nhập được; hết hạn thì 👤 gõ `uvx kaggle auth login`.

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-0-kha-thi.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md, file phase này,
và docs/superpowers/plans/phases/phase-1-nen-tang.md cho Task 0.2.
Chỉ mở spec/research khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-0` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Nếu thư mục chưa có git: chạy `git init -b main`, đặt email noreply của GitHub trong git config của
repo, tạo .gitignore (runs/, .env, *.onnx, *.pt, *.tif), commit tài liệu hiện có vào main rồi tạo nhánh.
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Kết luận NO-GO thì dừng, không sang Phase 1.

---

### Task 0.1: Khóa tập dữ liệu 🤖

**Files:** Create `scripts/make_splits.py`, `data/splits.csv`, `data/README.md`; Test `tests/test_splits.py`

- [x] Tải `tile_catalog.parquet` và `data_tiles_s256_st128.csv` (357 MB, không commit) từ GEOID-Flood, ghim revision `v1.1`, ghi SHA-256 vào `data/README.md`.
- [x] Viết test trước: `vn_test` 33 dòng thành 25 ô riêng, `vn_dev` 51, `vn_agree` 280 trước khi bỏ ô chồng; không `event_id` nào của Việt Nam nằm trong `train`/`val`; `train` và `val` không chung `event_id`, không có tile giao nhau; chạy lại ra file giống từng byte.
- [x] Viết `make_splits.py` theo bảng ở `00-shared.md`. Catalog thật khác số trong bảng thì dừng, tìm nguyên nhân, không sửa test cho khớp.
- [x] Commit và push để có dấu thời gian công khai **trước** khi train: tạo repo GitHub `floodlens` ở bước này, gồm `LICENSE` (MIT) và README hai dòng.

### Task 0.2: Phần lõi tối thiểu 🤖

- [x] Làm trọn Task 1.1, 1.2, 1.3 trong `phase-1-nen-tang.md`, và phần `context.py`, `postprocess.py` của Task 1.4. Đánh dấu `[x]` ngay ở file đó. Ngưỡng `change_rule` tạm để -19/3 tới khi dò xong ở 0.3.
- [x] Create `scripts/fetch_gfm.py`: lấy lớp lũ GFM cùng lượt bay, đưa về lưới 10 m; đọc và ghi điều khoản sử dụng vào `data/README.md`. Create `src/floodlens/dry.py`: chọn lượt mùa khô, bỏ lượt GFM báo lũ, ghi `data/dry_passes.csv`.
- [x] Merge phần này vào `main` qua PR: `workflow_dispatch` chỉ chạy được khi file workflow đã ở nhánh mặc định.

### Task 0.3: Model thử 🤖

**Files:** Create `kaggle/build_notebooks.py`, `kaggle/src/{session,data,train}.py`, `scripts/kaggle_run.py`; Test `kaggle/tests/`

- [x] Test `session.py` bằng đồng hồ giả: tới hạn thì lưu checkpoint và thoát sạch; phiên hai chạy tiếp đúng epoch.
- [x] Notebook `data` (CPU): tải 500 tile `train`, 100 `val` bằng `get_data.py --layer s1rtc label validity --tile ...`; `vn_dev` lấy nhãn GEOID và cặp ảnh từ Planetary Computer; ghi số tile hỏng.
- [x] Dò `vh_max` ∈ {-23..-15} và `drop_min` ∈ {1..6} dB cho `change_rule` trên `val`, ghi `configs/baseline.toml`. Đây là baseline chính thức.
- [x] Train U-Net ResNet18 (ImageNet), 4 kênh, cross-entropy + Dice, bỏ qua nhãn 255, tối đa 3 giờ GPU. Lưu checkpoint tốt nhất theo `val`.
- [x] Đo flood IoU trên `vn_dev` cho model và `change_rule`, kèm khoảng tin cậy bootstrap theo cặp của hiệu số. Ghi mỗi lần mở vào `experiments/dev_uses.csv` (tạo ở bước này). **Tiêu chí 2.**
- [x] Xuất ONNX FP32 và INT8, đo chênh IoU trên `vn_dev`; chạy một tile 512 bằng `onnxruntime-web` WASM với `numThreads=1` (Pages không đặt được header để chạy đa luồng). **Tiêu chí 5.**
- [x] Đăng pre-release `model-probe-v0` để Phase 4 có model dùng tạm.

### Task 0.4: Ảnh nguồn, ruộng lúa, runner 🤖

**Files:** Create `scripts/{probe_offset,probe_rice}.py`, `.github/workflows/probe.yml`

- [x] So Planetary Computer với GEOID `s1rtc` trên 20 tile lấy từ `vn_dev` và `vn_agree` (không lấy `vn_test`), cùng lượt bay: trung vị độ lệch dB mỗi kênh. **Tiêu chí 1.**
- [x] Đo `dry_fp_raw` và `dry_fp_final` cho model và `change_rule` trên `dry_eval`. **Tiêu chí 3.**
- [x] Merge `probe.yml` vào `main`, rồi đọc và suy luận đủ 4 vùng trên runner thật, 5 lần, ghi thời gian. **Tiêu chí 4.**

### Task 0.5: Kết luận 🤖

Ngưỡng chốt ngày 2026-12-29, **không sửa sau khi thấy kết quả**.

| # | Tiêu chí | GO | ADJUST | NO-GO |
|---|---|---|---|---|
| 1 | Lệch trung vị Planetary Computer - GEOID | ≤ 0,7 dB | 0,7-2 dB: cộng hiệu chỉnh cố định, đo lại | > 2 dB |
| 2 | Flood IoU model trừ `change_rule` trên `vn_dev` | ≥ +0,03 | dưới +0,03: train lại một lần với 1.500 tile + `dry_train` | sau ADJUST vẫn < 0 |
| 3 | `dry_fp_raw` của model | ≤ 5% | 5-15%: thêm `dry_train` | > 15% sau ADJUST: chỉ tính lũ trong 1/9-19/12 (không dừng dự án) |
| 4 | Đọc và chạy 4 vùng trên runner | mục tiêu ≤ 20 phút, 5/5 | chậm hơn: chia job, cache, tối ưu (ADR 0004) | chỉ khi không chạy xong được dù đã nâng timeout và chia job |
| 5 | INT8 mất điểm; tốc độ trình duyệt | ≤ 0,01; mục tiêu ≤ 3 giây/tile (chậm hơn thì tối ưu, không tính là trượt) | không đạt: INT8 theo kênh → INT8 trừ đầu ra decoder → encoder nhỏ hơn. Không dùng FP16 (khoảng 28,6 MB, vượt trần 25 MB) | không cách nào chạy |

Tiêu chí 1 ra ADJUST. Thay cho "cộng hiệu chỉnh cố định": dựng lại `train` và `val` từ điểm ảnh Planetary Computer rồi train lại; quyết định sau khi thấy kết quả (ADR 0010). Tiêu chí 1 giữ nguyên là ADJUST, không đo lại được. Model mới phải hơn model cũ trên `val` (cận dưới bootstrap theo sự kiện > 0) thì mới mở `vn_dev`.

- [x] Một subagent `opus` tính lại bảng từ dữ liệu thô.
- [x] Ghi ADR 0001: bảng số, phần cứng, ngày, số tile, giờ GPU đã dùng.
- [x] GO hoặc ADJUST thành công (tiêu chí 2 sau ADJUST nằm trong 0 tới +0,03 cũng đi tiếp): tự sang Phase 1.
- [x] Khoảng tin cậy của hiệu số chứa 0 thì ADR phải ghi "chưa có bằng chứng model tốt hơn", dù điểm ước lượng đạt GO.
- [ ] 👤 Chỉ khi NO-GO: dừng và đưa hai lựa chọn: (a) giữ dự án, chạy thật bằng `change_rule`, câu chuyện là ops và đánh giá; (b) chuyển sang đề tài hạng 2, phát hiện lỗi sản phẩm.
