# Phase 1: Nền tảng repo và thư viện lõi

**Mục tiêu:** Từ một vùng và một ngày, ra được bản đồ nước bằng `change_rule`, có test và CI.
**Phụ thuộc:** Phase 0. Task 1.1-1.3 và một phần 1.4 đã làm trong Task 0.2; phase này làm nốt step chưa đánh dấu. **Song song:** sau 1.1: 1.2 ∥ 1.3.
**Xong khi:** `floodlens run --area hue --since 2025-11-07 --until 2025-11-08` ra mask thật, CI xanh.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** Phase 0 kết luận GO hoặc ADJUST thành công.

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-1-nen-tang.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md và file phase này.
Chỉ mở spec/research khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-1` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Sang phase kế theo bản đồ trong mục lục plan.

---

### Task 1.1: Khung repo và CI 🤖

**Files:** Create `pyproject.toml`, `uv.lock`, `src/floodlens/{__init__,types,cli}.py`, `.github/workflows/ci.yml`, `.github/dependabot.yml`, `.gitignore`, `.gitattributes`

- [x] Gói `floodlens`, lệnh `floodlens`; extra `train` chỉ chứa gói huấn luyện.
- [x] `ci.yml` chạy trên `pull_request` và `push` vào `main`: ruff, pyright, pytest `-m "not network"`, kiểm notebook khớp `kaggle/src`. Job tổng `ci-ok` là check bắt buộc duy nhất.
- [x] Bật bảo vệ `main` (cần `ci-ok`), CodeQL cho Python, quét secret. Quyền mặc định của workflow là chỉ đọc.
- [x] Viết `types.py` đúng như `00-shared.md`.

### Task 1.2: Tìm và đọc ảnh 🤖

**Files:** Create `src/floodlens/sentinel.py`, `configs/areas.toml`; Test `tests/test_sentinel.py`, `tests/fixtures/stac_hue.json`

- [x] Test với phản hồi STAC đã lưu: hai lát cùng quỹ đạo cách nhau dưới 5 phút gộp thành một `Scene`; hai quỹ đạo khác nhau thì không gộp.
- [x] Test `pick_reference`: chỉ nhận cùng `relative_orbit`, cách 12-60 ngày; chọn lượt có tỉ lệ `VH < -19 dB` nhỏ nhất; không có thì trả `None`.
- [x] Test `read_scene` trên raster tự tạo: đúng lưới 10 m của vùng, chỗ không có ảnh là NaN chứ không phải 0, hai lát ghép không để lại khe.
- [x] Token SAS xin lại khi còn dưới 5 phút; đọc lỗi thử lại 3 lần giãn cách tăng dần rồi báo `read_failed`.
- [x] Test `network`: đọc cửa sổ nhỏ ở Huế ngày 07/11/2025, trung vị VV nằm trong [-20, 0] dB.

### Task 1.3: Tiền xử lý, baseline, chỉ số 🤖

**Files:** Create `src/floodlens/{preprocess,baselines,metrics}.py`; Test `tests/test_{preprocess,baselines,metrics}.py`

- [x] `to_db`: `1.0 → 0`, `0.01 → -20`; giá trị ≤ 0 và NaN thành NaN, không thành -inf. `normalize`: cắt [-35, 5] rồi trừ trung bình, chia độ lệch chuẩn của `s1rtc` (VV -10,586 / 4,651; VH -17,680 / 5,936); NaN thành 0 sau chuẩn hóa.
- [x] `make_input` trả đúng thứ tự `pre_vv, pre_vh, post_vv, post_vh`; đổi chỗ trước/sau phải làm test đỏ.
- [x] `change_rule`: làm mượt 5x5 trên thang tuyến tính, ngưỡng đọc từ `configs/baseline.toml` (kết quả dò ở Phase 0).
- [x] `flood_iou`: nhãn 255 bị bỏ; không có điểm lũ ở cả hai thì trả `None`, không trả 1. `bootstrap_ci` lấy mẫu theo tile, cùng seed ra cùng kết quả.

### Task 1.4: Hậu xử lý và lệnh chạy 🤖

**Files:** Create `src/floodlens/{postprocess,context,pipeline}.py`, `configs/postprocess.toml`; Test `tests/test_{postprocess,pipeline}.py`

**Interfaces:** `context.load(area) -> Context` với các mảng `permanent` (JRC occurrence > 50), `cropland` (WorldCover 40), `slope`, `seasonal` (theo tháng); chỉ tải file dựng sẵn (`configs/prebuilt.toml`), lưu ở `runs/prebuilt/`.

- [x] Test từng luật: nước thường xuyên → lớp 1; dốc trên 5 độ → nền; cụm dưới 0,5 ha → nền; ruộng thường ngập trong 20/12-31/8 → lớp 3; cùng ô ruộng đó ngày 01/11 vẫn là lớp 2.
- [x] Mặt nạ `seasonal`, mỗi tháng 12 và 1-8 một mặt nạ (ADR 0006): ô ruộng có `VH < -19 dB` ở ít nhất 30% số lượt từ 5 ngày trước tới 5 ngày sau tháng đó, gộp hai năm trước. `postprocess` lấy theo tháng chụp, chỉ áp trong 20/12-31/8. Dựng sẵn bằng `scripts/build_aux.py`, phát hành ở Release `aux-<vùng>`.
- [x] `run_pass` chịu được: không có ảnh trước (`no_data`, `no_reference`), phủ dưới 60% (`low_confidence`, `low_coverage`), đọc lỗi (`no_data`, `read_failed`). Cả ba phải có `flood_km2` hoặc `None`, không bao giờ 0 giả.
- [x] Chạy thật cho `hue`, xem ảnh mask bằng mắt, lưu một hình vào `docs/images/`. (ADR 0013: hình xem và lưu lấy ở `quang-nam`, không xem mask `hue`.)
