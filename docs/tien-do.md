# Tiến độ (cập nhật 2027-01-01)

Repo: https://github.com/ChrisLee1901/floodlens

## Đang ở đâu

**Phase 1 xong:** `floodlens run --area <vùng> --since <ngày> [--until <ngày>]` ra `runs/live/<lượt>/{mask.tif,pass.json}` bằng `change_rule`. Phase 0: `docs/adr/0001-kha-thi.md`. Hình chạy thật: `docs/images/phase1-quang-nam-20251102.png`.

## Phase 2 xong (2026-12-31)

v1 = `unet-r18-v1` (INT8), release `model-unet-r18-v1`, `models/production.json`. Số và giới hạn: `docs/model-card.md`, `docs/ablation.md`.

## Phase 2B (nhánh `phase-2b`, PR #7 nháp)

Xong 2B.1-2B.5: chỉ giữ I1 (`i1_full`, `val_macro` 0,4132 so với v1 0,3776). A1, E1-E4 và chưng cất TerraMind đều bỏ (`docs/experiments.md`). Còn 2B.6 (ngưỡng theo ADR 0016, cần một phần Task 4.1), 2B.7 và phần đường chạy thật của 2B.2. Sổ việc: `.superpowers/sdd/phase-2b-toi-uu/progress.md`.

## Làm tiếp

1. Phase 2B: `docs/superpowers/plans/phases/phase-2b-toi-uu.md`. Phase 4 chạy song song được. Trước lượt train của 2B: xem lại `MIN_QUOTA` trong `scripts/kaggle_run.py` (đòi 6 giờ kể cả khi chỉ còn một lượt) và khoảng hở crash giữa `best.pt` và checkpoint trong `train.py`.
2. Task 4.1: thêm tham số `model` cho `run_pass` (ONNX và `models/production.json`); bắt `production.ModelMissing`.
3. Mặt nạ đã đăng cho 4 vùng, năm 2025-2027. File năm sau phải đăng trước 1/12 (ADR 0012).

## Việc nhỏ còn nợ (không chặn)

- `kaggle/src/evaluate.py` ghi cứng mục đích mở `vn_dev` là "Phase 2: ... single look": sửa trước lần `evaluate` của Phase 2B, nếu không `experiments/dev_uses.csv` ghi sai.
- Khóa cache reference JSON thiếu `DARK_VH`; `evaluate.py` log tiêu chí 5 chưa nhắc ADR 0011.
- Chưa đo tốc độ INT8 trên trình duyệt thật.
- `run_pass`: lượt chỉ phủ vài % vẫn ra số (ví dụ 0,8 km², `low_confidence`, phủ 5%), có thể là 0,0. Định sàn phủ trước khi làm web (Task 5.2).
- `permanent_km2` gồm cả biển trong khung (Quảng Nam 329 km²): đừng hiện như diện tích sông hồ.
- `floodlens run`: lỗi STAC ở bước liệt kê lượt ra traceback; `context.load` chạy sau khi đọc ảnh nên thiếu mặt nạ thì tốn công đọc.
