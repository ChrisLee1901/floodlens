# Tiến độ (cập nhật 2026-12-30)

Repo: https://github.com/ChrisLee1901/floodlens

## Đang ở đâu

**Phase 1 xong:** `floodlens run --area <vùng> --since <ngày> [--until <ngày>]` ra `runs/live/<lượt>/{mask.tif,pass.json}` bằng `change_rule`. Phase 0: `docs/adr/0001-kha-thi.md`. Hình chạy thật: `docs/images/phase1-quang-nam-20251102.png`.

## Phase 2 đang dở (nhánh `phase-2`, 2026-12-30)

- Code đã xong và review: ghi dữ liệu theo phần, train DDP ba lượt, `export.py`, `evaluate.py`, `production.py`. Ledger và thiết kế: `.superpowers/sdd/phase-2-huan-luyen/{progress,preflight}.md` (không commit).
- Kaggle `data` đang chạy từ commit `ad59e25`, lệnh chạy ở worktree `../floodlens-run`. Xong thì commit `configs/baseline.toml` mới và `experiments/dev_uses.csv` từ worktree đó, ghi vào README là ngưỡng đã đổi (ADR 0014).
- Sau đó: push, `scripts/kaggle_run.py train`; chạy `scripts/probe_rice.py` cho ba model, chọn v1 (`docs/ablation.md`), đặt `V1` trong `kaggle/src/evaluate.py`; `evaluate`; phát hành `model-unet-r18-v1`.

## Làm tiếp

1. Phase 2: `docs/superpowers/plans/phases/phase-2-huan-luyen.md`. Phase 4 chạy song song được.
2. Task 4.1: thêm tham số `model` cho `run_pass` (ONNX và `models/production.json`).
3. Mặt nạ đã đăng cho 4 vùng, năm 2025-2027. File năm sau phải đăng trước 1/12 (ADR 0012).

## Việc nhỏ còn nợ (không chặn)

- Khóa cache reference JSON thiếu `DARK_VH`; `evaluate.py` log tiêu chí 5 chưa nhắc ADR 0011.
- Chưa đo tốc độ INT8 trên trình duyệt thật.
- `kaggle/src/evaluate.py` ghi cứng mục đích mở `vn_dev` là "third look (ADR 0011)": sửa trước lần chạy `evaluate` kế tiếp, nếu không `experiments/dev_uses.csv` ghi sai.
- `kaggle/src/train.py` có `MAX_GPU_HOURS = 3.7` là trần của Phase 0: đặt lại khi bắt đầu Phase 2.
- `run_pass`: lượt chỉ phủ vài % vẫn ra số (ví dụ 0,8 km², `low_confidence`, phủ 5%), có thể là 0,0. Định sàn phủ trước khi làm web (Task 5.2).
- `permanent_km2` gồm cả biển trong khung (Quảng Nam 329 km²): đừng hiện như diện tích sông hồ.
- `floodlens run`: lỗi STAC ở bước liệt kê lượt ra traceback; `context.load` chạy sau khi đọc ảnh nên thiếu mặt nạ thì tốn công đọc.
