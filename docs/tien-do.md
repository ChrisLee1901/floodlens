# Tiến độ (cập nhật 2026-12-30)

Repo: https://github.com/ChrisLee1901/floodlens

## Đang ở đâu

**Phase 0 xong:** đi tiếp sang Phase 1. Số liệu và giới hạn của chúng ở `docs/adr/0001-kha-thi.md`. Model thử v2 ở Release `model-probe-v2`.

## Làm tiếp

1. Đọc `docs/superpowers/plans/phases/00-shared.md` và `phase-1-nen-tang.md`. Task 1.1-1.3 và một phần 1.4 đã làm trong Task 0.2.
2. Còn `run_pass`/pipeline (Task 1.4). Lượt cần chấm không có điểm ảnh hợp lệ thì `no_data`, không phải `no_reference`; `ReadFailed` thì `no_data`/`read_failed`.

## Việc nhỏ còn nợ (không chặn)

- Khóa cache reference JSON thiếu `DARK_VH`; `evaluate.py` log tiêu chí 5 chưa nhắc ADR 0011.
- Chưa đo tốc độ INT8 trên trình duyệt thật.
- `kaggle/src/evaluate.py` ghi cứng mục đích mở `vn_dev` là "third look (ADR 0011)": sửa trước lần chạy `evaluate` kế tiếp, nếu không `experiments/dev_uses.csv` ghi sai.
- `kaggle/src/train.py` có `MAX_GPU_HOURS = 3.7` là trần của Phase 0: đặt lại khi bắt đầu Phase 2.
