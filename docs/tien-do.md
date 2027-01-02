# Tiến độ (cập nhật 2027-01-02)

Repo: https://github.com/ChrisLee1901/floodlens

## Đang ở đâu

**Phase 1 xong:** `floodlens run --area <vùng> --since <ngày> [--until <ngày>]` ra `runs/live/<lượt>/{mask.tif,pass.json}` (lúc đó bằng `change_rule`; từ Phase 2B bằng model trong `models/production.json`, `change_rule` là đường lùi). Phase 0: `docs/adr/0001-kha-thi.md`. Hình chạy thật: `docs/images/phase1-quang-nam-20251102.png`.

## Phase 2 xong (2026-12-31)

v1 = `unet-r18-v1` (INT8), release `model-unet-r18-v1`; chưa từng chạy thật (bản đồ chạy thật vẫn là `change_rule` cho tới v2). Số và giới hạn: `docs/model-card-v1.md`, `docs/ablation.md`.

## Phase 2B xong (2027-01-02)

v2 = `floodlens-v2` (INT8, thêm thống kê ảnh nhiều ngày, ngưỡng lũ 0,30), release `model-floodlens-v2`. Số và giới hạn: `docs/model-card.md`, `docs/experiments.md`. v2 là model đầu tiên chạy thật, thay `change_rule` kèm các luật (bản này chưa được chấm trên `vn_dev`, chỉ có `change_rule` thô 0,276). v2 qua luật chặn khi so với v1 với hậu xử lý lúc phát hành (ADR 0017), thấp hơn v1 quyết định thô trên `vn_dev`.

## Làm tiếp

1. Phase 3; Phase 4 chạy song song được. Task 4.1 đã làm một phần trên Phase 2B (`run_pass(..., model)`, ONNX, fallback `model_missing`/`aux_missing`).
2. Trước khi chạy thật hàng tháng: dựng thống kê nhiều ngày cho mỗi tháng mới (`probe.yml`, input `stats_months`; đã có tới 2027-01). Thiếu thì v2 lùi về `change_rule`. Phase 6 phải tự động hóa.
3. **Chặn công bố bản đồ v2** (Phase 5/6): v2 báo nước đọng là nước mới trước 20/12. ADR 0018 đưa luật `rule_disagreement` vào `run_pass`, kiểm trên `val` đạt (25% gắn cờ nhầm) nhưng trên thu 2023 **không đạt** (bắt được 8/22 lượt nghi vấn). Còn chờ chủ repo chọn hướng tiếp; đề xuất: giữ v2 không công bố, làm Phase 3, trước tag `protocol-v1` viết ADR ghi rằng đạt Phase 3 không gỡ chặn này và chốt trước một phép thử công bố trên dữ liệu chưa dùng, có tham chiếu ngoài GFM.
4. Mặt nạ đã đăng cho 4 vùng, năm 2025-2027. File năm sau phải đăng trước 1/12 (ADR 0012).

## Việc nhỏ còn nợ (không chặn)

- `kaggle/src/evaluate.py` (chỉ cho v1) ghi cứng mục đích mở `vn_dev` là "Phase 2: ... single look". Phase 2B dùng `evaluate_v2.py`, ghi đúng mục đích của nó; chỉ phải sửa nếu chạy lại `evaluate.py`.
- Khóa cache reference JSON thiếu `DARK_VH`; `evaluate.py` log tiêu chí 5 chưa nhắc ADR 0011.
- Chưa đo tốc độ INT8 trên trình duyệt thật.
- `run_pass`: lượt chỉ phủ vài % vẫn ra số (ví dụ 0,8 km², `low_confidence`, phủ 5%), có thể là 0,0. Định sàn phủ trước khi làm web (Task 5.2).
- `permanent_km2` gồm cả biển trong khung (Quảng Nam 329 km²): đừng hiện như diện tích sông hồ.
- `floodlens run`: lỗi STAC ở bước liệt kê lượt ra traceback; `context.load` chạy sau khi đọc ảnh nên thiếu mặt nạ thì tốn công đọc.
