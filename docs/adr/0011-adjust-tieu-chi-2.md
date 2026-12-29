# 0011. ADJUST cho tiêu chí 2: train lại một lần với 1.500 tile và `dry_train`

Ngày: 2026-12-29. Trạng thái: chấp nhận. Viết **sau** khi thấy điểm `vn_dev` của model v1, **trước** khi dựng dữ liệu, train hay chấm model của lần này.

## Bối cảnh

Model v1 (FP32) trừ `change_rule` trên `vn_dev` là +0,029958507, khoảng 95% [-0,0098; +0,0609]. Ngưỡng GO là ≥ +0,03, nên tiêu chí 2 ra **ADJUST**. Không làm tròn. Lần train lại của ADR 0010 là cách sửa tiêu chí 1, không phải lần ADJUST của tiêu chí 2.

## Quyết định (cố định trước khi chạy)

- `train`: 1.500 tile **yêu cầu**, theo `rank` của `data/splits.csv` (ước tính dùng được khoảng 1.280). Thêm `dry_train`: mọi cửa sổ 1024 px của 8 lượt đã khóa trong `data/dry_passes.csv`, bỏ cửa sổ giao `vn_test`; điểm ảnh PC, nhãn theo `floodlens.dry.label`.
- Giữ nguyên: 94 tile `val`, seed 0, 60 epoch, batch 16, crop 512, 4 crop mỗi tile, lr 0,001, encoder ImageNet, epoch chọn theo flood IoU trên `val`.
- `change_rule` giữ -19/3 (dò trên đúng 94 tile `val` này).
- Cổng trong `evaluate` (hơn model v0 trên `val`) giữ nguyên, chỉ để bắt lỗi dựng dữ liệu hay train.
- `vn_dev` mở cho tiêu chí 2 và 5, ghi vào `experiments/dev_uses.csv`. Model FP32 quyết định tiêu chí 2.
- Đo lại tiêu chí 3 và 5 trên model mới.

## Cách phân xử

| Model trừ `change_rule` trên `vn_dev` | Kết quả |
|---|---|
| ≥ +0,03 | GO |
| từ 0 đến dưới +0,03 | ADJUST thành công, sang Phase 1 |
| < 0 | NO-GO: dừng, hỏi chủ repo |

Đúng một lần train; không chạy thêm để tìm số đẹp hơn. Phiên Kaggle bị ngắt thì chạy tiếp từ checkpoint.

## Chi phí và rủi ro

- Đã dùng 2,08 giờ GPU trong trần 6 giờ của Phase 0; lần này ước tính khoảng 3 giờ. 0 USD.
- Đây là lần xem `vn_dev` thứ ba, trên một sự kiện duy nhất: điểm này không còn là phép thử mới. Công bố cả ba lần.
- `dry_train` có thể làm giảm recall.
