# 0009. Thang INT8 sau khi bản theo tensor trượt trên `vn_dev`

Ngày: 2026-12-29. Trạng thái: chấp nhận. Quyết định **sau** khi thấy kết quả bản INT8 theo tensor, **trước** khi đo hai bản dưới đây.

## Bối cảnh

INT8 theo tensor mất 0,0023 flood IoU trên `val` nhưng 0,0155 trên `vn_dev` (khoảng tin cậy 0,004 tới 0,027), vượt ngưỡng 0,01 của tiêu chí 5. Kết quả gốc giữ ở `experiments/int8-per-tensor/`.

## Quyết định

- Ngưỡng 0,01, model FP32 và ngưỡng phân loại giữ nguyên. Đi tiếp thang đã ghi sẵn trong plan (Task 0.5): INT8 theo kênh, rồi INT8 theo kênh nhưng để khối cuối của decoder và lớp đầu ra ở FP32, rồi mới tới encoder nhỏ hơn.
- Báo độ mất điểm trên `val` cho cả hai bản. Lấy bản **đầu tiên** mất tối đa 0,01 trên `val` và sau đó trên `vn_dev`. Bản trượt `val` thì không mở `vn_dev`; đã có bản đạt thì dừng. `vn_dev` chỉ để chặn, không dùng để so hai bản cùng đạt.
- Mỗi lần mở ghi một dòng vào `experiments/dev_uses.csv`.

## Rủi ro

- Thử thêm bản trên cùng `vn_dev` tới khi đạt làm số mất điểm của bản đạt có phần lạc quan. Khi công bố phải kèm cả các bản đã trượt.
- Độ mất trên `val` không báo trước được độ mất trên `vn_dev` ở lần đầu, nên các sự kiện khác cũng có thể mất nhiều hơn.
