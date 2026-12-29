# 0005. Lọc ngày mùa khô bằng GFM: bỏ vùng GFM không xét

Ngày: 2026-12-29. Trạng thái: chấp nhận. Quyết định **trước khi chạy bất kỳ dự đoán nào**.

## Bối cảnh

Lớp `ensemble_flood_extent` ghi 0 ("không ngập") cả ở nơi `exclusion_mask` = 1, tức nơi GFM không hề xét. Bản đầu vì vậy đếm 49-58% diện tích chưa xét là "đã xét, khô", và chia tỉ lệ ngập cho mẫu số quá lớn.

## Quyết định

- Điểm ảnh bị loại trừ tính là 255 (không xét). Tỉ lệ ngập = điểm GFM báo lũ ÷ điểm GFM có xét.
- Ngưỡng giữ nguyên: trên 0,5% thì bỏ lượt. Ngưỡng này viết vào code trước lần đầu xem tỉ lệ ngập của bất kỳ lượt mùa khô nào; không đổi sau khi sửa cách tính.
- Sàn 50% áp cho dải quét GFM (phần lưới mà lớp có dữ liệu), không áp cho phần được xét: sau khi bỏ vùng loại trừ, GFM chỉ xét 30-41% dải quét, nên sàn đó sẽ loại mọi lượt.
- Chỉ lỗi "GFM không có item" được phép bỏ qua một ngày; lỗi khác dừng chương trình.

## Hệ quả

`le-thuy` đổi hai lượt: 2025-01-17 (1,41%) thành 2025-01-25, và 2026-01-20 (1,24%) thành 2026-01-30. Lượt bị loại ghi ở `data/dry_rejected.csv`.

## Rủi ro

- GFM vừa lọc ngày vừa là một baseline, nên `dry_fp` (nhất là của GFM) nhiều khả năng lạc quan. Phải ghi cạnh số khi công bố.
- GFM không xét khoảng 60-70% dải quét, nên lũ ở vùng đó không bị phát hiện.
