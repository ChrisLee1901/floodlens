# 0002. Lọc tile train gần như không có nhãn

Ngày: 2026-12-29. Trạng thái: chấp nhận. Quyết định trước mọi lần train và trước khi công bố split.

## Quyết định

Tile chỉ được vào `train` khi `valid_proportion` trung bình trên 16 chip không chồng nhau (`data_tiles_s256_st128.csv`, `s1rtc` ảnh sau, `x` và `y` chia hết cho 256) ≥ 0,10. Tile bị loại ghi `dropped`, lý do `low_valid_label`. Cách gộp activation, chọn `val` và các tập Việt Nam không đổi.

## Lý do

Trong 3.000 tile train cũ có 412 tile có dưới 10% nhãn dùng được. Chúng chỉ giữ 0,9% nước của cả tập train (tổng `positive_proportion`), nên tốn lượt train mà gần như không dạy được gì.

## Rủi ro

`train` sạch hơn ảnh dùng thật một chút, và không còn giống `val` (không lọc). Code train nên cắt lại ô ngẫu nhiên khi ô đó có quá ít nhãn hợp lệ.
