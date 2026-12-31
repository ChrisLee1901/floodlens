# 0015. I1 được thiếu tối đa 5% tile ở `train`

Ngày: 2026-12-31. Trạng thái: chấp nhận (chủ repo quyết). Quyết định **trước khi** có bất kỳ điểm nào của I1, nhưng **sau khi** đã đếm độ phủ dữ liệu.

## Bối cảnh

- Task 2B.2: ý thiếu quá 2% tile ở `train` hoặc 10% ở `val` thì bỏ.
- Đếm trên danh mục Planetary Computer: I1 (thống kê nhiều ngày cùng quỹ đạo) thiếu 71/2.555 tile `train` (2,78%), 23/851 tile sàng lọc (2,70%), 0/620 tile `val`. 68 trong 71 tile không có lượt nào trước đó trên quỹ đạo ấy, nên không lấp được.

## Quyết định

- Riêng I1, riêng `train`: giới hạn là **5%**. `val` giữ 10%, các ý khác giữ 2%.
- Cách chấm không đổi: tile thiếu ở `train` chỉ bỏ ở phía ý mới, mốc `M0` vẫn train đủ.

## Hệ quả

- I1 được sàng lọc; E3 còn khả năng chạy.
- README ghi rõ giới hạn này đã nới sau khi xem số tile thiếu.

## Rủi ro

- Đây là sửa một luật đã chốt. Tile thiếu làm I1 có ít dữ liệu hơn `M0`, nên khó làm I1 được giữ nhầm, nhưng tile thiếu không ngẫu nhiên (sự kiện đầu đời Sentinel-1), nên `train` của I1 nghiêng về các năm sau.
