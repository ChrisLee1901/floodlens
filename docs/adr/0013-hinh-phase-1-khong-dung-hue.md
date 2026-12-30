# 0013. Hình kiểm mắt của Phase 1 lấy ở Quảng Nam, không lấy ở Huế

Ngày: 2026-12-30. Trạng thái: chấp nhận.

## Bối cảnh

Task 1.4 ghi "chạy thật cho `hue`, xem ảnh mask bằng mắt, lưu một hình". 15/25 ô `vn_test` nằm trong vùng `hue`, và lượt 07/11/2025 là ảnh của sự kiện EMSR848. Luật cứng 3 cấm vẽ trên `vn_test` trước Task 3.2.

## Quyết định

Hình xem bằng mắt và lưu ở `docs/images/` lấy từ `quang-nam` (0 ô chồng `vn_test`).

## Đã lỡ làm trước khi quyết định

Lệnh ở dòng "Xong khi" đã chạy một lần cho `hue` ngày 07/11/2025: ra `ok`, 151,2 km² nước mới (`change_rule`), phủ 100%. Không đọc nhãn, không tính điểm, không mở hay vẽ mask. Ngưỡng và model không đổi theo số này.
