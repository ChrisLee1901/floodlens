# 0008. Tile `vn_dev` thiếu lát ảnh trên Planetary Computer

Ngày: 2026-12-29. Trạng thái: chấp nhận. Quyết định **trước khi có bất kỳ điểm nào** trên `vn_dev`.

## Bối cảnh

Planetary Computer không có lát `S1A ..._20240912T225139_..._06CAF6` mà GEOID dùng làm ảnh sau. Trong 51 tile của danh mục, 4 tile (EMSR754-8-0 tới 8-3) chỉ dùng lát đó. 3 tile (EMSR754-9-0, 9-3, 9-6) dùng cả lát đó và lát liền trước, cùng lượt bay; bản đầu loại nhầm chúng với lý do "trộn hai lượt bay".

## Quyết định

- Chỉ loại vì trộn lượt khi các ảnh nguồn thuộc hơn một quỹ đạo tuyệt đối. Lát thiếu của cùng lượt là khoảng trống: không có dữ liệu, không phương pháp nào bị chấm ở đó.
- 4 tile không có lát nào vẫn bị loại. Không lấy ảnh sau của GEOID lấp vào: cặp ảnh phải đọc đúng như chạy thật.
- EMSR754-9-6 chỉ phủ khoảng 30% nhưng vẫn giữ, vì điểm gộp theo điểm ảnh nên tile phủ ít tự có trọng số nhỏ.
- Khi công bố ghi "51 tile trong danh mục, N tile được chấm", N lấy từ `data_report.json` (tối đa 47).

## Rủi ro

- Chạy thật cũng có thể thiếu lát hoặc thiếu cả lượt. Khi đó phải là `no_data` hoặc `low_confidence`, không bao giờ hiện thành "không ngập".
- 4 tile bị loại nằm cùng một vùng, nên `vn_dev` không nói gì về vùng đó.
