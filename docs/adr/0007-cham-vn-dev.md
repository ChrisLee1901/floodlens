# 0007. Cách chấm `vn_dev` cho model thử

Ngày: 2026-12-29. Trạng thái: chấp nhận. Quyết định **trước khi có bất kỳ điểm nào** trên `vn_dev`.

## Quyết định

- Notebook `evaluate` chạy trên CPU, không dùng T4 x2, để không tốn quota GPU.
- Chấm bằng quyết định thô: lũ khi xác suất lớp lũ ≥ ngưỡng trong `configs/postprocess.toml`, không áp luật dốc, lọc cụm 0,5 ha và "nước theo mùa". Model và mọi baseline chấm như nhau, trên điểm có nhãn và đủ cả hai ảnh.
- Tiêu chí 2 dùng bản FP32; phần INT8 mất điểm đo riêng ở tiêu chí 5.

## Lý do

Các luật hậu xử lý cần lớp phụ (độ dốc, đất trồng, mặt nạ mùa) mà hiện chỉ dựng cho bốn vùng chạy thật, không phủ `vn_dev`.

## Rủi ro

- Điểm này không phải điểm của bản đồ sau hậu xử lý; ghi rõ khi công bố.
- Khoảng tin cậy bootstrap lấy mẫu lại theo tile, nhưng mọi tile được chấm (danh mục có 51, số chấm được ghi trong `data_report.json`) đều thuộc một sự kiện (EMSR754) và nhiều tile nằm cạnh nhau, cùng lượt bay. Các tile không độc lập nên khoảng này nhiều khả năng quá hẹp, và không nói gì về sự kiện khác.
