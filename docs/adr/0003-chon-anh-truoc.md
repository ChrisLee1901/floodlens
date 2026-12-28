# 0003. Chọn ảnh "trước": chỉ so các lượt phủ gần bằng nhau

Ngày: 2026-12-29. Trạng thái: chấp nhận. Quyết định trước khi xem bất kỳ điểm nào trên `vn_dev` hay `vn_test`.

## Quyết định

Với mỗi ứng viên (cùng quỹ đạo, trước 12-60 ngày), tính trên các điểm ảnh hợp lệ của ảnh sau: độ phủ (phần ứng viên cũng có ảnh) và tỉ lệ `VH < -19 dB`. Bỏ ứng viên có độ phủ dưới 0,9 lần độ phủ của ứng viên tốt nhất; trong số còn lại lấy lượt tỉ lệ tối nhỏ nhất.

## Lý do

Một lượt chỉ sượt qua mép vùng có thể không có điểm tối nào và thắng với tư cách "khô nhất", trong khi gần như không có ảnh trước để so. So theo lượt tốt nhất, không theo ngưỡng tuyệt đối, để vùng nằm ở mép dải quét vẫn chọn được ảnh.

## Rủi ro

Một lượt khô hơn nhưng phủ 89% của lượt tốt nhất vẫn bị bỏ. Chỗ ảnh trước không phủ thì không đánh giá được thay đổi.
