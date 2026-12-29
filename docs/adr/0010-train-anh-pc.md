# 0010. Dựng `train` và `val` từ điểm ảnh Planetary Computer, giữ nhãn GEOID

Ngày: 2026-12-29. Trạng thái: chấp nhận. Quyết định **sau** khi thấy độ lệch của tiêu chí 1, điểm `vn_dev` đầu tiên và phép thử trên `val` dưới đây; **trước** khi dựng lại dữ liệu, dò lại baseline, train lại hay chấm bất kỳ điểm nào của model mới.

## Bối cảnh

Trên cùng lượt bay, ảnh Planetary Computer (PC) cao hơn GEOID `s1rtc` +0,60 dB (VV) và +1,31 dB (VH), nên tiêu chí 1 ra ADJUST. Độ lệch không đều: trên mặt nước tối là 4-6 dB. Nguyên nhân: ảnh PC còn nhiễu nhiệt, ảnh GEOID đã khử. Trên thang tuyến tính, VH của PC ≈ 1,05 × GEOID + một nền nhiễu khoảng -26 dB. Model học nước tối của GEOID nên bỏ sót nước trên ảnh chạy thật.

Phép thử trên 21 tile `val`, flood IoU của model thử (FP32):

| Ảnh đầu vào | Flood IoU |
|---|---|
| GEOID | 0,683 |
| PC, không chỉnh | 0,573 |
| PC, trừ một hằng số | 0,601 |
| PC, khớp phân vị | 0,662 |
| `change_rule` dò lại ngưỡng trên PC | 0,428 |

## Quyết định

- `train`, `val` và phép dò `change_rule` dùng điểm ảnh PC, nhãn GEOID. Cặp ảnh là đúng hai lượt bay của GEOID, không qua `pick_reference`. Điểm hợp lệ tính theo ảnh PC.
- Tile không có lượt đó trên PC, hoặc ghép từ nhiều quỹ đạo, thì bỏ và ghi số lượng. Không lấy điểm ảnh GEOID thay vào. Lỗi mạng không được tính là thiếu ảnh: đọc lại, không được thì dừng.
- Cách này **thay** cho "cộng hiệu chỉnh cố định" ở ô ADJUST của tiêu chí 1, vì hằng số chỉ lấy lại được một phần nhỏ.
- `splits.csv`, trung bình và độ lệch chuẩn khi chuẩn hóa, và mọi ngưỡng khác giữ nguyên.

## Tiêu chí 1

Vẫn ghi là **ADJUST** với số đã đo. Không đo lại được: train và chạy thật giờ cùng một nguồn ảnh nên độ lệch bằng 0 do cách dựng, không phải bằng chứng là đạt.

## Cổng cho model mới

So model cũ (FP32 ở Release `model-probe-v0`) với model mới (FP32) trên cùng các tile `val` dựng từ PC: hiệu flood IoU gộp, bootstrap theo cặp, lấy mẫu lại theo **sự kiện**. Đạt khi cận dưới khoảng 95% > 0. Trượt thì không mở `vn_dev`, và phương án dự phòng là khớp phân vị PC về GEOID, ước lượng trên `train`.

## Rủi ro

- Cổng lạc quan cho model mới: chính `val` này chọn epoch của nó, và nó học đúng loại ảnh đang chấm.
- `vn_dev` đã được xem một lần và là một phần lý do của quyết định này, nên điểm lần hai không còn là phép thử mới. Phải công bố cả hai lần.
- Ít dữ liệu hơn: ước tính khoảng 405/500 tile `train` và 90/100 tile `val`. Tile bị bỏ không ngẫu nhiên (theo sự kiện và theo cách GEOID ghép ảnh). Điểm `val` mới không so được với điểm cũ (0,609 trên 100 tile GEOID).
- Nhiễu nền vẫn còn: nước tối dưới khoảng -26 dB không tách được khỏi nền, nên train lại không lấy lại được toàn bộ phần đã mất.
- `dry_fp` và độ mất điểm INT8 của model cũ không dùng cho model mới; phải đo lại.

## Bổ sung sau review (trước khi có điểm số mới)

- **Cặp ảnh vẫn khác lúc chạy thật:** theo catalog, chỉ 63/481 tile `train` và 19/94 tile `val` (S1A/B) có ảnh "trước" cùng quỹ đạo cách 12-60 ngày như `vn_dev` và lúc chạy thật; khoảng 60% là khác quỹ đạo. Ảnh PC sửa được phần đo lường, không sửa được phần này, nên qua cổng `val` không dự đoán được kết quả `vn_dev`.
- **Lệch hình học:** ảnh PC thường lệch 1-2 px (tối đa khoảng 3) so với ảnh GEOID, thay đổi theo lượt bay. Nhãn trên dải lũ mảnh sẽ lệch nhẹ. Nhiễu nhiệt không phải nguyên nhân duy nhất.
- **Số chưa tái lập được từ repo:** 0,601, 0,662 và 0,428 trong bảng ở trên đo bằng script tạm, không có trong repo. Chỉ 0,573 và 0,682 được một lần đo lại độc lập xác nhận.
- Cổng tính trên 25 sự kiện nên khoảng tin cậy có thể rộng: trượt cổng có thể chỉ là "chưa chứng minh được", không phải "tệ hơn".
