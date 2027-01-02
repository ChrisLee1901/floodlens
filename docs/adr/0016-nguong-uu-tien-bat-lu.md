# ADR 0016: chọn ngưỡng lũ nghiêng về bắt lũ (F-beta, β² = 2)

Ngày: 2027-01-01. Chủ repo chọn phương án B. Quyết định trước khi mở đường precision/recall theo ngưỡng của model I1 hoặc model sau nó.

## Đã thấy gì trước khi quyết

- `val` ở argmax: v1 precision 0,589, recall 0,642; I1 precision 0,673, recall 0,600 (gộp mọi pixel).
- Ngưỡng tốt nhất theo IoU của v1: từng activation (`diagnose`) và một giá trị chung 0,47 (chỉ hơn argmax 0,001 `val_macro`).

Vì vậy đây là đổi sau khi đã xem một phần kết quả, và README ghi rõ (luật cứng 4).

## Quyết định

Chỉ áp dụng cho việc chọn **ngưỡng lũ** ở Task 2B.6. Luật giữ/bỏ model và ý thí nghiệm vẫn theo `val_macro` như cũ.

1. Mục tiêu: F-beta lớp lũ với β² = 2, trung bình theo activation (cùng tập activation được tính trong `val_macro`), tính trên quyết định thô, chưa hậu xử lý. Ở điểm hiện tại, mức này chấp nhận khoảng 4 pixel báo nhầm để tìm thêm 1 pixel lũ (IoU: khoảng 2).
2. Xác suất của bản INT8 cuối, hiệu chỉnh bằng một nhiệt độ; ngưỡng trong 0,30-0,70, bước 0,05.
3. Bỏ một activation ra: dò nhiệt độ và ngưỡng trên các activation còn lại, chấm activation bị bỏ, xoay vòng hết.
4. Dùng ngưỡng mới khi đủ cả hai, so với argmax trên phần chấm bị bỏ: F-beta tăng và cận dưới bootstrap cặp 90% theo activation > 0; `val_macro` giảm không quá 0,01. Không đủ thì giữ argmax.
5. Đạt thì dò lại trên toàn bộ `val` để lấy ngưỡng cuối, báo cả độ phân tán của ngưỡng qua các vòng.
6. Cổng báo nhầm giữ nguyên luật 4: `dry_fp_raw` ở ngưỡng mới qua `verdict` so với argmax của cùng model (thêm tối đa 1 điểm %). Trượt thì dùng argmax, không thử ngưỡng khác.

Mục 3-4 thay cách chia 5 nhóm và mức bật +0,005 của plan, riêng cho ngưỡng. Các tham số hậu xử lý khác dò sau, ở ngưỡng đã chọn, theo plan.

## Giới hạn

`val` không có sự kiện Việt Nam nên không đảm bảo được mức đánh đổi này giữ nguyên ở Việt Nam. `vn_dev` chỉ để chặn bản tệ hơn; `vn_test` vẫn khóa và không dùng để chỉnh.
