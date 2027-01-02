# ADR 0017: Suy luận, hậu xử lý và phát hành v2 (Task 2B.6, 2B.7)

Ngày: 2027-01-01. Chốt trước khi đo bất kỳ số nào của INT8 `i1_full`, chưa mở `vn_dev`, chưa vẽ đường ngưỡng nào.

## Vì sao cần

Code và plan lệch nhau ở vài chỗ mà nếu để tới lúc có số mới quyết thì sẽ thành chọn theo kết quả.

## Quyết định

**Ngưỡng**
- `flood_threshold` không có trong cấu hình nghĩa là argmax 3 lớp. Code hiện chỉ biết ngưỡng (0,5 chặt hơn argmax), còn ADR 0016 lấy argmax làm mốc và đường lui.
- `dry_fp_raw` mốc của cổng đo lại trên INT8 ở argmax. Số 0,078% đã công bố đo trên FP32 ở 0,5.
- Cổng ngưỡng chỉ dùng phần `dry_fp` của `verdict()`, không dùng phần +0,01 `val_macro`.
- Bootstrap cho F-beta chạy trên chênh lệch theo từng activation để riêng.
- Nhiệt độ: p^(1/T) rồi chuẩn hóa lại, sau khi ghép cửa sổ. Lưới 0,5-3,0 bước 0,05, cực tiểu NLL trung bình theo activation trên 21 activation được tính. Lưu trong `postprocess` của model; trình duyệt làm giống vậy. Hai ngưỡng bằng điểm thì lấy ngưỡng gần 0,5.
- Xác suất lưu float16, không dùng uint8 (mất đuôi cần cho NLL).

**Suy luận**
- Thứ tự: chồng cửa sổ, rồi lật/xoay (cả hai trên argmax thô), khóa lại, rồi ADR 0016, rồi hậu xử lý.
- Chồng cửa sổ 64 / 128 / 256 đo trên tile `val` 1024 x 1024; giữ 64 trừ khi trung bình 5 nhóm tăng ≥ 0,005.
- INT8 được mất tối đa 0,01 `val_macro` so với FP32. Đối chứng FP32 phải ra 0,4132 ± 0,001 theo cách cắt 4 phần tư, không thì dừng. Bản phát hành là đúng file đã dò.

**Hậu xử lý**
- 5 nhóm: activation được tính xếp theo tên, chia theo thứ tự mod 5; điểm là trung bình 21 giá trị để riêng.
- Bật một luật khi `val_macro` của bản đồ cuối tăng ≥ 0,005, F-beta không giảm, và qua cổng `dry_fp`.
- Ngưỡng kép: hạt = ngưỡng đã chọn, lan = hạt - 0,10 hoặc - 0,20; bỏ qua nếu đang dùng argmax.
- Lọc dốc 5° và cụm nhỏ 0,5 ha giữ nguyên trừ khi phương án khác tăng ≥ 0,005: `dry_fp_raw` được định nghĩa sau hai luật này. Điều này thay câu "luật không giúp thì xóa" cho riêng hai luật đó.

**`vn_dev`**
- Một lượt mở có điểm: v1 INT8 (đối chứng 0,3587), v2 FP32, v2 INT8 argmax, v2 INT8 đã dò. Thang cố định: đã dò → argmax → v1; chặn bản thấp hơn v1 quá 0,02. INT8 thấp hơn FP32 quá 0,01 thì không đưa ra chạy thật (ADR 0014). Chạy lại sau khi hỏng tính là một lượt mở nữa, tối đa 3.

**Đường chạy thật**
- Task 4.1 chỉ làm phần 2B.6 cần (ONNX, lùi về `change_rule` khi thiếu model hoặc thiếu lớp phụ, NaN ra 255, đo RAM và thời gian), ngay trên nhánh `phase-2b`.
- Thiếu thống kê nhiều ngày, hoặc thống kê phủ dưới 90% điểm có dữ liệu: `change_rule`, `low_confidence`, `aux_missing`.
- Chỉ chạy thử trên lượt ảnh năm 2026: lượt tháng 10-11/2025 ở Huế là nền của `vn_test`.

**Giấy phép trọng số ResNet18 ImageNet**
- smp-hub gắn nhãn `other`, nguồn là file torchvision; timm ghi bản sao của torchvision là BSD-3-Clause; torchvision nói trọng số có thể mang điều kiện của bộ dữ liệu. Ghi cả ba trong model card, chỉ nhận MIT cho phần của repo, giữ lưu ý ImageNet phi thương mại. Đây là công bố, không phải xác nhận pháp lý.

## Bổ sung (2027-01-01, sau review code, vẫn trước mọi số)

- Khi tính NLL, xác suất bị chặn dưới ở 1e-7: lưu float16 tạo ra số 0 đúng.
- Điểm ảnh model trả 255 (không có dữ liệu) bị bỏ khỏi điểm số của mọi bản được so, không tính là đúng hay sai.
- Khi model lùi về `change_rule`, dùng luật của baseline (`configs/postprocess.toml`), không dùng luật riêng của model hỏng.
- Lượt ảnh lùi vì `model_missing` hoặc `aux_missing` được Phase 6 chạy lại như `read_failed`.
- Trên `val`, "bản đồ cuối" là `seasonal_rule=False`: `val` không có sự kiện Việt Nam và không có lớp "nước theo mùa". Luật mùa giữ như luật an toàn, chưa được kiểm trên `val`.

## Bổ sung (2027-01-02, trước khi chạy `tune`)

- Sàn NLL 1e-7 áp sau khi hiệu chỉnh nhiệt độ. Hai ngưỡng bằng điểm và cách đều 0,5 thì lấy ngưỡng thấp.
- Hậu xử lý xét lần lượt: ngưỡng kép, cụm nhỏ nhất, rồi lọc dốc; mỗi luật xét trên những gì đã nhận. Trong 5 nhóm chỉ chọn giữa các phương án thay thế, và mức +0,005 đo so với giá trị đang dùng.
- Cổng `dry_fp` luôn so với INT8 argmax, để mức tăng không cộng dồn; phương án trượt cổng thì bỏ, không thử phương án kia.
- `dry_fp` chỉ đếm đất trồng, nên không thấy được báo nhầm ở sườn đồi khi tắt lọc dốc hoặc hạ cụm nhỏ nhất. Giữ luật như đã chốt; nếu luật nào trong hai luật đó đổi thì model card ghi giới hạn này.
- Bậc "INT8 argmax" của thang `vn_dev` là đúng cấu hình `dry_fp.postprocess` trong `experiments/infer_v2-i1_full.json` (dốc 5°, cụm 0,5 ha, chồng 64, không lật/xoay, không ngưỡng, không ngưỡng kép).

## Bổ sung (2027-01-02, trước khi mở `vn_dev` cho v2, chưa có số nào của v2 trên `vn_dev`)

- Mức chặn 0,02 của luật 5 so **bản đồ đang chạy thật** của hai bản: mỗi bậc v2 với v1 INT8 qua hậu xử lý trong `models/production.json` (ngưỡng 0,5, dốc 5°, cụm 0,5 ha, nước thường xuyên; tắt luật mùa như v2). Mức 0,02 không đổi. v1 quyết định thô (0,3587, đã biết) chỉ là đối chứng, báo bên cạnh, không quyết định. Lý do: v2 đã có các luật này, so với v1 thô là trộn model với luật.
- v2 FP32 dùng cấu hình của bậc INT8 argmax. Mức mất 0,01 là FP32 trừ INT8 argmax, kể cả khi bậc đã dò được chọn: nó đo riêng lượng tử.
- Lỗi mạng sau khi mở: đọc lại trong cùng phiên tới gần hết giờ. Vẫn hỏng thì tự chạy thêm đúng một phiên, ghi và tính là một lượt mở. Không số nào của v2 được tính trước khi đọc đủ lớp.
- Đã có kết quả thì không mở lại. Dùng hết 3 lượt mà chưa có kết quả thì giữ v1.
- Lỗi xảy ra sau khi đã lưu ma trận nhầm lẫn từng tile: tính tiếp từ file đó, không mở lại.

## Bổ sung (2027-01-02, đường chạy thật của v2, trước khi đo trên runner)

- Chạy thật không tự tính thống kê nhiều ngày: chỉ đọc file dựng sẵn theo vùng, quỹ đạo, tháng. Tháng chưa dựng thì lùi về `change_rule`, `aux_missing`.
- Đo thời gian và RAM của v2 trên bốn lượt tháng 12/2026 (`V2_PASSES` trong `scripts/probe_live.py`), không dùng lượt tháng 6/2026: 365 ngày nền của tháng 12/2026 bắt đầu từ 01/12/2025, nên không đọc ảnh mùa lũ 2025 của `vn_test`. Vì khác lượt ảnh nên số đo không so thẳng được với v1.

## Bổ sung (2027-01-02, sau khi đã có kết quả `vn_dev` của v2)

Tiền đề "bản đồ đang chạy thật" ở bổ sung trước là **sai** đối với v1. Trên `main`, `src/floodlens/pipeline.py` chỉ chạy `change_rule`; `models/production.json` trỏ tới v1 nhưng chưa code nào đọc để chạy. v1 chưa từng chạy thật. v2 là model đầu tiên chạy thật và thay `change_rule` kèm các luật, không thay v1.

- **Phép so giữ nguyên, không đổi:** cả hai model qua cùng loại hậu xử lý lúc phát hành, chốt ở commit `9837367` trước khi mở `vn_dev`. Tên đúng của vế kia là "v1 với hậu xử lý lúc phát hành (chưa từng chạy thật)".
- Nếu so với v1 quyết định thô (0,3587) thì v2 (0,3265) thấp hơn 0,0322, quá mức 0,02, và **đã bị chặn**.
- Bản đồ chạy thật mà v2 thay (`change_rule` kèm các luật) chưa được chấm trên `vn_dev`; chỉ có `change_rule` thô, 0,2757. Không mở lại `vn_dev` để đo.
- Không số nào và không quyết định nào đổi.
