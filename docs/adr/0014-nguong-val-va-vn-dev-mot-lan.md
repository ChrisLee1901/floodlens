# 0014. Ngưỡng `change_rule` từ toàn bộ `val`, `vn_dev` mở một lần ở Phase 2

Ngày: 2026-12-30. Trạng thái: chấp nhận. Quyết định **trước khi** có kết quả sweep trên toàn bộ `val` và trước khi train v1. Ngưỡng cũ và điểm của nó đã được xem.

## Bối cảnh

- `change_rule` đang dùng `vh_max = -19`, `drop_min = 3`, sweep trên 94 tile `val` (flood IoU gộp 0,3736). Phase 2 dựng toàn bộ `val` và sweep lại.
- File INT8 chỉ có ở Task 2.4, nên bước "đo `vn_dev` một lần cho v1" không làm được ở Task 2.3.

## Quyết định

- Ngưỡng từ sweep trên toàn bộ `val` thay -19/3, **ra bao nhiêu cũng lấy**, kể cả khi baseline yếu đi hoặc mạnh lên. Commit `configs/baseline.toml` sau khi dựng dữ liệu xong.
- `vn_dev` mở để chấm **đúng một lần**, ở cuối `evaluate`, sau khi đã chọn v1 và bậc INT8 bằng `val`: FP32, INT8 đã chọn, `change_rule`, Otsu và GFM chấm chung. Dòng mà notebook `data` ghi vào `experiments/dev_uses.csv` khi dựng tile không tính điểm nên không phải lần này.
- `vn_dev` chỉ được loại, không được chọn.
- INT8 bắt đầu từ `per_channel` (bản theo tensor đã bỏ, ADR 0009), rồi `head_fp32`. Lấy bậc **đầu tiên** mất tối đa 0,01 flood IoU gộp trên `val`; báo thêm mức mất `val_macro`. Không bậc nào đạt thì dừng trước `vn_dev`; đổi sang encoder nhỏ hơn là một lượt train mới.
- INT8 đã chọn mất quá 0,01 trên `vn_dev`: công bố số đó, **không** thử bậc khác trên `vn_dev`, chỉ phát hành FP32 dạng file, không dùng làm model chạy thật.

## Hệ quả

- Bản đồ `change_rule` chạy thật đổi theo ngưỡng mới. Các file `experiments/*.json` cũ giữ ngưỡng cũ; `dry_fp` đã công bố của `change_rule` đo lại bằng `scripts/probe_rice.py`.
- README ghi rõ ngưỡng đã đổi sau khi xem kết quả của ngưỡng cũ (luật cứng 4).
- Thay cho luật ở ADR 0009 (bậc trượt trên `vn_dev` thì đi tiếp bậc sau): từ Phase 2 không đi tiếp.

## Rủi ro

- INT8 trượt trên `vn_dev` thì v1 không có bản INT8 chạy thật, dù bậc còn lại có thể đạt.
- `vn_dev` chỉ có một sự kiện (ADR 0007), nên đạt ở đây không bảo đảm cho sự kiện khác.
