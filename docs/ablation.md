# Ablation v1: ảnh "trước" và `dry_train` đáng giá bao nhiêu

U-Net ResNet18, 20 epoch, seed 0, T4 x2, commit `b5b2003`, notebook [floodlens-train-a](https://www.kaggle.com/code/danhthin/floodlens-train-a).

| Lượt | Cấu hình | `val_macro` | flood IoU `val` | `dry_fp_raw` | `dry_fp_final` | Giờ GPU |
|---|---|---|---|---|---|---|
| A `full` | trước + sau, có `dry_train` | 0,378 | 0,443 | **0,54%** | **0,06%** | 1,29 |
| B `post_only` | chỉ ảnh sau | 0,314 | 0,388 | 2,70% | 0,34% | 1,27 |
| C `no_dry` | trước + sau, không `dry_train` | 0,382 | 0,453 | 4,49% | 0,63% | 1,21 |

Baseline trên cùng ảnh mùa khô:

| Phương pháp | `dry_fp_raw` | `dry_fp_final` |
|---|---|---|
| `change_rule` | 19,34% | 2,80% |
| Otsu | 29,56% | 5,16% |
| GFM (chỉ trên pixel GFM có đánh giá) | 0,21% | 0,05% |

Trên đúng tập pixel của GFM: `full` 0,61% / 0,07%, `post_only` 2,98% / 0,37%, `no_dry` 5,02% / 0,69%. **Gộp cả 8 lượt, GFM báo nhầm ít hơn cả ba model.** Riêng Huế thì `full` thấp hơn GFM (0,052% so với 0,226%).

`dry_fp` là tỉ lệ pixel ruộng bị báo ngập trên 8 lượt ảnh mùa khô của `dry_eval`, đã trừ nước thường xuyên; `raw` là sau luật độ dốc và 0,5 ha, `final` là thêm luật mùa vụ. Số chi tiết: [`experiments/dry_fp-v1-candidates.json`](../experiments/dry_fp-v1-candidates.json).

## Chọn v1: `full`

Luật chốt 2026-12-29, trước khi có số:

1. Loại bản có `dry_fp_raw` > 5%. Không bản nào bị loại.
2. `val_macro` cao nhất là `no_dry` (0,382). `full` kém 0,005, dưới 0,01 nên ngang điểm. `post_only` kém 0,068, loại.
3. Giữa hai bản ngang điểm, lấy `dry_fp_raw` thấp nhất: `full`.

## Đọc số này thế nào

- Đây không phải phép thử sạch: `dry_train` lấy ở `quang-nam`, `quang-ngai`, `le-thuy` năm 2025, và 6 trên 8 lượt `dry_eval` là chính ba vùng đó năm 2026. Ở Huế (không train) `dry_fp_raw` là: `full` 0,047%, `no_dry` 0,492%, `post_only` 2,449%, nên kết luận vẫn giữ.
- `dry_fp_raw` này cũng là số đã dùng để gỡ hoà giữa `full` và `no_dry`.
- GFM vừa lọc ngày mùa khô vừa là baseline, nên `dry_fp` (nhất là của GFM) nhiều khả năng lạc quan (ADR 0005).
- Ảnh "trước" đáng giá: bỏ đi thì `val_macro` giảm 0,064 và `dry_fp_raw` gấp 5 lần.
- `dry_train` (128 tile) không đổi `val_macro` đáng kể nhưng giảm `dry_fp_raw` khoảng 8 lần.
- Mỗi cấu hình chỉ chạy một seed. Chênh lệch nhỏ (như 0,005 giữa A và C) có thể chỉ do seed.
- `val_macro` là epoch tốt nhất trong 20 trên chính tập `val`, nên lạc quan, như nhau cho cả ba.
- Không so được với probe của Phase 0: tập `val` khác.
- `val` không có tile nào của Việt Nam. `vn_test`: chưa mở.
