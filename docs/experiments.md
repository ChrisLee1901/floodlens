# Thí nghiệm Phase 2B

Luật giữ/bỏ: `docs/superpowers/plans/phases/phase-2b-toi-uu.md`, mục "Luật thí nghiệm" (chốt 2026-12-29). Mỗi lượt một dòng trong `experiments/runs.csv`; giả thuyết ghi trước khi chạy.

## Chốt trước thí nghiệm đầu tiên (2026-12-31)

**U = 1,29 giờ phiên** (v1 `full`: 3.000 tile, 20 epoch, T4 x2). 16U = 20,6 giờ, dưới trần 40 giờ: không cắt vòng nào.

**`val_macro` tính trên 21 activation** (≥ 3 tile và ≥ 10.000 điểm ảnh lũ): EMSR258, 260, 273, 292, 359, 407, 487, 501, 639, 659, 664, 696, 755, 756, 762, 763, 771, 772, 779, 850, 856. Không tính: EMSR488, 721, 843, 855. Danh sách này giữ nguyên cho mọi phép so.

**Khoảng tin cậy** bootstrap theo activation chỉ đo dao động giữa các trận lũ, không đo dao động do seed (mọi model chỉ train 1 seed). Mức tăng thật +0,02 vẫn có thể bị bỏ.

## Cách hiểu luật (quyết trước khi có số)

- Mọi lượt của Phase 2B chấm ở **epoch cuối, trọng số EMA**. v1 không đổi: epoch tốt nhất của nó là epoch 20 (0,37756).
- Mốc `M0` hiện tại là v1 chấm ngay trong lượt train (bốn ô 512, argmax, FP32): `experiments/val/v1.json`. Không trộn với số của notebook `evaluate` (cửa sổ chồng nhau).
- Đường học: N tile đầu theo `rank` (750, 1.500, 3.000 = v1; thêm 1.000 là mốc sàng lọc), cùng 128 tile `dry_train`, 20 epoch. Ít tile hơn cũng là ít bước hơn, nên đường học **nghiêng về phía "thêm dữ liệu có ích"**. Nó chỉ để bật E1; E1 được xét ở cùng số bước. Số tile dùng được (còn lại sau khi bỏ tile thiếu ảnh) cho 750/1.000/1.500/3.000 là 643/851/1.269/2.555.
- Sàng lọc và đường học chạy một GPU; xác nhận chạy hai GPU như v1.
- `dry_fp_raw` không loại ý ở bước sàng lọc (luật 2 chỉ có "tối đa 2 ý và > 0"); nó được xét ở bước xác nhận (luật 4), FP32 so với FP32.

## Lệch so với plan

- Lớp phủ đất và độ dốc cho `val` đọc từ Planetary Computer, giống lúc chạy thật, không dùng DEM của GEOID. Trên 4 tile: hai nguồn DEM cho mặt nạ "dốc > 5°" trùng nhau 97,8-99,5% điểm ảnh.

## 2B.1: đường học

Đợt `sweep` đầu (commit `203fc5e`, 1,33 giờ phiên, [notebook](https://www.kaggle.com/code/danhthin/floodlens-sweep-a)). Ma trận từng tile: `experiments/val/`.

| Tile xin | Tile dùng được | `val_macro` |
|---|---|---|
| 750 | 643 | 0,3594 |
| 1.000 (mốc sàng lọc) | 851 | 0,3627 |
| 1.500 | 1.269 | 0,3671 |
| 3.000 (v1) | 2.555 | 0,3776 |

Từ 1.500 lên 3.000: +0,0104 (khoảng 90% theo activation: +0,0048 đến +0,0161), vượt ngưỡng 0,010 nên **bật E1** (6.000 tile). Sát ngưỡng, và như ghi ở trên, phép so này nghiêng về phía "thêm dữ liệu có ích" vì ít tile cũng là ít bước.
