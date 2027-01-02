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
- **`vn_dev`:** plan định mở ba lần có điểm. Lần 1 (sau 2B.2) đã bỏ qua: không mở, và lúc đó không ghi lại. Lần 2 (sau 2B.5) bị hủy vì thầy không qua cổng. Lượt duy nhất có điểm của phase là lần thứ ba, cho bản cuối (2B.6). Vì bỏ lần 1, I1 không được chặn bằng `vn_dev` trước khi các vòng sau dựng lên nó.
- **`dry_fp` của v2 dùng lượt ảnh mùa mưa 2025 ở Huế làm nền** (ghi ngày 2027-01-02, sau khi có kết quả). Thống kê nhiều ngày của `hue_20260115` dùng lượt 2025-10-23 và 2025-12-10; của `hue_20260617` dùng 2025-10-26 và 2025-12-19. Áp cho mọi lượt `dry_fp` của model đầu vào I1, gồm các cổng của v2: `dry_fp-i1_full.json`, `infer_v2-i1_full.json`, `tune-i1_full.json`. 15 trong 25 ô `vn_test` nằm trong vùng Huế. Lượt 2025-10-26 có thể là ảnh "trước" của `vn_test` (chưa kiểm); GEOID ghi trận lũ đó bắt đầu từ 2025-10-25 nên ảnh này có thể đã có nước lũ. Không dùng nhãn hay điểm nào của `vn_test`, và không train trên các lượt này.

## 2B.1: đường học

Đợt `sweep` đầu (commit `203fc5e`, 1,33 giờ phiên, [notebook](https://www.kaggle.com/code/danhthin/floodlens-sweep-a)). Ma trận từng tile: `experiments/val/`.

| Tile xin | Tile dùng được | `val_macro` |
|---|---|---|
| 750 | 643 | 0,3594 |
| 1.000 (mốc sàng lọc) | 851 | 0,3627 |
| 1.500 | 1.269 | 0,3671 |
| 3.000 (v1) | 2.555 | 0,3776 |

Từ 1.500 lên 3.000: +0,0104 (khoảng 90% theo activation: +0,0048 đến +0,0161), vượt ngưỡng 0,010 nên **bật E1** (6.000 tile). Sát ngưỡng, và như ghi ở trên, phép so này nghiêng về phía "thêm dữ liệu có ích" vì ít tile cũng là ít bước.

## 2B.1: v1 mất điểm ở đâu

Notebook `diagnose` (commit `40dfedd`, [bản riêng tư](https://www.kaggle.com/code/danhthin/floodlens-diagnose)), số đầy đủ: `experiments/diagnose/v1.json`. Mỗi dòng là mức `val_macro` tăng thêm **nếu sửa hoàn hảo** đúng một loại lỗi. Các dòng chồng nhau nên không cộng được; dòng `edge` và `permanent` theo định nghĩa có thể làm một số trận giảm điểm.

| Loại lỗi | Tăng nếu sửa hết |
|---|---|
| Bỏ sót lũ ở chỗ radar thấy **sáng** (cây, nhà, hoặc nước đã rút) | +0,335 |
| Bỏ dải biên 2 điểm ảnh quanh vùng lũ | +0,084 |
| Bỏ sót lũ ở chỗ radar thấy **tối** (model sai) | +0,063 |
| Ngưỡng riêng cho từng trận | +0,031 (một ngưỡng chung: +0,001) |
| Báo nhầm trên đất trồng | +0,024 |
| Nước thường xuyên lấy từ nhãn | +0,007 |
| Bỏ cụm báo nhầm nhỏ hơn 0,5 ha | +0,001 (luật thật bỏ mọi cụm nhỏ: -0,000) |

Ba loại tốn điểm nhất: sót lũ ở chỗ sáng, dải biên, sót lũ ở chỗ tối. Theo bảng ý ↔ loại lỗi đã chốt trước: I1 (chỗ tối) và I4 (chỗ sáng) chạm tới ba loại này; I2 và I3 không chạm, nên xếp cuối vòng. Thứ tự này chỉ quan trọng khi phải cắt vì hết giờ; mọi ý vẫn được sàng lọc.

Số mô tả thêm, không dùng để quyết:

- Cặp ảnh cách nhau > 200 ngày: flood IoU gộp 0,41; ≤ 60 ngày (giống lúc chạy thật): 0,55.
- Đất trồng: 0,56; nước và đất ngập nước: 0,25; cây: 0,15; đô thị: 0,12. Dốc > 5°: 0,18.
- E0: trọng số thường 0,3783, EMA 0,3776. Coi như bằng nhau, giữ EMA.

## 2B.2: đo trước thời gian đọc thống kê nhiều ngày (2026-12-31)

Notebook CPU của Kaggle, 48 tile (3 nhóm 16 tile, lấy rải đều trong tile sàng lọc), mỗi tile tối đa 8 lượt ảnh cộng 2 lượt lẻ: 4,3 / 3,0 / 2,5 giây mỗi tile với 4 / 8 / 16 luồng; với 16 luồng khoảng 124 MB tải về và 5,9 MB lưu mỗi tile. 851 tile sàng lọc ước tính 0,6 giờ, xa mức 10 giờ, nên giữ 8 lượt và 16 luồng.

## 2B.2: sàng lọc I1-I4 (2026-12-31)

1.000 tile, 20 epoch, seed 0, so với `m0_screen` (0,3627) trên 620 tile `val`. Đây là sàng lọc, chưa phải kết luận giữ/bỏ. I1 và I2 (hai ý tăng nhiều nhất) vào vòng xác nhận.

| Ý | val_macro | Chênh | CI90 (bootstrap theo đợt) |
|---|---|---|---|
| I1 thống kê nhiều ngày | 0,3968 | +0,034 | +0,018..+0,053 |
| I2 lớp phủ WorldCover | 0,3727 | +0,010 | -0,005..+0,025 |
| I3 độ dốc, HAND | 0,3595 | -0,003 | -0,009..+0,002 |
| I4 ảnh quang học trước lũ | 0,3682 | +0,005 | -0,005..+0,017 |

Cửa sổ "trước lũ" của I1 và I4 kết thúc ở đầu tháng của ảnh sau (trừ 12 ngày), không theo ngày lũ, vì bản chạy thật không biết ngày đó. Một số ít tile có thể chứa vài lượt chụp lúc đang lũ.

## 2B.2: xác nhận I1 và I2

Đủ dữ liệu, 20 epoch, so với v1 (0,3776) trên 620 tile `val`.

| Ý | val_macro | Chênh với v1 | CI90 | dry_fp_raw |
|---|---|---|---|---|
| I1 | 0,4132 | +0,036 | +0,020..+0,054 | 0,078% |
| I2 | 0,4031 | +0,026 | +0,013..+0,040 | 0,161% |

**Không chạy bước gộp I1+I2.** Trần vòng 2B.2 là 5U = 6,45 giờ phiên, đã dùng 5,56; lượt gộp cần khoảng 1,5 giờ. Theo luật đã chốt, ý chưa xác nhận xong coi là bỏ, nên lấy ý đơn tốt nhất: I1.

**Giữ I1.** Cả ba điều kiện đạt: val_macro +0,036, cận dưới CI90 +0,020, `dry_fp_raw` 0,078% (cổng <= 1,54%; v1 0,541%).

Phép đo `dry_fp_raw` chạy trên notebook CPU của Kaggle thay vì máy cá nhân (máy thiếu RAM). v1 đo lại trong cùng lượt ra đúng 0,0054143 như trên máy (`experiments/dry_fp-i1_full.json`).

## 2B.3: kiến trúc, cổng trước khi train A1 (2027-01-01)

Đầu vào: I1 (4 + 4 kênh), tile 512, **trọng số ngẫu nhiên**, ONNX opset 17 (`dynamo=False`), INT8 tĩnh theo kênh, hiệu chỉnh bằng 4 tile nhiễu. Máy cá nhân (i5-12500H). `onnxruntime` 1.32.0 CPU 4 luồng, trung vị 10 lần; `onnxruntime-web` 1.31.1 WASM 1 luồng trên Node 24 (`scripts/wasm/bench.mjs`), trung vị 10 lần (INT8) hoặc 5 lần (FP32). Đo trên Node, chưa đo trong trình duyệt thật. A0 đo cùng lượt để so.

| Model U-Net | File FP32 / INT8 | CPU FP32 / INT8 | WASM FP32 / INT8 |
|---|---|---|---|
| A1 CPUBone-B1 | 40,9 / 11,6 MB | 289 / 229 ms | 2,03 / 1,59 s |
| A0 ResNet18 (mốc) | 57,4 / 14,5 MB | 421 / 258 ms | 3,09 / 2,11 s |

**A1 qua cổng:** INT8 11,6 MB < 25 MB; 1,59 s <= 3 s mỗi tile. ONNX FP32 lệch PyTorch tối đa 1,1e-5 ở logit. 20 nút `InstanceNormalization` (từ GroupNorm) vẫn còn trong bản INT8. Độ chính xác sau INT8 **chưa đo** (trọng số ngẫu nhiên không nói gì): đo sau lượt sàng lọc, mất quá 0,03 `val_macro` khi chưa sửa gì thì chuyển sang A1b. Số thời gian chỉ đo một đợt trên máy đang dùng, chỉ để qua cổng, không dùng cho điều kiện "nhanh hơn 20%" (điều kiện đó đo trên runner GitHub).

Trọng số pretrained, đều Apache 2.0 theo thẻ trên Hugging Face: `timm/cpubone_b1_bfrobust.r224_in1k` (`fa0ab63`), `timm/mobilenetv4_conv_medium.e500_r256_in1k` (`ad66898`). `timm==1.0.32` đã ghim sẵn có cả hai backbone, không phải đổi phiên bản.

Lượt sàng lọc `a1_screen` khác `i1_screen` đúng một chỗ là backbone.

## 2B.3: sàng lọc A1

1.000 tile, 20 epoch, đầu vào I1, so với `i1_screen` (ResNet18) trên 620 tile `val`.

| Model | val_macro | Chênh | CI90 |
|---|---|---|---|
| A0 ResNet18 | 0,3968 | | |
| A1 CPUBone-B1 | 0,3684 | -0,028 | -0,052..-0,007 |

A1 thấp hơn; giả thuyết (không thấp hơn quá 0,01) sai. Theo plan, A1 vẫn được chạy xác nhận trừ khi hỏng ở bước xuất hoặc lượng tử, nên đo chênh FP32/INT8 trước.

**INT8 của A1** (`experiments/int8_gap-a1_screen.json`, CPU Kaggle): val_macro FP32 0,3684, INT8 0,3663, mất 0,002 (giới hạn 0,03); 11,7 MB. FP32 đo lại khớp số lúc train. A1 đi tiếp vào xác nhận, không cần A1b.

**Xác nhận A1: không ra kết quả, bỏ.** Loss thành NaN từ epoch 8/20 (2 GPU, 3.000 tile); toàn bộ trọng số và EMA trong checkpoint cuối là NaN, nên `val_macro` 0,0 không phải điểm. Nguyên nhân nhiều khả năng là CPUBone không ổn định ở fp16 (chưa chứng minh). Vòng 2B.3 đã dùng 2,46/2,58 giờ nên không chạy lại; theo luật đã chốt, ý chưa xác nhận xong coi là bỏ. A1b không được train: A1 không hỏng ở bước xuất hay lượng tử. Không kết luận A1 kém hơn ở đủ dữ liệu. **Giữ ResNet18.**

## 2B.4: cách huấn luyện, chốt trước khi chạy (2027-01-01)

Mốc sàng lọc là `i1_screen` (0,3968); mốc xác nhận là `i1_full` (0,4132), bản cuối của 2B.3. Trần vòng: 2,5U = 3,22 giờ phiên.

- **E0:** đã có số từ v1 (trọng số thường 0,3783, EMA 0,3776, cùng một lượt): giữ EMA, không đo lại.
- **E1:** 3.000 tile thêm ở `data/splits_extra.csv`, nối tiếp thứ tự của `train` với trần 120 tile mỗi activation (không activation nào chạm trần, nhiều nhất là 89). Giới hạn thiếu dữ liệu tính trên cả `train` (tile cũ + tile thêm), vẫn là 5% cho thống kê nhiều ngày (ADR 0015).
- **E2:** sau epoch 5, 10, 15 chấm `train` và `dry_train` bằng trọng số EMA; từ epoch sau, 4 trong 16 crop của mỗi batch lấy từ tile có báo nhầm, xác suất theo số điểm ảnh báo nhầm. 30% của 16 là 4,8 nên lấy 4 để không vượt. Ở 10 epoch chỉ chấm lại một lần, sau epoch 5.
- **E3:** mỗi crop chọn đều giữa ảnh trước của GEOID và hai lượt đã lưu (12-60 và 61-365 ngày). Lượt nào thiếu hơn 10% điểm có nhãn thì không dùng; điểm còn thiếu thì bỏ nhãn. Vị trí crop, lật, nhiễu giữ nguyên như `i1_screen`.
- **E4:** chỉ CE. Chạy cuối; chỉ chạy khi giờ đã dùng + giờ của nó + 1,8 giờ cho lượt xác nhận còn trong trần, không thì bỏ.
- Ý đi tiếp: tối đa 2, `val_macro` cao hơn mốc. Lượt xác nhận `e1_full` gồm E1 và các ý đó; không ý nào qua thì chỉ có E1.

## 2B.4: sàng lọc E2, E3 (2027-01-01)

1.000 tile, 20 epoch, seed 0, so với `i1_screen` (0,3968) trên 620 tile `val`. Phiên Kaggle dùng 1,20 giờ.

| Ý | `val_macro` | Chênh | CI 90% | Quyết định |
|---|---|---|---|---|
| E2: lấy thêm tile đang báo nhầm | 0,3841 | -0,013 | -0,020..-0,006 | bỏ |
| E3: ảnh trước chọn ngẫu nhiên | 0,3950 | -0,002 | -0,005..+0,002 | bỏ |
| E4: chỉ CE | không chạy | | | bỏ, hết trần |

Không ý nào đi tiếp, nên lượt xác nhận `e1_full` chỉ có E1.

## 2B.4: xác nhận E1 (2027-01-01)

`e1_full`: 6.000 tile chọn, 5.075 tile có ảnh, 179 tile thiếu thống kê nhiều ngày (3,5%, giới hạn 5%), 10 epoch (cùng số bước với 3.000 tile x 20), so với `i1_full` trên 620 tile `val`.

| Bản | `val_macro` | Chênh | CI 90% | Giờ phiên |
|---|---|---|---|---|
| `i1_full` | 0,4132 | | | 1,55 |
| `e1_full` | 0,4038 | -0,009 | -0,015..-0,003 | 2,23 |

**Bỏ E1.** Điểm thấp hơn mốc, và vòng 2B.4 đã dùng 3,42 giờ, vượt trần 3,22. Không đo `dry_fp_raw` vì không đổi được quyết định. Không ý nào của 2B.4 được giữ; bản cuối của vòng vẫn là `i1_full`.

Đường học ở 2B.1 (+0,0105 từ 1.500 lên 3.000 tile) không lặp lại ở 6.000 tile: ở đó số bước tăng theo số tile, ở đây số bước giữ nguyên. Đây là một seed, nên không kết luận thêm dữ liệu là vô ích nếu train lâu hơn.

## 2B.5: chưng cất, chốt trước khi train thầy (2027-01-01)

**Thầy `a2_full`** = công thức của `i1_full` (3.000 tile, 20 epoch, seed 0, đầu vào I1, 2 GPU), chỉ đổi model và ba thiết lập cho nó: tốc độ học của encoder bằng 0,1 lần phần còn lại, cắt gradient ở chuẩn 1,0, tăng dần tốc độ học trong epoch đầu. Vẫn dùng fp16.

- **Model:** TerraMind-1.0-small, trọng số ghim ở revision `960f754` và kiểm sha256. Không dùng `terratorch` như plan viết (nó cần numpy >= 2.2, Kaggle không có): nạp trọng số vào ViT-S/16 của `timm`. Đã so với mã gốc của TerraTorch trên trọng số thật, đầu vào có cặp trước = cặp sau, ô 512: token sau tầng 3, 6, 9, 12 lệch tối đa 5,6e-7.
- **Chuẩn hóa:** theo S1RTC của TerraMind, làm trong model; điểm thiếu vẫn là 0. Kênh phụ không đi qua TerraMind.
- **Nhánh tích chập nhỏ** vào decoder nhận cả 8 kênh (radar và kênh phụ). Trọng số lớp nhúng của ảnh trước và ảnh sau bằng nhau lúc đầu, nên riêng TerraMind không phân biệt được trước với sau; lớp tích chập đầu của `i1_full` cũng thấy radar gốc. Quyết trước khi train, chưa có điểm `val` nào.
- **Hai số của thầy,** cùng epoch cuối, cùng trọng số EMA, cùng tile `val`: có xoay (trung bình softmax của bốn góc 0/90/180/270 rồi argmax, `val_per_tile_tta.json`) và không xoay (`val_per_tile.json`). Không xuất ONNX vì thầy không chạy thật.

Luật, chốt trước khi có số:

1. **Cổng:** `val_macro` của thầy có xoay trừ `val_macro` của `i1_full`, cả hai chưa làm tròn, phải >= 0,015. Số không xoay chỉ để mô tả. Phép so này không công bằng với `i1_full` (không xoay), nên qua cổng chỉ có nghĩa là đáng chưng cất, không phải bằng chứng thầy tốt hơn.
2. Train thầy một lần, không chỉnh gì sau khi xem `val`. Nếu loss thành NaN: chạy lại một lần với phần attention ở fp32, chỉ khi tổng giờ của vòng vẫn <= 7,1; không thì bỏ. Lượt chạy lại bắt đầu từ đầu, không từ checkpoint. Lỗi trước khi có điểm `val` nào (hết bộ nhớ, tải trọng số) không tính là một lần thử. Chạm mức chặn 4,0 giờ mỗi lượt thì không nâng mức đó: chỉ được tăng tốc mà không đổi công thức, không được thì bỏ.
3. Không qua cổng: bỏ phần còn lại của 2B.5, không mở `vn_dev`, giữ `i1_full`.
4. Qua cổng: học trò có cùng kiến trúc, seed, crop có nhãn và số bước như `i1_full`, thêm 4 crop không nhãn vào mỗi batch 16.
5. Chỉ giữ học trò khi tăng >= 0,01, cận dưới CI90 > 0 và `dry_fp_raw` <= 1,078%.

**Nguồn:** trọng số [TerraMind-1.0-small](https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-small) của IBM, ESA và Forschungszentrum Jülich, Apache 2.0 theo thẻ model; được train sẵn trên [TerraMesh](https://huggingface.co/datasets/ibm-esa-geospatial/TerraMesh), CC-BY-SA-4.0.

**Lưu ý về dữ liệu:** TerraMesh là ảnh toàn cầu không có nhãn lũ, khoảng 2019-2023, nên nhiều khả năng có ảnh Việt Nam và một số vị trí của `val`. Repo này không thêm nhãn hay sự kiện lũ nào của Việt Nam vào `train` hoặc `val`.

## 2B.5: kết quả thầy `a2_full` (2027-01-01)

Một lượt, 20 epoch, T4 x2, 1,95 giờ phiên, so với `i1_full` trên 620 tile `val`.

| Bản | `val_macro` | Chênh | CI 90% |
|---|---|---|---|
| `i1_full` (ResNet18) | 0,4132 | | |
| thầy, không lật/xoay | 0,3979 | -0,015 | -0,026..-0,006 |
| thầy, lật/xoay 4 hướng (số xét cổng) | 0,4004 | -0,013 | -0,022..-0,004 |

**Không qua cổng** (cần +0,015). Theo luật 3: bỏ bước chưng cất, không mở `vn_dev`, giữ `i1_full`. Đây là một lượt, một seed, một cách dựng decoder trên TerraMind-S; không kết luận TerraMind kém hơn ResNet18 nói chung.

## 2B.6: INT8 và suy luận của `i1_full` (2027-01-02)

Kaggle CPU, 5,36 giờ, không tốn quota GPU (`experiments/infer_v2-i1_full.json`). Đo trên 620 tile `val`, argmax thô.

| Bước | `val_macro` | Quyết định |
|---|---|---|
| FP32 đối chứng (4 phần tư) | 0,41316 | khớp 0,4132 |
| INT8 theo kênh (4 phần tư) | 0,41292 | mất 0,0002, giữ (giới hạn 0,01) |
| INT8, chồng cửa sổ 64 / 128 / 256 | 0,41404 / 0,41436 / 0,41439 | giữ 64 (cần +0,005) |
| INT8, lật/xoay 4 hướng | 0,41507 (+0,0010) | tắt (cần +0,005) |

`dry_fp_raw` của INT8 ở argmax: 0,089% (mốc của cổng ngưỡng); `change_rule` 19,3%, Otsu 29,6%, GFM 0,21% (trên điểm ảnh GFM có chấm, INT8 0,096%). Dịch lưới cửa sổ đổi 0,17% điểm ảnh (giới hạn 0,5%). Model: 14,5 MB.

## 2B.6: ngưỡng và hậu xử lý của `i1_full` INT8 (2027-01-02)

Kaggle CPU (`experiments/tune-i1_full.json`), 602 tile `val`, 21 activation được tính, luật ADR 0016 và 0017.

- Nhiệt độ 1,5 (NLL 0,1208 → 0,1035).
- Ngưỡng lũ 0,30, cả 21 lượt bỏ-một-sự-kiện đều chọn. 0,30 là **mép dưới của lưới**: ngưỡng tốt nhất theo F-beta có thể thấp hơn, lưới đã chốt trước nên không đổi.
- Trên phần để riêng: F-beta 0,5372 → 0,5556 (+0,0184, CI 90% [0,0096; 0,0279]), `val_macro` 0,4140 → 0,4147. Nhận ngưỡng.
- `dry_fp_raw` từ 0,089% lên 0,194% (cổng cho tối đa +1 điểm); sau hậu xử lý 0,036%.

| Luật thử thêm | Đổi `val_macro` | Đổi F-beta | Quyết định |
|---|---|---|---|
| Ngưỡng kép (hạt trừ 0,10) | -0,0086 | +0,0057 | bỏ |
| Cụm nhỏ 0,2 ha thay 0,5 ha | -0,0009 | -0,0008 | bỏ |
| Tắt lọc dốc | +0,0008 | +0,0051 | bỏ |

Trạng thái từng luật hậu xử lý của v2:

| Luật | Bật/tắt | Lý do |
|---|---|---|
| Nhiệt độ 1,5 và ngưỡng lũ 0,30 | bật | qua luật ADR 0016 |
| Ngưỡng kép | tắt | làm giảm `val_macro`; đã xóa khỏi đường chạy thật, chỉ còn trong `scripts/tune_postprocess.py` để chạy lại được bước dò |
| Lọc dốc 5° | bật | tắt đi không tăng đủ 0,005 (ADR 0017) |
| Cụm nhỏ nhất 0,5 ha | bật | 0,2 ha và 1,0 ha không tăng đủ 0,005 (ADR 0017) |
| Nước thường xuyên (JRC) | bật | luật an toàn, không dò |
| "Nước theo mùa" | bật | luật an toàn, chưa kiểm được trên `val` (ADR 0017) |

Cấu hình chọn: `{"max_slope_deg": 5, "min_area_ha": 0.5, "seasonal_from": "12-20", "seasonal_to": "08-31", "overlap": 64, "tta": false, "temperature": 1.5, "flood_threshold": 0.3}`. Trên toàn `val`: `val_macro` 0,4148, F-beta 0,5505. Hai số này đo trên chính `val` đã dùng để chọn nên lạc quan; số để riêng ở trên mới dùng để so. `vn_dev` và `vn_test` chưa mở.

## 2B.6: chấm v2 trên `vn_dev` (2027-01-02, lượt mở 1 của v2)

Kaggle CPU (`experiments/evaluate_v2-i1_full.json`, số đếm từng tile ở `-per_tile.json`), commit `70d3789`. 47/51 tile chấm được (4 tile thiếu ảnh sau lũ), không tile nào lùi về `change_rule`, cả 47 tile thuộc một đợt lũ (EMSR754). Đối chứng v1 ra 0,3587 đúng như đã công bố.

| Bản | Flood IoU gộp | Precision | Recall | IoU trên điểm GFM có chấm |
|---|---|---|---|---|
| v1 INT8, quyết định thô (đối chứng) | 0,3587 | 0,5706 | 0,4913 | 0,3910 |
| **v1 INT8 với hậu xử lý lúc phát hành (chưa từng chạy thật)** | 0,3034 | 0,5708 | 0,3931 | 0,3353 |
| v2 FP32 | 0,3244 | 0,5371 | 0,4502 | 0,3551 |
| v2 INT8 argmax | 0,3238 | 0,5368 | 0,4493 | 0,3544 |
| **v2 INT8 đã dò** | 0,3265 | 0,4899 | 0,4947 | 0,3540 |
| `change_rule` (thô) | 0,2757 | 0,4148 | 0,4512 | 0,3214 |
| Otsu (thô) | 0,0859 | 0,0882 | 0,7690 | 0,1016 |
| GFM (thô) | — | — | — | 0,3637 |

Luật chặn (ADR 0017, so hai model sau hậu xử lý lúc phát hành). Bản đồ đang chạy thật trước v2 là `change_rule` kèm các luật, **chưa được chấm** trên `vn_dev`; bảng trên chỉ có `change_rule` thô (0,2757).

- v2 đã dò trừ v1 với hậu xử lý lúc phát hành: +0,0231, CI 95% [0,0006; 0,0486]. Không bị chặn, chọn v2 đã dò.
- INT8 mất 0,0006 so với FP32 (giới hạn 0,01).
- **So với v1 quyết định thô thì v2 thấp hơn** (-0,0322, CI 95% [-0,1200; 0,0289], không quyết định). Nếu luật so với con số 0,3587 đã công bố thì v2 đã bị chặn. Cách so đã đổi sang bản đồ sau hậu xử lý trước khi có số nào của v2 trên `vn_dev`, nhưng sau khi đã biết 0,3587. Lý do nêu lúc đó, "bản đồ đang chạy thật" của v1, là sai (bổ sung cuối ADR 0017).
- Riêng hậu xử lý lấy của v1 0,0553 IoU trên `vn_dev` (recall 0,491 → 0,393). Trên `val` các luật này gần như không đổi điểm. `vn_dev` chỉ để chặn nên không dùng số này để đổi luật (luật cứng 3).
- Trên điểm GFM có chấm: v2 đã dò 0,3540 thấp hơn GFM 0,3637; v1 quyết định thô 0,3910 cao hơn GFM.

## 2B.6: v2 trên runner GitHub (2027-01-02)

5 lượt, 4 CPU (`experiments/runner-timing-v2.json`): 4 vùng mất 3,2-4,9 phút (trung vị 3,5; mục tiêu ≤ 20), RAM đỉnh 3,5-3,9 GB (giới hạn 8). Đo trên lượt ảnh tháng 12/2026 với thống kê nhiều ngày dựng sẵn trong Release `aux-<vùng>`, khác lượt ảnh của bản đo v1 (tháng 6/2026) nên không so trực tiếp hai bản.

## 2B.7: bảng tổng, từ v1 tới v2

Mọi số tính lại từ `experiments/val/*.json`, `infer_v2-i1_full.json`, `tune-i1_full.json` và `evaluate_v2-i1_full-per_tile.json`; giờ GPU từ `experiments/runs.csv`, trừ 2B.1 (ghi chú dưới bảng). **`val` đã dùng để chọn ý, chọn ngưỡng và xét hậu xử lý, nên mọi điểm `val` dưới đây lạc quan.** Khoảng tin cậy 90% là bootstrap theo cặp trên 21 activation: chỉ đo dao động giữa các trận lũ, không đo dao động do seed (mỗi model một seed).

| Bước | Đổi gì | `val_macro` sau bước | Đóng góp | CI 90% | Giờ phiên GPU |
|---|---|---|---|---|---|
| Mốc | v1 FP32, argmax thô | 0,3776 | | | 1,29 (Phase 2) |
| 2B.1 | đường học, tìm chỗ mất điểm | 0,3776 | 0 | | 1,33 |
| 2B.2 | **I1: thống kê nhiều ngày** (4 → 8 kênh) | 0,4132 | **+0,0356** | +0,0196..+0,0537 | 5,55 |
| 2B.3 | không đổi (A1 bỏ) | 0,4132 | 0 | | 2,46 |
| 2B.4 | không đổi (E1-E4 bỏ) | 0,4132 | 0 | | 3,43 |
| 2B.5 | không đổi (thầy không qua cổng) | 0,4132 | 0 | | 1,95 |
| 2B.6 | INT8 theo kênh | 0,4129 | -0,0002 | -0,0008..+0,0003 | 0 |
| 2B.6 | cửa sổ chồng 64 thay cho 4 phần tư | 0,4140 | +0,0011 | +0,0002..+0,0022 | 0 |
| 2B.6 | nhiệt độ 1,5, ngưỡng 0,30, dốc, cụm nhỏ, nước thường xuyên | 0,4148 | +0,0008 | -0,0079..+0,0093 | 0 |
| **Tổng** | bản đồ v2 trừ v1 FP32 thô | | **+0,0373** | +0,0181..+0,0593 | **14,7** (trần 40) |

- Gần như toàn bộ mức tăng đến từ I1. Mức tăng của ngưỡng nằm ở F-beta (+0,0184 trên phần để riêng, CI 90% +0,0096..+0,0279), không ở `val_macro`.
- Dòng tổng so bản đồ v2 **sau** hậu xử lý với v1 **thô**: bản đồ sau hậu xử lý của v1 chưa từng được chấm trên `val`. So cùng kiểu (thô, INT8, cửa sổ chồng 64): v2 0,4140, v1 0,3779, chênh +0,0361 (+0,0197..+0,0538).
- Giờ là giờ phiên (hai GPU); I1 và I2 sàng lọc chung một phiên 1,11 giờ, E2 và E3 chung 1,20 giờ, nên ở hai vòng đó tổng nhỏ hơn cộng cột trong `runs.csv`. Riêng 1,33 giờ của 2B.1 là giờ của cả phiên `sweep` (mục "2B.1: đường học"), không phải từ `runs.csv`: ba dòng ở đó cộng lại là 1,11. Việc ở 2B.6 chạy trên CPU.
- Baseline trên cùng tile `val`, quyết định thô: `change_rule` 0,2147, Otsu 0,0720; bản đồ v2 hơn `change_rule` +0,2001 (+0,1589..+0,2404), ở cả 21 activation. Otsu hơn bản đồ v2 ở một activation, EMSR639 (0,134 so với 0,120); đó là trận `val` mà một baseline thắng. Ngưỡng của `change_rule` cũng dò trên `val`. `val` không có lớp GFM.
- Bản đồ v2 thấp hơn v1 (thô, INT8) ở 5 trong 21 activation, nhiều nhất là EMSR771 (-0,021).

Trên `vn_dev` (một trận lũ, chỉ để chặn, khoảng 95% theo tile, flood IoU gộp):

| Bản | Mọi điểm | Điểm GFM có chấm |
|---|---|---|
| v2 sau hậu xử lý (bản chạy thật) | 0,3265 (0,2257..0,4090) | 0,3540 (0,2425..0,4409) |
| v1 với hậu xử lý lúc phát hành (chưa từng chạy thật) | 0,3034 (0,1918..0,3917) | 0,3353 (0,2136..0,4299) |
| v1 quyết định thô | 0,3587 (0,2319..0,4426) | 0,3910 (0,2536..0,4773) |
| GFM (thô) | — | 0,3637 (0,2353..0,4420) |
| `change_rule` (thô) | 0,2757 (0,1765..0,3528) | 0,3214 (0,2095..0,3990) |
| Otsu (thô) | 0,0859 (0,0496..0,1311) | 0,1016 (0,0562..0,1549) |

v2 sau hậu xử lý trừ: v1 với hậu xử lý lúc phát hành +0,0231 (+0,0006..+0,0486); v1 thô -0,0322 (-0,1200..+0,0289); `change_rule` +0,0508 (-0,0386..+0,1168); GFM, trên điểm GFM có chấm, -0,0097 (-0,0613..+0,0478). Vậy ở đây chưa có bằng chứng v2 hơn `change_rule` hay GFM.

### Ý đã thử mà không giữ

| Ý | So với | `val_macro` | Chênh | CI 90% | Giờ phiên | Lý do |
|---|---|---|---|---|---|---|
| I2 lớp phủ WorldCover (đủ dữ liệu) | v1 | 0,4031 | +0,0255 | +0,0135..+0,0403 | 1,46 | đạt luật riêng lẻ, kém I1 0,0101; bước gộp không chạy vì hết trần |
| I3 độ dốc, HAND (sàng lọc) | `m0_screen` | 0,3595 | -0,0032 | -0,0092..+0,0022 | 0,68 | không tăng |
| I4 ảnh quang học (sàng lọc) | `m0_screen` | 0,3682 | +0,0055 | -0,0052..+0,0167 | 0,75 | đứng thứ ba, chỉ lấy hai ý |
| A1 CPUBone-B1 (sàng lọc) | `i1_screen` | 0,3684 | -0,0284 | -0,0524..-0,0069 | 0,81 | thấp hơn |
| A1 (đủ dữ liệu) | `i1_full` | không có | | | 1,65 | loss NaN, hết trần |
| E1 6.000 tile | `i1_full` | 0,4038 | -0,0094 | -0,0155..-0,0032 | 2,23 | thấp hơn |
| E2 lấy thêm tile báo nhầm (sàng lọc) | `i1_screen` | 0,3841 | -0,0127 | -0,0202..-0,0060 | 1,20, chung E3 | thấp hơn |
| E3 ảnh trước ngẫu nhiên (sàng lọc) | `i1_screen` | 0,3950 | -0,0018 | -0,0054..+0,0020 | chung E2 | không tăng |
| E4 chỉ CE | | không chạy | | | 0 | hết trần |
| Thầy TerraMind-S, xoay 4 hướng | `i1_full` | 0,4004 | -0,0128 | -0,0219..-0,0040 | 1,95 | cần +0,015 mới chưng cất |
| Cửa sổ chồng 128 / 256 | chồng 64 | 0,4144 / 0,4144 | +0,0003 / +0,0003 | -0,0001..+0,0008 / -0,0002..+0,0009 | 0 | cần +0,005 |
| Lật/xoay 4 hướng | chồng 64 | 0,4151 | +0,0010 | -0,0004..+0,0024 | 0 | cần +0,005 |
| Ngưỡng kép | bản đồ v2 | 0,4062 | -0,0086 | -0,0163..-0,0007 | 0 | giảm |
| Cụm nhỏ nhất 0,2 ha | bản đồ v2 | 0,4139 | -0,0009 | -0,0019..-0,0003 | 0 | giảm |
| Tắt lọc dốc | bản đồ v2 | 0,4156 | +0,0008 | -0,0025..+0,0042 | 0 | cần +0,005 |

"Không giữ" nghĩa là chưa đủ bằng chứng, không phải chắc chắn vô ích: với 21 trận lũ và 1 seed, một mức tăng thật +0,02 vẫn có thể bị bỏ.

### Số ghi thêm, không dùng để quyết

**I2 với sự kiện sau 2021** (WorldCover là bản đồ 2020-2021, nên lũ trong hai năm đó có thể đã lẫn vào lớp này). Tính từ ma trận đã lưu; ảnh sau của 13 activation từ EMSR639 chụp 11/2022 trở đi, của 8 activation trước đó từ 12/2017 tới 02/2021.

| Nhóm | I2 trừ v1 (đủ dữ liệu) | I2 trừ `m0_screen` (sàng lọc) | I1 trừ v1, để so |
|---|---|---|---|
| Sau 2021 (13) | +0,0149 (+0,0072..+0,0230) | -0,0014 (-0,0189..+0,0169) | +0,0276 (+0,0089..+0,0486) |
| Tới 2021 (8) | +0,0428 (+0,0147..+0,0748) | +0,0286 (+0,0082..+0,0512) | +0,0486 (+0,0225..+0,0788) |

Mức tăng của I2 sau 2021 nhỏ hơn, nhưng I1 không dùng WorldCover cũng vậy, nên chênh lệch này không chứng minh WorldCover bị lẫn lũ. I2 đã bỏ nên không đổi quyết định.

**`dry_fp` của các lượt sàng lọc I2, I3, I4:** không có. Kết quả đã lưu (`experiments/dry_fp-*.json`) chỉ có các lượt đủ dữ liệu, và muốn có thì phải chạy model lại.

**`dry_fp` của bản đồ v2 sau hậu xử lý** (0,194% / 0,036%): `tune-i1_full.json` chỉ lưu tỉ lệ gộp, không lưu số đếm từng lượt ảnh, nên không tính lại được từ số đếm, không tách được theo vùng và không có số trên điểm GFM có chấm. Số đếm từng lượt chỉ có cho INT8 argmax (`infer_v2-i1_full.json`).

## 2B.7: lượt chạy thật đầu tiên của v2 (2027-01-02, sau khi phát hành)

Lệ Thủy, lượt ảnh 15/12/2026 (tham chiếu 3/12): v2 98,0 km² trạng thái `ok`; `change_rule` 12,4; GFM 10,0; Otsu sau cùng các luật 96,0; v1 INT8 13,5 km². Không phải lỗi code: dựng lại ra đúng mặt nạ, FP32 ra 97,98, argmax 89,9. Khoảng 88 km² vùng v2 là đất trồng trọt (WorldCover); ảnh quang học 5 và 8/12 thấy nước trên 92-94% điểm quang mây của vùng v2, phần lớn đã tối từ ảnh 3/12. v2 dựa vào "tối hơn trung vị một năm" nhiều hơn "đổi so với ảnh tham chiếu". Các lượt tháng 12 khác trước 20/12 cho 7,5-71 km². Mọi lượt đo `dry_fp` ở tháng 1 và 6 nên không thấy. Một vùng, không có nhãn thật. Model, ngưỡng và luật không đổi.
