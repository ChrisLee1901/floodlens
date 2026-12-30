# 0001. Kết luận khả thi của Phase 0

Ngày: 2026-12-30. Trạng thái: chấp nhận. Ngưỡng chốt ngày 2026-12-29 (Task 0.5 trong `docs/superpowers/plans/phases/phase-0-kha-thi.md`); ngưỡng chất lượng không đổi sau khi thấy kết quả. Riêng mốc thời gian của tiêu chí 4 và 5 đã đổi từ điều kiện loại thành mục tiêu, trước khi đo trên runner (ADR 0004).

## Kết luận

**Đi tiếp sang Phase 1.** Bốn tiêu chí GO, tiêu chí 1 giữ ADJUST. Model thử v2 đạt ngưỡng của tiêu chí 2, nhưng bằng chứng nó hơn `change_rule` còn yếu và chưa có bằng chứng nó hơn GFM (xem "Đọc số này thế nào").

| # | Tiêu chí | Ngưỡng GO | Số đo | Kết quả |
|---|---|---|---|---|
| 1 | Lệch trung vị Planetary Computer - GEOID | ≤ 0,7 dB | VV +0,60 dB, VH +1,31 dB | **ADJUST** (giữ nguyên, ADR 0010) |
| 2 | Flood IoU model v2 (FP32) trừ `change_rule` trên `vn_dev` | ≥ +0,03 | +0,0468, khoảng 95% theo tile [+0,0038; +0,0833] | **GO** sau ADJUST (ADR 0011) |
| 3 | `dry_fp_raw` của model v2 (FP32) | ≤ 5% | 1,36% (`dry_fp_final` 0,16%) | **GO** |
| 4 | Đọc và chạy 4 vùng trên runner | 5/5, mục tiêu ≤ 20 phút | 5/5, 3,04-4,79 phút | **GO**, đạt mục tiêu; đo với model v0 |
| 5 | INT8 mất điểm; tốc độ | ≤ 0,01; mục tiêu ≤ 3 giây/tile | mất 0,00006; 14,5 MB; trung vị 1,3 giây/tile | **GO**; tốc độ mới đo bằng Node, chưa thử trình duyệt thật |

Bảng này được tính lại từ số đếm thô (ma trận nhầm lẫn từng tile, số điểm ảnh từng lượt bay) bằng `src/floodlens/metrics.py`, và khớp số đã lưu. Ngoại lệ là tiêu chí 1: file kết quả chỉ giữ thống kê từng ảnh, nên trung vị gộp lấy nguyên từ file, chỉ kiểm được tổng số điểm ảnh và số tile.

## Điều kiện đo

- **Dữ liệu:** v2 train trên 1.397 tile, gồm 1.269 tile GEOID-Flood (yêu cầu 1.500, bỏ 231 vì thiếu ảnh hoặc ghép nhiều quỹ đạo) và 128 tile `dry_train`. `val` 94/100 tile, 25 sự kiện. `vn_dev` có 51 tile trong danh mục, 47 tile được chấm (ADR 0008), 21.205.676 điểm ảnh. Không có sự kiện Việt Nam trong `train` và `val`; `dry_train` là lượt mùa khô ở ba vùng Việt Nam. `vn_test` chưa mở.
- **Train:** Kaggle T4 x2 (chỉ dùng một GPU), 60 epoch, seed 0, epoch 30 chọn theo `val`, commit `bc01240`.
- **GPU:** 2,08 giờ trước lần ADJUST + 2,796 giờ cho v2 = **4,88/6 giờ**; `kaggle quota` ngày 2026-12-30 cũng báo 4,88 giờ. Chi phí 0 USD.
- **Runner:** GitHub Actions `ubuntu-latest`, 4 CPU, 2026-12-29. **Tốc độ INT8:** i5-12500H, 1 luồng, `onnxruntime-web` 1.31.1 trên Node v24.19.0, 2026-12-30.

## Tiêu chí 1: lệch nguồn ảnh

Đo trên 20 tile (10 `vn_dev`, 10 `vn_agree`), cùng lượt bay. VV đạt, VH không đạt. Trên nước tối độ lệch lớn hơn nhiều: VH từ -25 tới -20 dB lệch +3,8 dB, từ -30 tới -25 dB lệch +5,9 dB. Cách sửa là train bằng ảnh Planetary Computer (ADR 0010), không cộng hằng số. Giữ ADJUST vì không đo lại được: train và chạy thật giờ cùng nguồn ảnh.

## Tiêu chí 2: cả ba lần xem `vn_dev`

Nhãn `vn_dev` (EMSR754) do chuyên viên vẽ từ ảnh quang học (theo spec), không phải từ chính ảnh Sentinel-1 đang chấm. Dự án không kiểm lại nhãn này tại thực địa, và giờ chụp có thể khác ảnh radar. Điểm tính **trước** hậu xử lý (ADR 0007).

| Lần | Model | Train | Ngưỡng `change_rule` | IoU model | IoU `change_rule` | Hiệu số, khoảng 95% theo tile | Kết quả |
|---|---|---|---|---|---|---|---|
| 1 | v0 | 500 tile, ảnh GEOID | -21/3 (dò trên ảnh GEOID) | 0,2384 | 0,1842 | +0,0541 [-0,0144; +0,1110] | không tính là GO: baseline dò trên ảnh lệch |
| 1, so lại | v0 | như trên | -19/3 | 0,2384 | 0,2981 | -0,0597 [-0,1318; +0,0027] | chỉ để tham khảo |
| 2 | v1 | 427 tile, ảnh PC | -19/3 (dò trên ảnh PC) | 0,3280 | 0,2981 | +0,029958507 [-0,0098; +0,0609] | ADJUST, không làm tròn |
| 3 | v2 | 1.397 tile, ảnh PC | -19/3 | 0,3449 | 0,2981 | +0,046796391 [+0,0038; +0,0833] | GO |

Lần 1 và 2 có khoảng tin cậy chứa 0: **chưa có bằng chứng model tốt hơn**. Ba lần là số lần xem tiêu chí 2; tính cả cổng INT8 của tiêu chí 5 thì `vn_dev` được chấm 6 lượt (`experiments/dev_uses.csv`).

Model v2 cạnh mọi baseline:

| Phương pháp | IoU, mọi điểm ảnh | Precision / recall | IoU, chỉ điểm GFM có xét (12.971.363) |
|---|---|---|---|
| Model v2 FP32 | 0,345 [0,214; 0,440] | 0,525 / 0,501 | 0,379 [0,234; 0,478] |
| Model v2 INT8 per_channel | 0,345 [0,215; 0,440] | 0,524 / 0,502 | 0,379 [0,234; 0,478] |
| `change_rule` -19/3 | 0,298 [0,201; 0,367] | 0,500 / 0,425 | 0,338 [0,230; 0,405] |
| Otsu | 0,086 [0,050; 0,131] | 0,088 / 0,769 | 0,102 [0,056; 0,155] |
| GFM | không đo được | | 0,364 [0,235; 0,442] |

### Đọc số này thế nào

- **Đạt ngưỡng, bằng chứng yếu.** Khoảng 95% theo tile, là phép tính của ADR 0007, chỉ vừa vượt 0. Khoảng này quá hẹp: 47 tile đều thuộc một sự kiện (EMSR754), nhiều tile kề nhau và cùng lượt bay.
- **Lấy mẫu lại theo 10 vùng của sự kiện** (`EMSR754-<n>`), khoảng 95% là [-0,0113; +0,0813], chứa 0: theo cách tính này **chưa có bằng chứng model tốt hơn** `change_rule`. Đây là phép kiểm thêm, làm sau khi thấy kết quả, không dùng để phân xử; 10 vùng cũng là ít.
- **Trên phần GFM có xét:** model trừ `change_rule` là +0,0412 [-0,0046; +0,0807], model trừ GFM là +0,0151 [-0,0445; +0,0843]. Cả hai chứa 0: **chưa có bằng chứng model tốt hơn** `change_rule` hay GFM ở phần này.
- **Không đều giữa các vùng.** Model thua `change_rule` ở 5/10 vùng (1, 5, 6, 7, 9), chiếm 14% điểm lũ. Ở vùng 5, IoU của cả hai gần bằng 0 (model 0,000; `change_rule` 0,001) dù nhãn có 15.399 điểm lũ. Vùng 11 giữ 36% điểm lũ; bỏ vùng này hiệu số còn +0,037.
- **Thêm dữ liệu gần như không đổi điểm `val`:** v2 trừ v1 là +0,0005, khoảng 95% theo sự kiện [-0,012; +0,017]. Trên `vn_dev` là +0,0168 [+0,0024; +0,0346] theo tile. Phần tăng này chỉ thấy ở một sự kiện, đã xem ba lần, nên có thể không lặp lại ở sự kiện khác.

## Tiêu chí 3: báo nhầm mùa khô

Tám lượt `dry_eval` năm 2026, 19.464.467 điểm đất trồng. Mỗi ô ghi `dry_fp_raw` / `dry_fp_final`, đơn vị %.

| Phương pháp | Gộp | Tháng 1 | Tháng 6 | Gộp, phần GFM có xét |
|---|---|---|---|---|
| Model v2 FP32 | 1,36 / 0,16 | 2,35 / 0,28 | 0,38 / 0,05 | 1,54 / 0,18 |
| Model v2 INT8 per_channel | 1,31 / 0,15 | 2,27 / 0,26 | 0,36 / 0,04 | 1,48 / 0,17 |
| Model v1 FP32 | 3,68 / 0,45 | 5,76 / 0,69 | 1,59 / 0,22 | 4,12 / 0,50 |
| `change_rule` -19/3 | 18,09 / 2,57 | 21,18 / 2,84 | 15,00 / 2,31 | 20,16 / 2,80 |
| Otsu | 29,56 / 5,16 | 36,66 / 5,71 | 22,46 / 4,62 | 32,72 / 5,55 |
| GFM | không đo được | | | 0,21 / 0,05 |

- **Khác nhau nhiều theo mùa và theo lượt.** Tháng 1 (mùa cấy) gấp khoảng 6 lần tháng 6. Lượt xấu nhất là `quang-ngai` ngày 2026-01-15: 6,42%, trên 5%. Tiêu chí tính trên số gộp nên vẫn GO.
- **Số của v2 có phần lạc quan ở ba vùng:** `dry_train` là các lượt năm 2025 ở `quang-nam`, `quang-ngai`, `le-thuy`, cùng vị trí với `dry_eval` 2026. `hue` không có trong `dry_train` và cũng giảm, từ 0,53% (v1) xuống 0,04%.
- GFM báo nhầm ít hơn model khoảng 7,5 lần, nhưng GFM vừa lọc ngày vừa là baseline nên số của nó nhiều khả năng lạc quan (ADR 0005).

## Tiêu chí 4: runner

Năm lần đều xong: 4,79; 3,82; 3,39; 3,04; 3,69 phút. Đo bằng INT8 per_channel của model v0. Không đo lại với v2 vì cùng kiến trúc, cùng cỡ file (14,5 MB) và phần lớn thời gian là đọc ảnh. Năm lần chạy nối nhau trong khoảng 20 phút, cùng bốn lượt ảnh, nên không nói gì về giờ khác hay lúc Planetary Computer chậm.

## Tiêu chí 5: INT8

| Bản | Model | Mất trên `val` | Mất trên `vn_dev`, khoảng 95% | Kết quả |
|---|---|---|---|---|
| per_tensor | v0 | 0,0023 | 0,0155 [0,0041; 0,0269] | **trượt** (ADR 0009) |
| per_channel | v1 | -0,0002 | 0,0010 [0,00004; 0,0020] | đạt |
| per_channel | v2 | -0,0005 | 0,00006 [-0,0009; 0,0009] | đạt |

Bản per_channel của v0 cũng qua cổng, nhưng số từng tile không được lưu trong `experiments/` nên không tính lại được.

Tốc độ của v2 INT8 per_channel: nạp 638 ms, lần đầu 1.663 ms, trung vị 1.311 ms, chậm nhất 1.446 ms. Chạy lại độc lập cùng ngày, cùng máy: trung vị 1.577 ms, chậm nhất 1.825 ms. Cả hai đạt mục tiêu 3.000 ms. Đây là WASM trong Node, **chưa thử trình duyệt thật** và chưa thử điện thoại hay máy yếu.

## Rủi ro và việc mang sang phase sau

- `vn_dev` không còn là phép thử mới. Từ đây chỉ dùng để chặn bản tệ hơn; câu hỏi model có thật sự hơn baseline để cho `vn_test` ở Task 3.2.
- Khi công bố tiêu chí 2, luôn kèm cả ba lần xem, `change_rule`, Otsu, GFM và khoảng theo vùng.
- Model v2 là model thử, không phải bản chạy thật. Vì bằng chứng hơn baseline còn yếu, `change_rule` vẫn phải là phương án dự phòng chạy được.
- Phase 4 và 5 phải đo tốc độ trên trình duyệt thật; Phase 1 đo lại thời gian khi có pipeline đủ bước.

## Nguồn số

`experiments/offset-pc-geoid.json`, `experiments/int8-per-tensor/` (v0), `experiments/eval-probe-v1/`, `experiments/eval-probe-v2/`, `experiments/dry_fp-probe-{v1,v2}.json`, `experiments/runner-timing.json`. Model: Release `model-probe-v0`, `model-probe-v1`, `model-probe-v2`.
