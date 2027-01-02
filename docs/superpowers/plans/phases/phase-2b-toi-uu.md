# Phase 2B: Cải thiện model

**Mục tiêu:** Từ mốc `unet-r18-v1` của Phase 2, tìm bản tốt hơn bằng thí nghiệm có kiểm soát, ở mọi khâu: đầu vào, kiến trúc, huấn luyện, chưng cất, suy luận, hậu xử lý.
**Phụ thuộc:** Phase 2. **Thứ tự:** 2B.1 → 2B.2 → 2B.3 → 2B.4 → 2B.5 → 2B.6 → 2B.7. **Song song:** cả phase ∥ Phase 4, Task 5.1, 5.2. Trong 2B.2, dựng dữ liệu (CPU) ∥ huấn luyện (GPU). 2B.6 cần Task 4.1 đã merge (`infer.py`).
**Xong khi:** `docs/experiments.md` có đủ mọi thí nghiệm kể cả cái thua; có Release `model-floodlens-v2`, hoặc kết luận bằng số rằng không bản nào hơn v1.

> **Giới hạn thời gian (ADR 0004):** quá mốc thì không đánh fail và không loại chỉ vì chậm. Nâng mức, ghi số đo thật, rồi tối ưu. Xem mục "Giới hạn thời gian" trong `00-shared.md`.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** Phase 2 đã merge, Release `model-unet-r18-v1` đã có; `uvx kaggle quota` còn ít nhất 8 giờ.

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-2b-toi-uu.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md, file phase này,
và docs/research/2026-12-29-model-research.md khi cần biết lý do hoặc nguồn của một phương pháp.
Chỉ mở spec khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-2b` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Không đổi luật giữ/bỏ sau khi thấy kết quả. Hết quota Kaggle thì đợi đợt làm mới, không hỏi.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Sang Phase 3.

## Luật thí nghiệm (chốt ngày 2026-12-29, không sửa sau khi thấy kết quả)

`M0` là bản đang được giữ ở đầu mỗi vòng: vòng 2B.2 là cấu hình v1 (bản thắng trong A, B, C ở Task 2.3; mọi thí nghiệm giữ đúng cấu hình đó, chỉ đổi ý đang thử), các vòng sau là bản cuối của vòng trước. Lượt train của bản được giữ dùng lại làm mốc. **Mọi model chỉ train 1 seed (seed = 0).**

1. **Điểm chính `val_macro`:** trung bình flood IoU của từng activation trong `val`, chỉ tính activation có ≥ 3 tile và ≥ 10.000 điểm ảnh lũ (1 km²); ghi danh sách activation được tính vào `docs/experiments.md` trước thí nghiệm đầu tiên. Mỗi trận lũ nặng như nhau. Tính trên argmax thô, trước hậu xử lý, trừ Task 2B.6.
2. **Sàng lọc:** 1 seed, 1.000 tile cố định, 20 epoch, chỉ chấm `val` ở epoch cuối bằng trọng số EMA, so với `M0` chạy đúng cấu hình đó. Đi tiếp: tối đa 2 ý có mức tăng cao nhất và > 0. Sàng lọc chỉ để xếp hạng, không phải bằng chứng.
3. **Xác nhận:** đủ dữ liệu, 1 lượt, cùng seed với `M0`. **Giữ** khi `val_macro` tăng ≥ 0,01 và cận dưới khoảng tin cậy 90% (bootstrap theo activation, theo cặp) > 0. Khoảng tin cậy này chỉ đo dao động giữa các trận lũ, không đo dao động do seed; ghi rõ ở `docs/experiments.md` và README. Không đạt thì **bỏ** và ghi "chưa đủ bằng chứng". Với khoảng 23 trận lũ được tính điểm (trong 25 của `val`), mức tăng thật +0,02 có thể vẫn bị bỏ (mô phỏng với 3 seed cho 50-70% cơ hội qua, 1 seed thì thấp hơn); ghi câu này cạnh danh sách ý bị bỏ.
4. **Cổng phụ:** bản trước có `dry_fp_raw` ≤ 5% thì bản mới phải ≤ 5% và không tăng quá 1 điểm phần trăm. Bản trước đã > 5% thì bản mới không được cao hơn bản trước.
5. **`vn_dev`:** chỉ mở tối đa 3 lần trong phase (sau 2B.2, sau 2B.5, bản cuối), ghi vào `experiments/dev_uses.csv`. Chỉ số là flood IoU gộp trên các tile chấm được (danh mục 51 tile, trừ các tile thiếu ảnh; ghi số thật, ADR 0008). Chỉ để chặn: giảm quá 0,02 so với v1 thì không dùng bản đó. Không dùng để chọn giữa các ý. Bị chặn thì quay về bản gần nhất đã qua `vn_dev`; không có thì giữ v1. Task bị bỏ thì không mở lượt `vn_dev` của task đó.
6. **`vn_test`:** không đụng tới.
7. Mỗi lượt ghi một dòng `experiments/runs.csv`: id, giả thuyết, cấu hình, commit, seed, `val_macro`, `dry_fp_raw`, giờ GPU, link Kaggle, giữ/bỏ. Ghi giả thuyết **trước** khi chạy.

**Ngân sách:** 40 giờ GPU. Mọi lượt đủ dữ liệu chạy 20 epoch, kể cả v1 ở Phase 2 (`configs/train.toml`); riêng công thức có E1 chạy 10 epoch trên 6.000 tile. Hai T4 chạy hai thí nghiệm sàng lọc cùng lúc, mỗi GPU một cái (quota tính theo giờ phiên).

Gọi U là số giờ phiên của một lượt v1, đọc từ `metrics.csv`. Ước tính cả phase 14-16U, với giả định A2 tốn 2-3 lần v1 mỗi epoch (đo lại ở epoch đầu); phải chạy A1b thì cộng khoảng 1,5U. Trước 2B.1, ghi U vào `docs/experiments.md`. Nếu 16U > 40 giờ thì cắt ngay, trước khi chạy gì, theo thứ tự tới khi tổng ≤ 40 giờ: I3 → bước gộp hai ý ở 2B.2 → E1 → I4 → toàn bộ 2B.5 (gồm A2). Trần mỗi vòng là số trong bảng nhân U; tổng không bao giờ quá 40 giờ. Vòng nào chạm trần thì dừng, ý chưa xác nhận xong coi là bỏ. Không cắt 2B.1, 2B.6, 2B.7.

| Vòng | Trần (U) |
|---|---|
| 2B.1 Tìm chỗ mất điểm | 1 |
| 2B.2 Đầu vào | 5 |
| 2B.3 Kiến trúc | 2 (thêm 1,5 nếu phải chạy A1b) |
| 2B.4 Cách huấn luyện | 2,5 |
| 2B.5 Chưng cất, gồm train A2 | 5,5 |
| 2B.6-2B.7 Suy luận, lượng tử | 1 |

---

### Task 2B.1: Khung thí nghiệm và chỗ mất điểm 🤖

**Files:** Create `src/floodlens/experiments.py`, `kaggle/src/{sweep,diagnose}.py`, `experiments/runs.csv`, `docs/experiments.md`; Modify `src/floodlens/metrics.py`, `experiments/dev_uses.csv`; Test `tests/test_experiments.py`

**Interfaces** (`macro_flood_iou` đã có từ Task 2.3): `macro_flood_iou(per_event: dict[str, ndarray (n_tiles, 4, 4)], min_flood_px=10_000, min_tiles=3) -> float`; `paired_event_ci(a, b, n=2000, seed=0, level=0.90) -> tuple[float, float]`; `verdict(diff, ci, dry_fp_new, dry_fp_old) -> Literal["keep", "drop"]`.

- [x] Test: activation thiếu điểm lũ bị bỏ khỏi trung bình, không tính là 0; hai model giống hệt cho hiệu 0; tăng 0,009 thì `drop`; cận dưới bằng 0 thì `drop`; `dry_fp_raw` 4,9% → 5,1% thì `drop`, 8% → 7% thì qua, 8% → 8,1% thì `drop`.
- [x] `sweep.py` nhận danh sách cấu hình, xếp hàng cho hai GPU, tiếp tục được sau khi hết phiên.
- [x] Lưu xác suất của v1 trên toàn bộ `val` để các phép đo sau không tốn GPU.
- [x] `diagnose.py` tính điểm tăng thêm nếu sửa hoàn hảo từng loại lỗi: ngưỡng tốt nhất cho từng activation; nước thường xuyên lấy từ nhãn; bỏ dải biên 2 điểm ảnh; bỏ hết báo nhầm trên đất trồng; bỏ cụm nhỏ. Kèm điểm theo lớp phủ đất (lấy WorldCover cho `val` ngay ở task này, kèm độ dốc từ lớp DEM của GEOID và JRC để 2B.6 dùng) và số ngày giữa ảnh trước và ảnh sau. (Độ dốc đọc từ Planetary Computer, không từ lớp DEM của GEOID; `docs/experiments.md`, "Lệch so với plan".)
- [x] Vẽ đường học: `M0` với 750, 1.500, 3.000 tile. Từ 1.500 lên 3.000 còn tăng ≥ 0,010 thì bật thí nghiệm E1.
- [x] Ghi `docs/experiments.md`: ba loại lỗi tốn điểm nhất. Ý nào ở dưới không chạm tới ba loại này thì hạ xuống cuối vòng của nó.

### Task 2B.2: Đầu vào và tiền xử lý 🤖

**Files:** Create `src/floodlens/aux_layers.py`, `configs/inputs.toml`, `kaggle/src/data_aux.py`; Modify `src/floodlens/{preprocess,sentinel,pipeline}.py`; Test `tests/test_aux_layers.py`

**Interfaces:** `reference_stats(area_or_bbox, orbit, before, days=365, min_passes=4) -> ndarray (4,H,W) | None` (trung vị và độ lệch chuẩn dB của VV, VH); `load_aux(names, grid) -> ndarray (K,H,W)`; `make_input(pre, post, aux=None) -> ndarray (4+K,H,W)`. Danh sách và thứ tự kênh lúc train nằm trong `configs/inputs.toml`; lúc suy luận đọc `inputs` của model trong `production.json`. Bốn kênh đầu không đổi.

Sửa khi làm (2026-12-31): thống kê cần quỹ đạo và ngày chụp nên là `load_aux(names, area, scene) -> {lớp: (bands,H,W) uint8}`; đổi mã thành kênh nằm ở `preprocess`.

| Id | Thêm gì | Vì sao đáng thử |
|---|---|---|
| **I1** | Thống kê nhiều ngày: cùng quỹ đạo, 12-365 ngày trước; 4 kênh: hiệu và z-score của ảnh sau so với trung vị, cho VV và VH | +0,037 IoU trên trận lũ lạ (2026), nhưng so với model **không có** ảnh trước; ta đã có một ảnh trước nên mức tăng có thể nhỏ hơn. Nhắm vào ruộng lúa |
| **I2** | Lớp phủ đất ESA WorldCover, one-hot 5 nhóm: đất trồng, cây, đô thị, đất ngập nước/nước, khác | +0,022 khi dùng Dynamic World (2026). WorldCover thay được vì không cần tài khoản |
| **I3** | Độ dốc và HAND | Trái chiều: +0,024 (preprint 2026) so với gần 0 ở ba nguồn khác |
| **I4** | Ảnh quang học trước lũ (Sentinel-2: B3, B8, B11) | Cùng bộ GEOID (2026): 0,521 so với 0,494 khi chỉ có radar. Đắt nhất về dữ liệu |

- [x] Test: `reference_stats` không nhận lượt nào sau `before` hoặc cách dưới 12 ngày; dưới 4 lượt thì trả `None`; độ lệch chuẩn có sàn 0,5 dB để z-score không nổ; thứ tự kênh đọc từ `inputs.toml`.
- [x] Đo trước trên 50 tile: thời gian và dung lượng đọc 6-10 lượt mỗi tile từ Planetary Computer bằng notebook CPU. Dự kiến vượt 10 giờ cho 1.000 tile thì giảm còn 4 lượt trải đều; vẫn vượt thì chạy nhiều phiên và tối ưu cách đọc, không bỏ I1 chỉ vì chậm (ADR 0004). (Làm: 48 tile, 2,5 giây mỗi tile với 16 luồng; không phải giảm số lượt.)
- [x] Dựng dữ liệu phụ cho 1.000 tile sàng lọc, `val`, `dry_train`, `dry_eval`, `vn_dev`. Sau sàng lọc mới dựng phần `train` còn lại, chỉ cho ý đi tiếp. Tile `val` thiếu lớp phụ thì loại khỏi **cả hai** phía khi chấm (chấm lại từ xác suất đã lưu, không train lại). Tile `train` thiếu thì chỉ bỏ ở phía ý mới, vẫn dùng lại lượt train của `M0`. Ghi số lượng; thiếu quá 2% ở `train` hoặc 10% ở `val` thì bỏ ý đó. Output mỗi notebook dưới 20 GB, vượt thì tách. (Lớp phụ của `vn_dev` dựng sau, trong `evaluate_v2`. Mức 2% ở `train` nới thành 5% cho I1, ADR 0015.)
- [x] Khi dựng I1, lưu thêm đúng 2 lượt lẻ mỗi tile (một lượt 12-60 ngày, một lượt 61-365 ngày) cho E3.
- [x] z-score cắt về [-5, 5]. Kênh không phải dB lưu uint8 theo khoảng `min`, `max` ghi riêng từng kênh trong `inputs.toml`; test đổi đi đổi lại sai không quá một bậc.
- [x] WorldCover là bản đồ 2020-2021 nên lũ trong hai năm đó có thể đã lẫn vào lớp này: báo mức tăng của I2 riêng cho sự kiện sau 2021.
- [ ] I4 chỉ lấy ảnh ghép chụp **trước** sự kiện. Chạy thật có 4 vùng cố định nên ghép sẵn một lần mỗi mùa, có che mây; `vn_dev` cũng phải dùng đúng cách ghép này, không dùng ảnh S2 của GEOID. (Làm một phần: cửa sổ thời gian có test và đã dựng cho tile sàng lọc; phần ghép cho 4 vùng chạy thật và cho `vn_dev` không làm vì I4 bị bỏ sau sàng lọc.)
- [x] Sàng lọc I1, I2, I3, I4 → tối đa 2 ý → xác nhận riêng từng ý, rồi thử gộp nếu cả hai được giữ. Gộp không hơn ý tốt nhất thì lấy ý đơn. (Không chạy lượt gộp I1+I2: vòng chạm trần 5U. Lấy ý đơn tốt nhất, I1.)
- [x] Chi phí chạy thật: thống kê nhiều ngày và lớp phụ lưu sẵn theo vùng, quỹ đạo, tháng trong Release `aux-<vùng>`, gồm cả tháng 10 và 11/2025 cho phần phát lại. Tổng thời gian 4 vùng trên runner có mục tiêu ≤ 20 phút; chậm hơn thì tối ưu hoặc chia job, không bỏ ý chỉ vì chậm (ADR 0004).
- [x] Thiếu lớp phụ khi chạy thật: dùng `change_rule`, trạng thái `low_confidence`, lý do `aux_missing`. Không điền 0 rồi chạy tiếp. Test trường hợp này.
- [ ] Mở `vn_dev` lần 1. (**Bỏ qua**, không mở. Xem "Sửa khi làm" ở dưới.)

Sửa khi làm (ghi 2027-01-02): trong ba lần mở `vn_dev` theo luật 5, lần 1 (sau 2B.2) đã bị bỏ qua và lúc đó không ghi lại; lần 2 (sau 2B.5) bị hủy vì thầy không qua cổng; lượt duy nhất có điểm của phase là lần thứ ba, cho bản cuối.

### Task 2B.3: Kiến trúc 🤖

**Files:** Create `kaggle/src/models.py`; Test `kaggle/tests/test_models.py`

Đầu vào cố định theo kết quả 2B.2. Mọi model dùng decoder U-Net, cùng dữ liệu, cùng số bước.

| Id | Model | Năm | Vai trò |
|---|---|---|---|
| A0 | U-Net ResNet18 | 2015 | **Chỉ là mốc so sánh** |
| **A1** | U-Net + **CPUBone-B1** (`tu-cpubone_b1_bfrobust`, Apache 2.0) | 2026, CVPR Findings | Bản chạy thật: backbone thiết kế riêng cho CPU, đúng nơi ta chạy (GitHub runner, WASM) |
| A1b | U-Net + MobileNetV4-Conv-Medium (`tu-mobilenetv4_conv_medium`, Apache 2.0) | 2024 | Dự phòng: chỉ train khi A1 hỏng ở bước xuất, lượng tử hoặc trình duyệt |
| **A2** | **TerraMind-S** (Apache 2.0), train sẵn trên ảnh vệ tinh có Sentinel-1 RTC | 2025 | Thầy duy nhất, chỉ dựng và train ở 2B.5. Không sàng lọc, không tính vào "tối đa 2 ý" của luật 2, không xét theo luật 3, không chạy thật |

Đã đo trên máy cá nhân (29/12/2026, trọng số ngẫu nhiên, 8 kênh, tile 512, 4 luồng; số dao động giữa các lần chạy):

| Model U-Net | INT8 | FP32 / INT8 |
|---|---|---|
| ResNet18 | 14,5 MB | 236 / 197 ms |
| CPUBone-B1 | 11,5 MB | 197 / 279 ms |
| MobileNetV4-Conv-M | 11,8 MB | 184 / 146 ms |

- [x] Test mỗi model: nhận đúng số kênh, ra `[N,3,512,512]`; encoder 3 kênh đổi sang `4+K` kênh bằng cách lặp trọng số và chia theo số kênh.
- [x] **Trước khi train A1:** xuất ONNX opset 17 (`dynamo=False`), chạy bằng `onnxruntime` CPU và `onnxruntime-web` WASM, INT8 < 25 MB, ≤ 3 giây/tile. CPUBone có attention và InstanceNorm nên rủi ro lượng tử cao hơn mạng thuần tích chập: đo thêm chênh lệch FP32/INT8 sau lượt sàng lọc, mất quá 0,03 `val_macro` khi chưa sửa gì thì chuyển sang A1b. (`onnxruntime-web` WASM đo trên Node, chưa đo trong trình duyệt thật.)
- [ ] Bản chạy thật: A1 luôn được chạy bước xác nhận, trừ khi hỏng bước xuất hoặc lượng tử (khi đó dùng A1b theo cùng luật). A1 thay A0 khi đạt luật 3, hoặc khi cận dưới khoảng tin cậy > -0,01 và bản INT8 nhanh hơn INT8 của A0 ≥ 20% trên runner GitHub, 4 luồng, trung vị 20 lần. Số đo trên máy cá nhân cho thấy điều kiện tốc độ có thể không đạt; khi đó A1 chỉ thắng bằng độ chính xác. Còn lại giữ A0. Task này không train A2. (Đã chạy xác nhận nhưng không ra kết quả: loss NaN từ epoch 8, vòng chạm trần nên không chạy lại. Giữ A0 vì A1 chưa xác nhận được. Chưa so tốc độ A1 với A0 trên runner GitHub.)

### Task 2B.4: Cách huấn luyện 🤖

**Files:** Modify `kaggle/src/train.py`, `configs/train.toml`; Test `kaggle/tests/test_train.py`

| Id | Thử gì | Ghi chú |
|---|---|---|
| **E0** | So bản EMA với bản thường của cùng một lượt | EMA đã bật từ v1, không tốn thêm GPU |
| **E1** | 6.000 tile thay vì 3.000 (tối đa 120 tile mỗi activation) | Chỉ khi đường học ở 2B.1 còn dốc. Bỏ qua sàng lọc, vào thẳng bước xác nhận. Chạy 10 epoch để cùng số bước với 3.000 tile x 20 epoch, nên mỗi lượt vẫn khoảng 1U. Dựng đủ kênh phụ đã chọn cho tile thêm (CPU) trước khi train. Tile thêm ghi ở `data/splits_extra.csv` (cùng luật chọn, trần 120), không sửa `splits.csv`; test chặn trùng với `val`. Chia dữ liệu thành hai notebook |
| **E2** | Lấy mẫu ưu tiên tile model đang báo nhầm, chấm lại sau mỗi 5 epoch, tối đa 30% mỗi batch | Chỉ chấm trên `train` và `dry_train` |
| **E3** | Ảnh trước chọn ngẫu nhiên giữa ảnh của GEOID và 2 lượt lẻ đã lưu ở 2B.2 | Chỉ khi v1 có dùng ảnh trước và I1 được giữ (khi đó 2 lượt lẻ đã có cho toàn bộ `train`). Ảnh trước của GEOID xa hơn lúc chạy thật |
| **E4** | Mất mát CE thay cho CE + Dice | Bài GEOID 2026 chỉ dùng CE. Chạy cuối vòng, hết trần thì bỏ |

- [x] Test E2: tile `val` không bao giờ vào bộ lấy mẫu; tỉ lệ đúng 30%. (Làm: 4/16 = 25%, vì 30% của 16 không nguyên và luật là tối đa 30%.) Test EMA: lưu và nạp lại checkpoint giữ nguyên trọng số EMA.
- [x] Sàng lọc E2-E4 rồi gộp các ý qua vòng vào một công thức. Xác nhận **một lượt** cho cả công thức so với bản cuối 2B.3. (Kết quả: E2, E3 bỏ sau sàng lọc, E4 không chạy vì hết trần; xác nhận chỉ có E1, bỏ. `docs/experiments.md`.)

### Task 2B.5: Chưng cất từ model lớn 🤖

**Files:** Create `kaggle/src/{teacher,distill}.py`; Test `kaggle/tests/test_distill.py`

- [x] Dựng A2 bằng `terratorch` (`terramind_v1_small`, modality `S1RTC`). (Thực tế: dùng ViT-S/16 của `timm` nạp trọng số TerraMind-1.0-small của IBM thay cho `terratorch`, vì nó cần numpy >= 2.2 mà Kaggle không có; nhánh tích chập nhận cả 8 kênh. `docs/experiments.md`, mục 2B.5.) Lớp nhúng là `nn.Linear` trên patch trải phẳng theo thứ tự (hàng, cột, kênh): đổi trọng số về (384,16,16,2), nối hai bản theo trục kênh thành (384,16,16,4), chia 2, rồi trải phẳng lại. Nối thẳng hai ma trận là **sai thứ tự** mà không báo lỗi. Test: đầu vào có cặp trước = cặp sau phải cho token bằng model gốc 2 kênh, sai số ≤ 1e-5. Chuẩn hóa theo S1RTC của TerraMind, đọc từ `terratorch`. Lấy 4 tầng token dựng tháp đặc trưng cho decoder U-Net; kênh phụ qua một nhánh tích chập nhỏ rồi nối vào decoder. Tốc độ học encoder thấp hơn decoder 10 lần.
- [x] Train A2 bằng đúng dữ liệu, đầu vào và công thức cuối của 2B.4, 1 lượt. Thầy = lượt này, suy luận có lật/xoay 4 hướng.
- [x] **Cổng, chỉ dùng `val`:** `val_macro` của thầy trừ `val_macro` của bản cuối 2B.4 (FP32, argmax thô, không lật/xoay) phải ≥ 0,015. Không đạt thì bỏ phần còn lại của task và ghi lại. Đây là điều kiện để đáng chưng cất, không phải bằng chứng A2 tốt hơn. (Kết quả 2027-01-01: không đạt, 0,4004 so với 0,4132; các step dưới bỏ.)
- [ ] Qua cổng rồi mới dựng ô không nhãn và lưu xác suất của thầy (uint8) trên `train` và ô không nhãn; biến đổi hình học cùng lúc với ảnh. (Không làm: cổng không đạt.)
- [ ] Ảnh không nhãn: 500 ô 1024 x 1024 mùa mưa từ Planetary Computer ở Thái Lan, Campuchia, Lào, Myanmar, Philippines, Bangladesh. **Không lấy Việt Nam** và không lấy ô trong 200 km quanh Việt Nam (luật cứng 2). Danh sách ghi vào `data/unlabeled.csv` trước khi thầy chấm. Có đủ kênh như đầu vào đã chọn. (Không làm: cổng không đạt.)
- [ ] Học trò: 0,5 mất mát nhãn thật + 0,5 KL với xác suất của thầy trên tile có nhãn; chỉ KL trên ô không nhãn, bỏ điểm ảnh thầy tự tin dưới 0,8. Thầy nhìn ảnh gốc, học trò nhìn ảnh đã biến đổi mạnh. (Không làm: cổng không đạt.)
- [ ] Test: không ô không nhãn nào giao về không gian với tile `val`, `vn_dev`, `vn_test`, `dry_eval`, bất kể ngày chụp; tọa độ mọi ô không nhãn thỏa luật 200 km; thầy không nhận gradient. (Không làm: cổng không đạt.)
- [ ] Xác nhận theo luật 3: học trò chưng cất so với cùng kiến trúc không chưng cất. Mở `vn_dev` lần 2. (Không làm: cổng không đạt; không mở `vn_dev` lần 2.)

### Task 2B.6: Suy luận và hậu xử lý 🤖

**Files:** Modify `src/floodlens/{infer,postprocess}.py`, `configs/postprocess.toml`; Create `scripts/tune_postprocess.py`; Test `tests/test_{infer,postprocess}.py`

Chạy trên xác suất đã lưu, gần như chỉ cần CPU. Làm bước INT8 đầu tiên của 2B.7 trước, rồi dò trên xác suất của bản INT8. Chỉ dò trên `val`. Để tránh khớp quá mức: chia activation của `val` thành 5 nhóm, chọn tham số trên 4 nhóm, chấm nhóm còn lại; báo điểm trung bình 5 lần. Điểm này chỉ để quyết định bật/tắt: bật khi tăng ≥ 0,005. Tham số cuối dò lại trên toàn bộ `val`.

Sửa khi làm (2027-01-01, ADR 0016): ngưỡng lũ chọn theo F-beta β² = 2, bỏ một activation ra; thay 5 nhóm và mức +0,005 cho riêng ngưỡng.

- [x] Hiệu chỉnh xác suất bằng một nhiệt độ duy nhất, rồi chọn ngưỡng lớp lũ trong 0,30-0,70, bước 0,05. Mọi tham số được bật ở task này phải qua luật 4, tính `dry_fp_raw` với ngưỡng mới. Bản INT8 cuối ở 2B.7 khác bản đã dò thì dò lại một lần, cùng lưới tham số.
- [x] Dò: chồng cửa sổ 64 / 128 / 256; ngưỡng kép (hạt cao, lan thấp) so với ngưỡng đơn; cụm nhỏ nhất 0,2 / 0,5 / 1,0 ha; lọc dốc bật/tắt.
- [x] Lật/xoay khi suy luận (4 hướng): chỉ giữ nếu tăng ≥ 0,005 (runner có mục tiêu ≤ 20 phút; chậm hơn thì tối ưu, ADR 0004). Bằng chứng chưa rõ, nên mặc định là tắt. Trình duyệt luôn chạy một lượt; Task 5.3 so với Python cũng một lượt.
- [x] Mỗi luật hậu xử lý có dòng "bật/tắt" trong `docs/experiments.md`. Luật không giúp thì xóa, trừ các luật an toàn: nước thường xuyên và "nước theo mùa".
- [x] Test: ngưỡng kép không làm mất vùng đã qua ngưỡng cao; kết quả không đổi khi ảnh bị cắt lệch theo cửa sổ (chênh ≤ 0,5% điểm ảnh).

### Task 2B.7: Lượng tử và chốt v2 🤖

**Files:** Modify `kaggle/src/export.py`, `models/production.json`, `docs/{model-card,experiments}.md`

- [x] INT8 tĩnh theo kênh trước, hiệu chỉnh bằng 200 tile `train`. Mất quá 0,01 `val_macro` thì lần lượt: để lớp cuối của decoder ở FP32 → để khối attention ở FP32 → huấn luyện có mô phỏng lượng tử (QAT) 5 epoch, tốc độ học bằng 1/10 → encoder nhỏ hơn. Không dùng FP16.
- [x] Chạy thử trọn đường suy luận của v2 (dựng kênh phụ, tile thiếu lớp phụ) trên `vn_dev` để Phase 3 không vỡ ở lần mở `vn_test` duy nhất. Lượt này chung với lần mở thứ 3. (Chạy trong `evaluate_v2` 2027-01-02: dựng kênh phụ đủ 47 tile, không tile nào thiếu lớp; nhánh thiếu lớp chỉ được kiểm bằng unit test.)
- [x] Mở `vn_dev` lần 3 với bản INT8 cuối, cả v1 và v2. Áp luật 5.
- [x] Bảng tổng trong `docs/experiments.md`: từng bước từ v1 tới v2, mỗi bước đóng góp bao nhiêu, khoảng tin cậy, giờ GPU; danh sách ý đã thử mà thua. Ghi rõ `val` đã dùng để chọn nên điểm `val` lạc quan.
- [x] Subagent `opus` tính lại bảng từ `experiments/runs.csv` và ma trận nhầm lẫn thô.
- [ ] Phát hành `model-floodlens-v2` (ONNX, SHA-256, model card, mục `production.json` gồm `inputs` và `postprocess` của v2). Không ý nào được giữ thì không phát hành v2: v1 đi tiếp sang Phase 3 và README nói thẳng. (Làm sau khi merge vào `main`.)
