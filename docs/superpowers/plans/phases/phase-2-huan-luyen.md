# Phase 2: Huấn luyện bản mốc trên Kaggle

**Mục tiêu:** Bản mốc v1: model ONNX INT8 có hồ sơ huấn luyện công khai. Phase 2B cải thiện từ bản này; v1 cũng là phương án dự phòng để v0.1 luôn có model.
**Phụ thuộc:** 1.3. **Song song:** cả phase ∥ Phase 4 và Task 5.1.
**Xong khi:** Release `model-unet-r18-v1` có ONNX, SHA-256 và model card; notebook Kaggle xem được công khai.

> **Giới hạn thời gian (ADR 0004):** quá mốc thì không đánh fail và không loại chỉ vì chậm. Nâng mức, ghi số đo thật, rồi tối ưu. Xem mục "Giới hạn thời gian" trong `00-shared.md`.

## Cách chạy phase này bằng Sonnet

**Trước khi chạy:** Task 1.1 và 1.3 đã merge vào `main`; còn quota GPU.

1. Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`.
2. Dán prompt:

```
Dùng skill superpowers:subagent-driven-development để thực thi
docs/superpowers/plans/phases/phase-2-huan-luyen.md.
Chỉ đọc: CLAUDE.md, docs/superpowers/plans/phases/00-shared.md và file phase này.
Chỉ mở spec/research khi một task ghi rõ cần, hoặc khi plan chưa rõ.
Làm trên nhánh `phase-2` tách từ main (hoặc nhánh `task-<id>` nếu chạy song song bằng worktree).
Tự làm hết, kể cả push, merge vào main, tạo repo, gắn tag và chạy Kaggle, theo mục
"Tự làm và khi nào hỏi" trong 00-shared.md. Dừng và hỏi tôi ở step có nhãn 👤.
Đánh dấu [x] từng step khi xong. Commit theo từng task.
Xong phase thì cập nhật dòng Trạng thái trong CLAUDE.md và tự merge vào main.
```

3. Bị ngắt giữa chừng: mở session mới, dán lại đúng prompt trên, thêm dòng "Làm tiếp từ step chưa đánh dấu".
4. Xong phase: gõ `/clear`. Chạy `/graphify . --update` nếu repo đã có `graphify-out/`. Sang phase kế theo bản đồ trong mục lục plan.

---

### Task 2.1: Dựng dữ liệu đầy đủ 🤖

**Files:** Modify `kaggle/src/data.py` (tile `dry_train` đã do `data.build_dry` dựng, không tạo file mới); Test `kaggle/tests/test_data.py`

- [ ] Notebook `data` (CPU) dựng hết `train` và `val` theo `data/splits.csv`: nhãn GEOID, điểm ảnh đọc từ Planetary Computer bằng `pc_tile` (ADR 0010), không dùng điểm ảnh GEOID. Tile thiếu lượt bay hoặc ghép nhiều quỹ đạo thì bỏ và ghi số lượng (Phase 0 ước tính bỏ khoảng 10-20%); lỗi mạng thì đọc lại hoặc chạy tiếp phiên sau, không bỏ. `data/splits.csv` có 3.000 tile `train` và 687 tile `val`, mỗi tile 5 MB; ghi số tile thật. Ghi theo từng phần, không giữ hết trong RAM. Từ chối chạy nếu danh sách có tile `vn_test`, hoặc nếu có tile `dry_train` giao về không gian với `vn_test`.
- [ ] Thêm tile `dry_train` đọc từ Planetary Computer bằng `floodlens.dry`, dùng `floodlens.preprocess`, không viết lại.
- [ ] Test đổi uint8 rồi đổi lại: sai số tối đa 0,1 dB; NaN giữ nguyên là không dữ liệu.
- [ ] Ghi `data_report.json`: số tile, tỉ lệ điểm ảnh mỗi lớp, số tile bị loại và lý do. Output dưới 20 GB.

### Task 2.2: Vòng huấn luyện 🤖

**Files:** Modify `kaggle/src/train.py`; Create `configs/train.toml`; Test `kaggle/tests/test_train.py`

- [ ] Test trên CPU với 4 tile giả: loss giảm sau 20 bước; ngắt giữa chừng rồi chạy tiếp cho cùng epoch kế.
- [ ] Augmentation: lật, xoay 90 độ, nhiễu speckle nhân, lệch dB ±1 cho từng ngày chụp. Lật/xoay áp dụng cùng lúc cho 4 kênh và nhãn.
- [ ] 20 epoch cho mọi lượt đủ dữ liệu (`configs/train.toml`), checkpoint tốt nhất theo `val_macro` (trọng số EMA, argmax). AMP, DDP hai T4, AdamW, cosine, EMA trọng số 0,999; lấy mẫu cân bằng tile có lũ / không lũ / mùa khô.
- [ ] Mỗi epoch ghi `metrics.csv`; cuối cùng `curves.png`, `samples.png`, `env.json` (GPU, phiên bản gói, commit, SHA-256 của splits).
- [ ] Cố định seed = 0 cho mọi lượt. Mỗi cấu hình chỉ chạy 1 seed.

### Task 2.3: Các lượt so sánh 🤖

Tối đa 12 giờ GPU cho cả Phase 2. Hết thì không bỏ: nâng mức, chạy tiếp ở quota sau và tìm cách rút ngắn (ADR 0004). Mục đích: chọn baseline v1 trong ba bản; cải thiện model là việc của Phase 2B.

| Lượt | Đổi gì | Trả lời câu hỏi |
|---|---|---|
| A | U-Net R18, trước + sau, có `dry_train` | Cấu hình đầy đủ |
| B | Chỉ ảnh sau | Ảnh trước đáng giá bao nhiêu |
| C | Bỏ `dry_train` | Có giảm báo nhầm ruộng lúa không |

- [ ] Viết `macro_flood_iou` trong `src/floodlens/metrics.py` theo chữ ký và luật 1 ở `phase-2b-toi-uu.md` (đọc riêng hai chỗ đó), có test. Mỗi giá trị của `per_event` là chồng ma trận `(n_tiles, 4, 4)`, để đếm được `min_tiles`.
- [ ] Tên lượt trong code: A = `full`, B = `post_only`, C = `no_dry`. Trước khi chạy, ghi giả thuyết của ba lượt vào `experiments/runs.csv` (cột theo luật 7 của `phase-2b-toi-uu.md`).
- [ ] Lượt B vẫn nhận 4 kênh: nhân hai kênh trước với 0 **bên trong model**, nên ONNX giữ nguyên đầu vào và chạy được nếu B thắng. Test: đổi ảnh trước không làm đổi kết quả của B.
- [ ] Ghi bảng `docs/ablation.md`: `val_macro`, `dry_fp_raw`, `dry_fp_final`, giờ GPU.
- [ ] **Chọn v1 trong A, B, C (luật chốt 2026-12-29, không sửa sau khi thấy kết quả):**
  1. Loại bản có `dry_fp_raw` > 5%. Cả ba đều > 5% thì chỉ giữ các bản cách bản thấp nhất không quá 1 điểm phần trăm.
  2. Trong các bản còn lại, lấy `val_macro` cao nhất. Bản nào kém bản cao nhất dưới 0,01 thì coi là ngang điểm; giữa các bản ngang điểm, lấy `dry_fp_raw` thấp nhất.
  3. v1 là baseline cho Phase 2B. Ghi vào `docs/ablation.md`: bản nào thắng, theo bước nào, và chênh nhỏ có thể chỉ do seed.
- [ ] Đo `vn_dev` một lần cho v1 và ghi vào `experiments/dev_uses.csv`. Lần mở này nằm ở cuối `evaluate` của Task 2.4 (ADR 0014), đánh dấu step này lúc đó.

### Task 2.4: Xuất và phát hành model 🤖

**Files:** Create `kaggle/src/export.py`, `models/production.json`, `docs/model-card.md`; Test `tests/test_export.py`

- [ ] ONNX FP32 khớp PyTorch: chênh logit tối đa 1e-3. INT8 lượng tử tĩnh, hiệu chỉnh bằng 200 tile `train`; bắt đầu từ lượng tử theo kênh; mất quá 0,01 flood IoU gộp trên `val` (báo thêm mức mất `val_macro`) thì lần lượt: để lớp cuối của decoder ở FP32 → encoder nhỏ hơn. Không dùng FP16. `vn_dev` chỉ để loại: bản đã chọn mất quá 0,01 ở đó thì theo ADR 0014.
- [ ] Cập nhật `models/production.json` theo schema ở `00-shared.md` (chưa có thì tạo), gồm `inputs` 4 kênh và `postprocess` của v1. Mã nạp model từ chối file sai SHA-256.
- [ ] Đẩy notebook `train` ở chế độ công khai; mở link khi chưa đăng nhập để xác nhận xem được log và đường cong.
- [ ] Phát hành Release `model-unet-r18-v1`, rồi sang Phase 2B. Model card ghi: dữ liệu, giấy phép, cách dùng đúng, chỗ hay sai, ô "vn_test: chưa mở".
