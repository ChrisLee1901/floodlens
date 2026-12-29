# Tiến độ (cập nhật 2026-12-29 17:15, trước khi tắt máy)

Nhánh đang làm: `phase-0` (đã push, `main` còn thiếu các commit mới). Repo: https://github.com/ChrisLee1901/floodlens

## Đang dở ở đâu

Phase 0, Task 0.5: lần train **ADJUST** của tiêu chí 2 (`docs/adr/0011-adjust-tieu-chi-2.md`).

- Dữ liệu trên Kaggle **xong** (commit `bc01240`, 0,94 giờ CPU): `train` 1.269/1.500, `dry_train` 128/128, `val` 94/100, `vn_dev` 47/51. `change_rule` vẫn -19/3.
- Notebook `danhthin/floodlens-train-a`: **đang xếp hàng** chờ GPU lúc 17:15. Nó tự chạy trên Kaggle dù máy tắt.
- Đánh giá (`evaluate`) **chưa chạy**: phải chạy tay (lệnh theo dõi trên máy đã dừng).

## Làm tiếp (theo thứ tự)

1. Bám theo train, tải kết quả: `uv run python scripts/kaggle_run.py train`. Lệnh này không train lại nếu đã xong; nếu phiên bị ngắt thì chạy tiếp từ checkpoint. Nếu báo quá `MAX_GPU_HOURS = 3.7` thì dừng, xem lại trần 6 giờ GPU của Phase 0.
2. Chạy đánh giá: `uv run python scripts/kaggle_run.py evaluate`, rồi commit `experiments/dev_uses.csv`.
3. Chép `runs/kaggle/evaluate/{evaluation,per_tile,val_per_tile}.json` và `runs/kaggle/train-a/{metrics.csv,env.json}` vào `experiments/eval-probe-v2/`, commit.
4. Phân xử theo ADR 0011 (model FP32 trừ `change_rule` trên `vn_dev`): ≥ +0,03 GO; 0 đến dưới +0,03 ADJUST thành công; < 0 NO-GO thì **dừng và hỏi chủ repo**. Không làm tròn.
5. Release mới `model-probe-v2` (pre-release, quét secret trước), sửa `configs/probe_model.toml`.
6. Đo lại tiêu chí 3 và 5:
   - `PYTHONUTF8=1 uv run python scripts/probe_rice.py --out experiments/dry_fp-probe-v2.json --model fp32=runs/kaggle/evaluate/model-fp32.onnx --model int8_per_channel=runs/kaggle/evaluate/model-int8.onnx`
   - `node scripts/wasm/bench.mjs runs/kaggle/evaluate/model-int8.onnx runs/kaggle/evaluate/sample_input.bin`
7. Subagent `opus` tính lại bảng từ dữ liệu thô, rồi viết `docs/adr/0001-kha-thi.md`; đánh `[x]` Task 0.5.
8. Review cả nhánh, mở PR `phase-0`, đợi `ci-ok`, `gh pr merge --merge --author-email <email noreply trong git config>`, sửa dòng Trạng thái trong `CLAUDE.md`, kiểm contributors chỉ có chủ repo, xóa `.superpowers/sdd/phase-0-kha-thi/`.

## Đã xong

- [x] Task 0.1 khóa split
- [x] Task 0.2 repo, CI, ảnh, baseline, mặt nạ (gồm Task 1.1-1.3 của Phase 1 và một phần 1.4)
- [x] Task 0.3 model thử v0, ONNX, INT8
- [x] Task 0.4 độ lệch ảnh, báo nhầm mùa khô, runner
- [x] Sửa tiêu chí 1: train lại trên ảnh Planetary Computer (model v1, ADR 0010)
- [x] ADR 0011 và code cho 1.500 tile + `dry_train` (đã review)
- [x] Dựng dữ liệu cho lần ADJUST

## Số liệu đã có (model v1; model v2 sẽ thay)

| Tiêu chí | Số | Kết quả |
|---|---|---|
| 1. Lệch PC - GEOID | VV +0,60 dB, VH +1,31 dB | ADJUST (giữ nguyên) |
| 2. Model trừ `change_rule` trên `vn_dev` | +0,029958507, khoảng 95% [-0,0098; +0,0609] | ADJUST: đang train lại |
| 3. `dry_fp_raw` | 3,68% (sau mùa vụ 0,45%) | GO, đo lại với v2 |
| 4. Runner 4 vùng | 3,0-4,8 phút, 5/5 | GO, không cần đo lại |
| 5. INT8 per_channel | mất 0,001; 14,5 MB; 1,8-2,2 giây/tile (Node WASM) | GO, đo lại với v2; chưa thử trình duyệt thật |

GPU đã dùng: 2,08/6 giờ (trước lần train ADJUST).

## Phải ghi trong ADR 0001

- Cả ba lần xem `vn_dev`, kèm ngưỡng `change_rule` mỗi lần: v0 so với -21/3 là +0,054 (baseline lệch ảnh, không tính là GO; so với -19/3 là -0,060), v1 là +0,030, v2.
- Khoảng tin cậy chứa 0 thì ghi "chưa có bằng chứng model tốt hơn".
- Chỉ một sự kiện, tile kề nhau nên khoảng tin cậy hẹp quá; điểm tính trước hậu xử lý.
- `dry_fp` theo mùa khác nhiều (v1: tháng 1 là 5,8%, tháng 6 là 1,6%).
- INT8 per_tensor đã trượt (mất 0,0155).

## Việc nhỏ còn nợ (không chặn)

- Khóa cache reference JSON thiếu `DARK_VH`; `evaluate.py` log tiêu chí 5 chưa nhắc ADR 0011.
- Phase 1 còn `run_pass`/pipeline (Task 1.4).
