# CLAUDE.md: floodlens

Bản đồ nước lũ Việt Nam từ ảnh radar Sentinel-1: model tự huấn luyện trên Kaggle, tự chạy khi có ảnh mới, công bố cả tỉ lệ báo nhầm. Dự án cá nhân cho CV, chi phí 0 USD.

**Trạng thái:** xong Phase 0 (`docs/adr/0001-kha-thi.md`), Phase 1, Phase 2 (release `model-unet-r18-v1`, `docs/model-card-v1.md`) và Phase 2B (release `model-floodlens-v2`, `docs/model-card.md`), tiếp theo là Phase 3 (Phase 4 chạy song song được; một phần Task 4.1 đã làm, ADR 0017). Làm tiếp thì đọc `docs/tien-do.md` trước. Cập nhật dòng này khi xong mỗi phase.

## Đọc gì

- **Plan:** mục lục `docs/superpowers/plans/2026-12-29-floodlens.md`. Mỗi session chỉ đọc `phases/00-shared.md` và file phase đang làm. Xong bước nào đánh `- [x]` bước đó.
- **Spec:** `docs/superpowers/specs/2026-12-29-floodlens-design.md`. **Nguồn, số liệu:** `docs/research/2026-12-29-research.md`; phương pháp cải thiện model: `docs/research/2026-12-29-model-research.md`. **Quyết định sau này:** `docs/adr/`.
- Spec và plan mâu thuẫn thì theo spec. Code và plan mâu thuẫn thì kiểm thực tế, ghi ADR rồi sửa plan.

## Luật cứng

1. **0 USD.** Không API trả phí, dịch vụ cần thẻ, runner lớn, bản dùng thử. Có khả năng phát sinh phí thì dừng và hỏi.
2. **Không cho sự kiện Việt Nam nào vào tập train hoặc val.** Bộ GEOID-Flood để 249 tile EMSR848 trong split `train` của họ: luôn dùng split của repo này, không dùng split hay checkpoint của họ.
3. **`vn_test` bị khóa** tới Task 3.2. Trước đó không đọc, không vẽ, không tính điểm trên nó. Chọn model, ngưỡng, hậu xử lý chỉ bằng `val`; `vn_dev` chỉ để chặn bản tệ hơn, mỗi lần mở ghi vào `experiments/dev_uses.csv`.
4. Không sửa ngưỡng sau khi thấy kết quả. Muốn đổi thì viết ADR, và ghi rõ trong README là đã đổi sau khi xem.
5. **Luôn báo cáo cạnh baseline** `change_rule`, Otsu và GFM, kể cả khi model thua.
6. Nhãn suy ra từ chính ảnh Sentinel-1 đó thì gọi là "mức đồng thuận với chuyên viên", không gọi là độ chính xác. Chỉ dùng lớp `observedEvent`, không dùng `modelledEvent`.
7. **Đây không phải hệ thống cảnh báo.** Web và README viết "nước mới xuất hiện, chưa kiểm chứng", kèm giờ chụp ảnh và link nguồn chính thức. Không viết "cảnh báo", "thời gian thực", "đầu tiên", "duy nhất". Không có người kiểm tay thì ghi rõ là không có.
8. Thiếu ảnh, ảnh lỗi hoặc số liệu lạ thì trạng thái là `no_data` hoặc `low_confidence`, không bao giờ hiện thành "không ngập".
9. **Tự làm tối đa, người dùng làm tối thiểu.** Tạo repo, push, PR, merge, tag, Pages, Kaggle: Claude tự làm theo điều kiện ở `phases/00-shared.md`. Không commit dữ liệu gốc, model, `runs/`, `.env`, token.

## Quy ước

- Python 3.12 + `uv`; web Node 22 + `pnpm`. Identifier tiếng Anh; plan, ADR tiếng Việt; README tiếng Anh kèm `README.vi.md`; web song ngữ, hai file ngôn ngữ đủ khóa như nhau.
- Kiểu dữ liệu chuẩn ở `src/floodlens/types.py`. Tiền xử lý chỉ có một bản ở `src/floodlens/preprocess.py`, dùng chung cho train, chạy thật và sinh mẫu cho web.
- Backscatter lưu dạng tuyến tính ở file gốc, đổi sang dB đúng một chỗ. Trục mảng luôn là `(kênh, hàng, cột)`, bốn kênh đầu `pre_vv, pre_vh, post_vv, post_vh`, kênh phụ theo `inputs` của từng model trong `models/production.json` (lúc train: `configs/inputs.toml`).
- Unit test không gọi mạng, dùng raster nhỏ tự tạo. Test có mạng đánh dấu `@pytest.mark.network`, CI thường bỏ qua.
- Action ghim theo SHA. Dùng `pull_request`, không dùng `pull_request_target`.
- Code tối giản. Shortcut ghi `# shortcut: <giới hạn>, <khi nào nâng cấp>`.
- Thí nghiệm model: ghi giả thuyết vào `experiments/runs.csv` trước khi chạy, giữ/bỏ theo luật ở `phase-2b-toi-uu.md`, công bố cả ý thua. Phương pháp mới lấy từ 2024 trở lại đây.
- Không dùng Ultralytics (AGPL). Kiểm giấy phép trọng số pretrained trước khi thêm model.

## Chạy ở đâu

- **Kaggle:** dựng dữ liệu bằng notebook CPU (không tốn quota GPU), train và đo bằng T4 x2. Notebook sinh từ `kaggle/src/*.py`, không sửa tay.
- **Máy cá nhân (Windows 11, RTX 3050 4 GB):** viết code, test, làm web. Không train để lấy số liệu công bố.
- **GitHub Actions:** CI, build ảnh Docker, chạy định kỳ, Pages.
- Đọc một vùng ảnh từ Planetary Computer mất khoảng 70 giây từ Việt Nam: đọc song song, có timeout, lưu cache ở `runs/cache/`.
- In tiếng Việt từ Python trên Windows cần `PYTHONUTF8=1`.

## Lệnh (có từ Phase 1)

```bash
uv sync --all-extras
uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest -q -m "not network"
uv run floodlens run --area hue --since 2026-12-20 --out runs/live
uv run python kaggle/build_notebooks.py          # sinh lại notebook
uv run python scripts/kaggle_run.py sweep        # train trên Kaggle (configs/sweep.toml), tải kết quả về runs/
pnpm -C web dev
```

## Skill theo việc

- Code: `superpowers:test-driven-development`. Lỗi: `superpowers:systematic-debugging`. Trước khi báo xong: `superpowers:verification-before-completion`.
- UI: người dùng gõ `/design` (Task 5.1), dự phòng `hallmark`. Biểu đồ: `dataviz`. Sơ đồ: `diagram-design`.
- Quyết định khó, đổi plan, kiểm số liệu trước khi công bố: subagent `opus`.

## Contributors

Repo chỉ có **một** contributor là chủ repo. Commit dùng identity trong git config của repo; không thêm `Co-Authored-By`, "Generated with Claude Code" hay trailer tương tự vào commit, PR, release. Không dùng bot tự mở PR hoặc commit vào `main` (không bật `dependabot.yml`; cập nhật dependency làm tay). `gh pr merge` phải kèm `--author-email` là email noreply.
