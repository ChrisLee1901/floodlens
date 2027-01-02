# Ràng buộc và giao diện chung

Đọc file này trước mỗi phase.

## Ràng buộc

- **0 USD:** repo public, runner tiêu chuẩn, không dịch vụ cần thẻ. Artifact giữ 3 ngày.
- Python 3.12, `uv`; Node 22, `pnpm`. Gói chính: `rasterio`, `numpy`, `pystac-client`, `onnxruntime`; phần train thêm `torch`, `segmentation-models-pytorch==0.6.0`, `timm==1.0.32` (extra `train`; CPUBone cần timm ≥ 1.0.29). Extra `train` cài cả ở máy cá nhân và CI (bản CPU) để chạy `kaggle/tests`, không có trong ảnh Docker. Riêng `terratorch==1.2.17` chỉ cài trong notebook `teacher`, không đưa vào `pyproject.toml`. Notebook in phiên bản gói và dừng nếu sai.
- Model chạy thật: ONNX INT8 dưới 25 MB, opset 17, đầu vào `[N,4+K,512,512]` float32 (K kênh phụ theo `inputs` của chính model đó trong `production.json`; v1 có K = 0), đầu ra `[N,3,512,512]` logit.
- Trang Pages dưới 300 MB (trần của GitHub là 1 GB).
- Ghi nguồn ở README và web: "Contains modified Copernicus Sentinel data", "Copernicus EMS © European Union", "GEOID-Flood CC BY 4.0", "EC JRC/Google", "ESA WorldCover CC BY 4.0", nguồn bản đồ nền.

## Giới hạn thời gian (ADR 0004, người dùng chốt 2026-12-29)

Áp dụng cho mọi mốc thời gian trong plan (runner, trình duyệt, giờ GPU, timeout job và mạng):

- Quá mốc thì **không** đánh fail, không NO-GO, không loại ý hay model chỉ vì chậm. Nâng timeout hoặc mức cho chạy xong, rồi tìm cách tối ưu (cache, chia job, chạy song song, đọc ít dữ liệu hơn).
- Mốc cũ giữ làm **mục tiêu**. Luôn công bố số đo thật và ghi rõ đạt hay chưa đạt mục tiêu.
- Không nâng được giới hạn cứng của nền tảng: Kaggle 30 giờ GPU mỗi tuần và 12 giờ mỗi phiên (hết thì chạy tiếp phiên sau hoặc tuần sau), GitHub Actions 6 giờ mỗi job (chia job).
- Luật 0 USD và ngưỡng chất lượng (IoU, `dry_fp`, độ mất điểm INT8) không đổi theo mục này.

## Tự làm và khi nào hỏi

Người dùng cho phép (2026-12-29), chỉ cho repo này: tạo repo GitHub public `floodlens`, commit, push, PR, merge `main`, bật Pages và bảo vệ nhánh, gắn tag, phát hành, đăng ảnh GHCR, chạy Kaggle. Không hỏi lại.

**Điều kiện, Claude tự kiểm:**
- Merge khi check bắt buộc xanh và một subagent đã review diff. Không ép merge khi đỏ, không force-push `main`, không ghi đè tag.
- Trước lần push đầu và mỗi tag: quét secret, xem danh sách file công khai. Commit bằng email noreply của GitHub, đặt trong git config của repo.
- Trước tag: CI trên `main` xanh, đã thử README từ thư mục sạch, số trong README khớp file kết quả.

**Chỉ dừng để hỏi (👤) khi:** cần đăng nhập hoặc tạo token; Phase 0 ra NO-GO; có thể phát sinh phí; phải phá luật cứng trong `CLAUDE.md`. Gộp mọi câu hỏi vào một lần và làm tiếp việc không phụ thuộc. Lựa chọn khác thì tự quyết, ghi ADR.

## Các tập dữ liệu (khóa ở Task 0.1, file `data/splits.csv`)

Nguồn: `tile_catalog.parquet` của GEOID-Flood v1.1. Mã tile: `<event_id>-<tile_id>-<bbox_id>`.

| Tập | Luật chọn | Số tile |
|---|---|---|
| `vn_test` | `EMSR848`, `tile_id` ∈ {5, 6, 11, 12, 13, 15}; ô trùng nhau chỉ giữ một: `invalid_pixel_frac` nhỏ nhất, bằng nhau thì `tile_id` nhỏ nhất | 33 dòng → 25 ô |
| `vn_agree` | `EMSR848`, `tile_id` khác, bỏ ô chồng lên `vn_test` | 280 trước khi bỏ |
| `vn_dev` | `EMSR754` | 51 |
| `dropped` | sự kiện VN còn lại (`EMSR399`, `EMSR450`, `EMSR844`), và activation khác có tile cách Việt Nam dưới 200 km trong vòng 30 ngày của EMSR754 hoặc EMSR848 | ≥ 19 |
| `val` | Gộp các activation có tile giao nhau thành nhóm; xếp nhóm theo SHA-256 của `event_id` nhỏ nhất; lấy lần lượt tới khi ≥ 12% số activation. Tối đa 60 tile mỗi activation | khoảng 600-800, số thật ghi ở Task 0.1 |
| `train` | phần còn lại (5.458 ứng viên với trần 60 tile mỗi activation, trước khi trừ `dropped`). Chỉ lấy tile có `valid_proportion` trung bình trên 16 chip không chồng nhau (`s1rtc` ảnh sau) ≥ 0,10; tile còn lại ghi `dropped`, lý do `low_valid_label` (ADR 0002). Trong mỗi activation: xếp theo `positive_proportion` trung bình (tổng nước, gồm cả nước thường xuyên và lũ) giảm dần (`data_tiles_s256_st128.csv`, chỉ dòng `s1rtc` ảnh sau; bằng nhau thì theo mã tile), rồi lấy xen kẽ cao nhất, thấp nhất, cao nhì, thấp nhì... để có cả tile gần như khô. Sau đó lấy xoay vòng mỗi activation một tile, activation xếp theo SHA-256 của `event_id`, tới khi đủ | 3.000 |

Test phải báo lỗi khi: `train` và `val` chung `event_id` hoặc có tile giao nhau; tile Việt Nam lọt vào `train`/`val`.

**Ảnh của `train` và `val`:** điểm ảnh đọc từ Planetary Computer, đúng hai lượt bay ghi trong `s1_pre_products` và `s1_post_products`, nhãn GEOID (ADR 0010). Dò ngưỡng `change_rule` cũng trên ảnh này. Điểm thiếu ảnh ở một trong hai lượt có nhãn 255. Tile thiếu lượt hoặc ghép nhiều quỹ đạo thì bỏ và ghi số lượng, nên số tile thật ít hơn bảng trên. Không lấy điểm ảnh GEOID thay vào.

**Cặp ảnh khi chấm (`vn_dev`, `vn_test`):** đọc từ Planetary Computer đúng như chạy thật: ảnh sau là lượt ghi trong `s1_post_products`, ảnh trước do `pick_reference` chọn; nhãn vẫn của GEOID. Lý do: 0/33 dòng `vn_test` có ảnh trước của GEOID cách 12-60 ngày cùng quỹ đạo (thực tế 114-366 ngày). Model và mọi baseline dùng cùng cặp ảnh. Cặp ảnh gốc của GEOID chỉ báo ở cột phụ. Ô không có ảnh trước hợp lệ thì loại và ghi số lượng. Độ phủ và tỉ lệ tối tính trên điểm hợp lệ của ảnh sau; lượt phủ dưới 0,9 lần lượt phủ tốt nhất bị bỏ (ADR 0003).

**Tile là 1024 x 1024:** train cắt ngẫu nhiên 512, đánh giá đủ bốn phần tư.

`dry_train`: 8 lượt tháng 1, 2, 6 năm 2025 ở `quang-nam` (3), `quang-ngai` (3), `le-thuy` (2). **Không lấy `hue`:** 15/25 ô `vn_test` nằm trong vùng đó. Bỏ mọi tile giao về không gian với `vn_test`, bất kể ngày chụp; test chặn việc này. `dry_train` có chồng vị trí với `vn_agree` (khác ngày, không có nhãn lũ): chấp nhận, và ghi cạnh số `vn_agree`. Với `dry_train`, nhãn là nước thường xuyên theo JRC, còn lại là nền. `dry_eval`: 8 lượt tổng cộng, 2 lượt mỗi vùng, cùng tháng năm 2026. Trước khi dùng phải bỏ lượt mà GFM báo lũ. Ngày các lượt ghi vào `data/dry_passes.csv` **trước** khi chạy bất kỳ dự đoán nào.

**Tỉ lệ báo nhầm `dry_fp`** = điểm ảnh đất trồng bị đoán lớp 2 ÷ điểm ảnh đất trồng hợp lệ, bỏ nước thường xuyên, gộp toàn bộ `dry_eval`. `dry_fp_raw` đo trước luật "nước theo mùa"; `dry_fp_final` đo sau. `dry_eval` dùng cho cổng chặn ở Phase 2B nên không còn là tập hoàn toàn mới: ghi rõ khi công bố. Chọn model và cổng duyệt dùng `raw`; quyết định bản chạy thật dùng `final`. Luôn báo cả hai.

`dry_fp_raw` đo sau luật dốc và lọc cụm 0,5 ha, trước luật "nước theo mùa"; luật theo mùa chạy sau lọc cụm. GFM vừa lọc ngày vừa là baseline nên `dry_fp` (nhất là của GFM) nhiều khả năng lạc quan: ghi cạnh số (ADR 0005). Nhãn `dry_train`: điểm GFM báo lũ là 255 (bỏ qua), không phải nền. Web và README luôn hiện `seasonal_km2` cạnh `flood_km2` và ghi rõ: lũ trên ruộng hay ngập trong 20/12-31/8 có thể hiện thành "nước theo mùa".

## Bốn vùng chạy thật (`configs/areas.toml`)

Mỗi vùng khoảng 40 x 40 km. Tọa độ chính xác chốt ở Task 1.2, phải phủ các mốc này:

| `id` | Tên | Phải chứa (kinh, vĩ độ) |
|---|---|---|
| `hue` | Đồng bằng Huế | 107.58, 16.47 |
| `quang-nam` | Hạ lưu Vu Gia - Thu Bồn | 108.25, 15.88 |
| `quang-ngai` | Hạ lưu Trà Khúc | 108.80, 15.12 |
| `le-thuy` | Lệ Thủy, sông Kiến Giang | 106.79, 17.22 |

## Kiểu dữ liệu (`src/floodlens/types.py`)

```python
Status = Literal["ok", "low_confidence", "no_data"]
CLASSES = {"background": 0, "permanent": 1, "flood": 2, "seasonal": 3, "nodata": 255}  # 3 chỉ do hậu xử lý tạo

@dataclass(frozen=True)
class Area:
    id: str; name_vi: str; name_en: str
    bbox: tuple[float, float, float, float]      # EPSG:4326
    epsg: int                                    # lưới UTM 10 m của vùng

@dataclass(frozen=True)
class Scene:                                     # một lượt bay, đã ghép các lát cùng quỹ đạo
    id: str                                      # "<area>_<YYYYMMDDTHHMM>_<relorbit>"
    area: str; acquired: datetime                # UTC, có tzinfo
    platform: str; relative_orbit: int
    items: tuple[str, ...]                       # id STAC

@dataclass(frozen=True)
class PassResult:
    scene_id: str; reference_id: str | None
    status: Status; reasons: tuple[str, ...]
    model: str                                   # ví dụ "unet-r18-v1" hoặc "change-rule-v1"
    flood_km2: float | None; seasonal_km2: float | None; permanent_km2: float | None
    valid_fraction: float
    rule_iou: float | None                       # đồng thuận giữa model và change_rule
    files: dict[str, str]                        # tên -> SHA-256
```

Mã lý do: `no_reference`, `low_coverage`, `read_failed`, `drift_vv`, `drift_vh`, `rule_disagreement`, `area_jump`, `model_missing`, `aux_missing`.

## Hàm dùng chung

| Hàm | File |
|---|---|
| `to_db(linear) -> ndarray`, `normalize(db) -> ndarray`, `make_input(pre, post, aux=None) -> ndarray (4+K,H,W)` | `preprocess.py` |
| `find_scenes(area, start, end) -> list[Scene]`, `pick_reference(scene, candidates, area=None) -> Scene \| None` (`area` cho tile không có trong `areas.toml`), `read_scene(scene, area) -> ndarray (2,H,W)` tuyến tính, NaN ngoài vùng ảnh | `sentinel.py` |
| `otsu(post) -> mask`, `change_rule(pre, post, vh_max, drop_min) -> mask` | `baselines.py` |
| `predict(session, x) -> ndarray (3,H,W)` xác suất, cửa sổ 512 chồng 64, trộn mép | `infer.py` |
| `context.load(area, year=None) -> Context` (year của lượt bay; mặc định năm hiện tại): chỉ tải file dựng sẵn theo `configs/prebuilt.toml`, kiểm SHA-256, thiếu thì `MissingAux`. `seasonal` là `(9, H, W)` theo tháng 12, 1-8; dựng bằng `scripts/build_aux.py` (ADR 0006) | `context.py` |
| `load_stats(area, orbit, before) -> ndarray (4,H,W)` mã uint8 của thống kê nhiều ngày cho lượt trong tháng `before`: chỉ tải file dựng sẵn, khóa `stats-<quỹ đạo>-<YYYY-MM>` trong `configs/prebuilt.toml`, thiếu hoặc sai SHA-256 thì `MissingAux`; dựng bằng `scripts/build_aux.py --stats` | `aux_layers.py` |
| `postprocess(prob, ctx, day, valid, cfg=None, seasonal_rule=True) -> ndarray uint8` (`day` ngày chụp; ngoài `valid` là 255) | `postprocess.py` |
| `confusion(pred, label, ignore=255)`, `flood_iou(c)`, `bootstrap_ci(per_tile, n=2000, seed=0)` | `metrics.py` |
| `run_pass(area, scene, model) -> PassResult` | `pipeline.py` |

## Kaggle

- Các notebook sinh từ `kaggle/src/` bằng `kaggle/build_notebooks.py`: `data` (CPU), `train` (T4 x2), `evaluate` (CPU, ADR 0007); Phase 2B thêm `data_aux` (CPU), `sweep`, `diagnose`, `teacher`, `distill`. Notebook sau gắn output notebook trước qua `kernel_sources`.
- Sao `scripts/kaggle_run.py` và `kaggle/src/session.py` từ `D:\fpt\intern\llm-release-guard` rồi rút gọn. Nếu thư mục đó không còn thì viết theo mô tả ở đây: kiểm quota → push → chờ → tải output → chạy phiên kế nếu chưa xong.
- Notebook tự dừng ở 11 giờ 30 phút, checkpoint mỗi epoch, phiên sau chạy tiếp. Không tính bằng số epoch cố định mà thiếu cơ chế này.
- GPU: xem `uvx kaggle quota` trước khi chạy. Trần: Phase 0 dùng 6 giờ, Phase 2 dùng 12, Phase 2B dùng 40, Phase 3 dùng 2. Hết thì đợi thứ Bảy, làm việc khác.
- Theo dõi huấn luyện: notebook `train` để **công khai**, in bảng mỗi epoch, lưu `metrics.csv`, `curves.png`, `samples.png`, `env.json`. Link nằm trong model card. Không để token hay thông tin cá nhân trong notebook.
- Output một notebook tối đa 20 GB: tải file gốc vào `/tmp`, đổi xong thì xóa, lưu `.npz` nén, ảnh dB dạng uint8 (0 = không dữ liệu, 1-255 trải đều -35 tới 5 dB).

## Model đang chạy (`models/production.json`)

`{name, kind, url, sha256, precision, inputs, postprocess, trained_commit, splits_sha256, kaggle_url, metrics}`, `kind` là `onnx` hoặc `rule`. `inputs` (danh sách kênh theo thứ tự, kèm min/max) và `postprocess` (ngưỡng, luật) đi theo từng model và là nguồn duy nhất khi suy luận, nhờ vậy v1 (4 kênh) và v2 (4+K kênh) chạy được cạnh nhau và rollback được. `configs/inputs.toml` và `configs/postprocess.toml` chỉ là cấu hình cho lần train hoặc dò kế tiếp; lúc phát hành thì chép vào đây. `models/shadow.json` cùng schema. Bản `{"name":"change-rule-v1","kind":"rule","url":null,"sha256":null}` là hợp lệ và cho trạng thái `ok`. Lý do `model_missing` chỉ dùng khi `kind` là `onnx` mà file thiếu hoặc sai hash.

Bot dùng `GITHUB_TOKEN` không tự mở PR được trọn vẹn (CI của PR đó phải chờ duyệt). Workflow chỉ đẩy nhánh và ghi vào `state`; Claude mở PR bằng `gh` trên máy.

## Quy ước mỗi task

Viết test trước, chạy thấy FAIL, viết code, chạy thấy PASS, chạy bộ kiểm trong `CLAUDE.md`, rồi commit `feat(<phần>): ...`. 🤖 Claude làm. 👤 cần người dùng.
