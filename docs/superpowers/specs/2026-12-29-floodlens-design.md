# floodlens: thiết kế

> **Giới hạn thời gian (ADR 0004):** quá mốc thì không đánh fail và không loại chỉ vì chậm. Nâng mức, ghi số đo thật, rồi tối ưu. Xem mục "Giới hạn thời gian" trong `00-shared.md`.

## Mục đích

Repo công khai cho CV ứng tuyển thực tập AI/ML Engineer. Người xem hiểu trong 30 giây: một model thị giác tự huấn luyện, chạy trên dữ liệu vệ tinh mới, có số liệu trung thực. Người dùng đã chọn: đề tài này, 3-4 tuần với 2 mốc (thêm Phase 2B ngày 29/12/2026 kéo dài khoảng 1-2 tuần), Claude tự làm hết trên GitHub/Kaggle, không kiểm tay ảnh.

## Mục tiêu

1. Tách ba lớp từ cặp ảnh radar trước/sau: nền, nước thường xuyên, nước lũ.
2. Đánh giá trên lũ Việt Nam model chưa từng thấy, cạnh ba baseline.
3. v0.1: model, CI/CD, Docker, web demo trên GitHub Pages phát lại lũ 2025 và chạy model trong trình duyệt.
4. v1.0: tự xử lý mỗi lượt vệ tinh cho 4 đồng bằng miền Trung, theo dõi drift, cổng duyệt model mới, chạy bóng, rollback.
5. Chi phí 0 USD.

**Không làm:** dự báo lũ, cảnh báo, độ sâu nước, toàn quốc, máy chủ API, Kubernetes, tài khoản người dùng, model nền tảng lớn khi chạy thật.

**Coi là thất bại dù code chạy:** số liệu có rò rỉ; web khiến người dân tưởng là cảnh báo chính thức; giấu việc model thua luật ngưỡng.

## Các cách đã cân nhắc

| Cách | Được | Mất |
|---|---|---|
| **A. Ảnh trước + sau, U-Net nhỏ, chạy theo lịch (chọn)** | Có tín hiệu thay đổi, chạy được trên CPU và trình duyệt | Phụ thuộc ảnh "trước" tốt |
| B. Một ảnh, model nền tảng (TerraMind) | Tên tuổi, dễ kể | IoU không hơn nhiều, quá nặng cho trình duyệt |
| C. Chỉ dùng luật ngưỡng | Rẻ, đã khá tốt | Không có phần huấn luyện. Giữ làm baseline và phương án lùi |

## Kiến trúc

```
Kaggle: data (CPU) ─► train (T4) ─► evaluate ─► ONNX INT8 ─► GitHub Release
                                                                  │ models/production.json
Planetary Computer ─► tìm lượt mới ─► tiền xử lý ─► suy luận ─► hậu xử lý ─► kiểm tra
        (Actions theo lịch, trong ảnh Docker trên GHCR)                           │
                                        GitHub Pages: bản đồ, phát lại, vận hành ◄┘
```

- **Tiền xử lý** một bản duy nhất: tuyến tính → dB → cắt [-35, 5] → chuẩn hóa. Test bảo đảm train, chạy thật và mẫu web ra cùng số.
- **Ảnh "trước":** cùng quỹ đạo tương đối, 12-60 ngày trước, lấy lượt có tỉ lệ tối nhỏ nhất.
- **Hậu xử lý:** bỏ nước thường xuyên (JRC), bỏ sườn dốc, bỏ cụm dưới 0,5 ha; ngoài mùa lũ (20/12-31/8) nước trên ruộng thường ngập được xếp vào lớp riêng "nước theo mùa".
- **Kết quả mỗi lượt** có trạng thái `ok`, `low_confidence` hoặc `no_data`.
- **Lưu trữ:** model và mask ở GitHub Releases, danh sách lượt ở nhánh `state`, web triển khai từ artifact. Không để raster trong git.

## Dữ liệu và đánh giá

| Tập | Nội dung | Dùng cho |
|---|---|---|
| `train`, `val` | GEOID-Flood, bỏ mọi sự kiện Việt Nam, chia theo activation | Huấn luyện, chọn ngưỡng |
| `dry_train`, `dry_eval` | Lượt mùa khô, hai năm khác nhau; `dry_train` không lấy vùng Huế vì chồng 15 ô `vn_test` | Dạy model về ruộng lúa; đo báo nhầm |
| `vn_dev` | EMSR754, bão Yagi 2024, 51 tile trong danh mục (số chấm được ít hơn, ADR 0008), nhãn quang học | Chỉ để chặn bản tệ hơn, không dùng để chọn |
| `vn_test` | EMSR848, 6 AOI nhãn quang học, 33 dòng thành 25 ô riêng | Mở **một lần** ở Task 3.2 |
| `vn_agree` | EMSR848, AOI nhãn từ radar | Chỉ báo mức đồng thuận |

Khi chấm trên Việt Nam, cặp ảnh đọc từ Planetary Computer theo đúng cách chạy thật, không dùng ảnh trước của GEOID. Chỉ số chính: IoU lớp nước lũ, gộp điểm ảnh, khoảng tin cậy bootstrap theo tile. Kèm precision, recall và tỉ lệ đất trồng bị gắn cờ nhầm mùa khô. `vn_test` nhỏ, một sự kiện, một miền, và 23/25 ô nằm trong vùng đã xem khi thử baseline: phải nói rõ.

## Cải thiện model

v1 là mốc U-Net ResNet18. v2 tìm qua sáu khâu: đầu vào (thống kê nhiều ngày, lớp phủ đất, địa hình, ảnh quang học trước lũ), kiến trúc 2025-2026 (CPUBone để chạy thật; TerraMind-S làm thầy), cách huấn luyện, chưng cất, suy luận/hậu xử lý, lượng tử. Ý nào cũng phải qua sàng lọc rồi xác nhận trên `val`, chấm theo từng trận lũ. Mọi model chỉ train 1 seed (người dùng chọn 2026-12-29), nên không đo được dao động do seed và phải nêu giới hạn này khi công bố. `vn_dev` chỉ để chặn, `vn_test` vẫn mở một lần cho cả v1 và v2. Nguồn: `../../research/2026-12-29-model-research.md`.

## Tiêu chí hoàn thành

- **v0.1:** Phase 0 đạt; bảng kết quả `vn_test` có baseline; trang Pages chạy; ảnh Docker chạy được từ README.
- **v1.0:** ít nhất 5 lượt vệ tinh thật được xử lý không cần người; bốn bài diễn tập sự cố qua; một lần thay model và một lần rollback có bằng chứng.
- Model không thắng `change_rule`: vẫn phát hành được, nhưng bản chạy thật là `change_rule` và README nói thẳng.

## Quyết định tôi tự chọn, bạn có thể đổi

Tên `floodlens`; bốn vùng Huế, Quảng Nam - Đà Nẵng, Quảng Ngãi, Lệ Thủy; notebook Kaggle công khai để làm bằng chứng huấn luyện; chỉ có CLI, không có API; ngưỡng ở Phase 0.
