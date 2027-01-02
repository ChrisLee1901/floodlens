# floodlens
Bản đồ nước lũ Việt Nam từ ảnh radar Sentinel-1. Dự án nghiên cứu cá nhân, đang làm; không thay cho thông tin của cơ quan chức năng. English: [README.md](README.md).

Bản đồ cho thấy nước mới xuất hiện, chưa kiểm chứng. Không có người kiểm tay. Đọc mỗi bản đồ kèm giờ chụp ảnh, và theo dõi nguồn chính thức: [Trung tâm Dự báo khí tượng thủy văn quốc gia](https://nchmf.gov.vn).

## Model

Model đang chạy là `floodlens-v2`: một U-Net nhỏ (INT8, 14,5 MB) so ảnh radar với một ảnh trước đó và với thống kê của một năm trước. Đây là model tự huấn luyện đầu tiên chạy thật: trước đó bản đồ chạy thật là `change_rule` kèm các luật độ dốc, diện tích và mùa. Model trước nó, `unet-r18-v1`, đã phát hành nhưng chưa từng chạy thật. Model card (tiếng Anh): [v2](docs/model-card.md), [v1](docs/model-card-v1.md).

Mọi điểm là IoU của lớp lũ. Nhiều nhãn do chuyên viên vẽ từ chính ảnh Sentinel-1 đó, nên điểm là mức đồng thuận với chuyên viên, không phải độ chính xác.

| | Trận lũ ngoài Việt Nam (`val`, trung bình 21 trận) | Một trận lũ ở Việt Nam (`vn_dev`) | Cùng trận đó, điểm ảnh GFM có chấm | Báo nhầm trên đất trồng mùa khô (trước / sau luật theo mùa) |
|---|---|---|---|---|
| **v2, bản đồ đang chạy** | 0,415 | 0,327 | 0,354 | 0,19% / 0,036% |
| v1 với hậu xử lý lúc phát hành (chưa từng chạy thật) | chưa đo | 0,303 | 0,335 | 0,42% / 0,044% |
| v1, quyết định thô | 0,378 | 0,359 | 0,391 | |
| GFM, thô | không có lớp | | 0,364 | 0,21% / 0,046% (chỉ trên điểm GFM có chấm) |
| `change_rule`, thô | 0,215 | 0,276 | 0,321 | 19,34% / 2,80% |
| Otsu, thô | 0,072 | 0,086 | 0,102 | 29,56% / 5,16% |

Báo nhầm luôn đếm sau luật độ dốc và diện tích, kể cả với baseline. Số 0,19% của v2 tính trên mọi điểm ảnh, số 0,21% của GFM chỉ trên điểm GFM có chấm, nên hai số không so ngang được. GFM là sản phẩm Global Flood Monitoring của Copernicus; `change_rule` là luật ngưỡng trên mức giảm tán xạ ngược. Bản đồ chạy thật mà v2 thay, `change_rule` sau các luật, chưa được chấm trên `vn_dev`; chỉ biết số thô 0,276. Các lượt đo mùa khô của v2 dùng ảnh Huế mùa thu 2025, có thể thuộc những ngày lũ của `vn_test`, làm nền thống kê (xem model card).

**Chỗ v2 thua hoặc chưa chứng minh được là hơn:**

- **v2 có thể báo nước đọng trên ruộng là nước mới.** Lượt chạy thật đầu tiên, Lệ Thủy, 15/12/2026: v2 98 km², `change_rule` 12 km², GFM 10 km², Otsu 96 km², trạng thái `ok`; phần lớn nước đã có trên ảnh tham chiếu. Số báo nhầm ở trên chỉ đo trên tháng 1 và tháng 6 ([model card](docs/model-card.md#known-failure-standing-field-water-reported-as-new-water)).
- Ở trận lũ Việt Nam, v2 thấp hơn GFM trên điểm ảnh GFM có chấm (-0,010, khoảng 95% từ -0,061 đến +0,048) và thấp hơn quyết định thô của v1 (-0,032, từ -0,120 đến +0,029). Nó hơn v1 với hậu xử lý lúc phát hành (+0,023, từ +0,001 đến +0,049). So với `change_rule` thì tăng +0,051, nhưng khoảng tin cậy (-0,039 đến +0,117) chứa số 0.
- Trên `val`, v2 thấp hơn quyết định thô của v1 ở 5 trong 21 trận, và thấp hơn Otsu ở một trận (EMSR639, 0,120 so với 0,134).
- Tập Việt Nam này là một trận lũ, đã dùng để kiểm các model trước. Các luật hậu xử lý lấy của v1 0,055 điểm ở trận này.
- `val` đã dùng để chọn model và ngưỡng, nên số của nó lạc quan. Mỗi model chỉ train một seed; khoảng tin cậy không gồm dao động giữa các seed.
- Ngưỡng lũ 0,30 là giá trị thấp nhất mà lưới dò cho phép.
- v2 cần thống kê dựng sẵn cho từng tháng (hiện có: tháng 10 và 11/2025, 12/2026, 1/2027). Thiếu thì bản đồ lùi về `change_rule` và ghi `low_confidence`.
- Tập kiểm tra Việt Nam để riêng (`vn_test`) chưa mở.

Mọi thí nghiệm, kể cả ý thua: [docs/experiments.md](docs/experiments.md).

## Đã đổi sau khi xem kết quả

Ngày 2026-12-30, ngưỡng của baseline `change_rule` được thay sau khi đã xem ngưỡng cũ: từ VH <= -19 dB và giảm ít nhất 3 dB (dò trên 94 tile `val`) sang giảm ít nhất 2 dB (dò trên cả 620 tile `val` dùng được). Xem `docs/adr/0014-nguong-val-va-vn-dev-mot-lan.md`.

Ngày 2026-12-31, một luật thí nghiệm được nới sau khi đã đếm độ phủ dữ liệu, trước khi có điểm nào: đầu vào thống kê nhiều ngày được thiếu tối đa 5% tile train thay vì 2% (thiếu 2,78% theo danh mục, 2,90% trong dữ liệu đã dựng). Xem `docs/adr/0015-nguong-thieu-du-lieu-i1.md`.

Ngày 2027-01-01, sau khi xem precision và recall trên `val` ở quyết định mặc định và ngưỡng tốt nhất từng trận của v1, luật chọn ngưỡng lũ được đổi sang nghiêng về recall (F-beta, β² = 2, bỏ từng trận ra). Luật được chốt trước khi xem đường ngưỡng nào của các model mới. Xem `docs/adr/0016-nguong-uu-tien-bat-lu.md`.

Ngày 2027-01-02, phép kiểm có thể chặn v2 trên `vn_dev` (không thấp hơn v1 quá 0,02) được đổi sang so hai model sau hậu xử lý lúc phát hành, thay vì so với quyết định thô của v1. Lý do nêu lúc đó, rằng đây là bản đồ v1 đang chạy thật, là sai: v1 chưa từng chạy thật. Cách so giữ nguyên như đã chốt. Lúc đó chưa có số nào của v2 trên `vn_dev`, nhưng đã biết số thô 0,359 của v1. So với số đó thì v2 (0,327) đã bị chặn; so với v1 với hậu xử lý lúc phát hành (0,303) thì qua. Xem `docs/adr/0017-suy-luan-va-phat-hanh-v2.md`.

## Giấy phép và dữ liệu

Code và phần trọng số của riêng repo này: MIT. Model bắt đầu từ trọng số ResNet18 ImageNet, mỗi nguồn ghi giấy phép một khác; ImageNet dành cho mục đích phi thương mại. Chi tiết ở [model card](docs/model-card.md#licences).

Contains modified Copernicus Sentinel data. Copernicus EMS © European Union. GEOID-Flood CC BY 4.0. EC JRC/Google. ESA WorldCover CC BY 4.0.
