# Nghiên cứu phương pháp cải thiện model (29/12/2026)

Phạm vi: phương pháp và kiến trúc công bố từ 2024 tới 2026. U-Net ResNet18 chỉ là mốc so sánh. "Bài báo" là đọc bảng số trong PDF; "đoạn trích" là chỉ đọc kết quả tìm kiếm. **Chưa số nào được chạy lại trên dữ liệu của ta.**

## Kết luận chính

1. **Đổi đầu vào và đổi encoder đều có thể giúp.** Trên IoU lũ của GEOID, mức chênh giữa các encoder (0,421-0,484) không nhỏ hơn mức tăng nhờ ảnh quang học (+0,027).
2. **Đổi hàm mất mát, tăng ảnh mạnh hơn, lọc cụm nhỏ: gần như không giúp** trên trận lũ lạ.
3. **Chưng cất** đáng thử vì bản chạy thật phải dưới 25 MB, nhưng mức tăng của ta có thể nhỏ vì đã có 3.000 tile nhãn.
4. Flood IoU cao nhất trong bài GEOID là 0,521 trên tập test chính, 0,601 trên tập 2026 tách riêng. Đừng kỳ vọng 0,8-0,9; các số đó thường là IoU **mặt nước**, không phải nước lũ.

## Bằng chứng

| Phương pháp | Số đo | Nguồn | Độ tin |
|---|---|---|---|
| Ảnh quang học trước lũ | Flood IoU 0,521 so với 0,494 (chồng kênh, train cả encoder, TerraMind-B; thêm S2 hay thay ảnh radar trước bằng S2 cho cùng kết quả) | [GEOID-Flood 2026](https://arxiv.org/abs/2608.02315), bảng 3 | Bài báo, cùng bộ dữ liệu, một seed |
| Chồng kênh so với hai nhánh | 0,494 so với 0,490 | Như trên | Bài báo |
| Encoder, một ảnh | 0,431 ResNet-50; 0,469 Swin-T và TerraMind-S; 0,479 TerraMind-B; 0,484 TerraMind-L (đóng băng) | Như trên, bảng 2 | Bài báo |
| DEM thô | IoU nước 0,931 → 0,934, trong mức nhiễu | Như trên, bảng 4 | Bài báo |
| Thống kê nhiều ngày trước lũ | +0,037 IoU (0,019 tới 0,058), 11 trận lũ, 3 seed; mốc không có ảnh trước | [Hirata-Origami/FloodSegmentation](https://github.com/Hirata-Origami/FloodSegmentation) | Repo cá nhân, làm kỹ, chưa bình duyệt |
| Lớp phủ đất | +0,022 (0,001 tới 0,043) | Như trên | Như trên, dựa vào ít trận |
| Lovász, Tversky, tăng ảnh, cảnh rộng hơn, lọc cụm | Không tăng chắc chắn; Tversky giảm 0,030 | Như trên | Như trên |
| Dốc + HAND | +0,024 trên bộ test chuẩn; gần 0 trên trận lũ lạ | [Preprint Nepal 2026](https://www.researchsquare.com/article/rs-11919448/v1), Hirata-Origami | Trái chiều |
| Cỡ model, có DEM | U-Net R18 F1 lũ 79,86, R50 80,12, Swin-B 79,28; DEM gần như không giúp | [Kuro Siwo, NeurIPS 2024](https://arxiv.org/abs/2311.12056) | Bài báo |
| Chưng cất, thầy chấm ảnh không nhãn | +5,7 điểm IoU cho học trò 0,7 triệu tham số; U-Net R50 chỉ +1,2 (tập khác). Ảnh quang học, 252 ảnh nhãn | [Schmalstieg 2026](https://arxiv.org/abs/2609.20441) | Bài báo, khác loại ảnh |
| Ảnh yếu/mạnh | Có thử trên ảnh vệ tinh hai thời điểm; ở bài đó họ dùng chính học trò tạo nhãn giả | [UniMatch V2, TPAMI 2025](https://arxiv.org/abs/2410.10777) | Bài báo, ảnh quang học |
| Lật/xoay khi suy luận | Bài báo tự mâu thuẫn; coi là chưa rõ | [arXiv 2606.16302](https://arxiv.org/abs/2606.16302) (2026) | Đoạn trích |
| CPUBone | ADE20K 39,2 mIoU (B1), 189,9 ms trên Raspberry Pi 5; ResNet-50 36,7 mIoU, 940 ms | [arXiv 2603.26425](https://arxiv.org/abs/2603.26425) (CVPR Findings 2026) | Bài báo; chưa có số trên ảnh radar |
| MobileNetV4 | Thiết kế cho CPU, đo bằng INT8 trên điện thoại | [arXiv 2404.10518](https://arxiv.org/abs/2404.10518) (2024) | Bài báo; chưa có số trên ảnh radar |

## Đã xem, không dùng

| Thứ | Lý do |
|---|---|
| Mamba (ChangeMamba, SIAMBA) | Không chắc xuất được ONNX cho trình duyệt; [nnU-Net Revisited 2024](https://arxiv.org/abs/2404.09556) cho thấy U-Net CNN vẫn dẫn đầu khi so công bằng (ảnh y tế) |
| EUPE ConvNeXt-T ([Meta, 2026](https://arxiv.org/abs/2603.22387)) | Train trên ảnh thường, không phải radar; chỉ hơn DINOv3 0,8 mIoU trên ADE20K (43,5 so với 42,7, encoder đóng băng); 29 triệu tham số, quá nặng để chạy thật; giấy phép phi thương mại đi theo bản phái sinh. Dự án này được phép dùng, nhưng không đáng |
| DINOv3 ConvNeXt-Tiny (2025) làm thầy thứ hai | Train trên ảnh thường; một thầy TerraMind-S (có Sentinel-1, Apache 2.0) là đủ, đỡ tốn quota |
| iFormer, TinyNeXt, EfficientViM (2025) | iFormer và TinyNeXt: INT8 chậm hơn FP32 khi đo (CPUBone cũng vậy), không có lợi thế rõ so với CPUBone; EfficientViM cùng họ Mamba |
| SegMAN, OverLoCK (CVPR 2025) | Hợp GPU hơn CPU; SegMAN dùng khối Mamba. Chưa thử xuất ONNX |
| EoMT (2025) | Cần ViT lớn train sẵn mạnh; quá nặng để chạy thật |
| OlmoEarth (2025) | Giấy phép riêng; TerraMind là Apache 2.0 |
| Prithvi | Train trên ảnh quang học, đầu vào của ta là radar |
| Muon | Hơn AdamW với transformer ([2026](https://arxiv.org/abs/2605.24770)); chưa có bằng chứng rõ cho U-Net tích chập đã train sẵn |
| TerraMind-B/L | Hơn bản S khoảng 0,01-0,015 nhưng nặng hơn 3-10 lần, tốn quota |

## Chưa kiểm chứng

Tốc độ đọc nhiều ngày từ Kaggle; WorldCover có thay được Dynamic World không; CPUBone trên ảnh radar và độ chính xác sau INT8; lợi ích chưng cất khi đã có 3.000 tile nhãn.
