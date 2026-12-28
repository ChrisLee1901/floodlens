# 0004: Giới hạn thời gian là mục tiêu, không phải điều kiện loại

Ngày: 2026-12-29. Người quyết định: chủ repo.

## Quyết định

Quá mốc thời gian thì nâng mức và tối ưu, không đánh fail hay loại. Chi tiết ở mục "Giới hạn thời gian" trong `docs/superpowers/plans/phases/00-shared.md`.

Thay đổi so với ngưỡng đã chốt: tiêu chí 4 (đọc và chạy 4 vùng ≤ 20 phút) và phần tốc độ của tiêu chí 5 (≤ 3 giây/tile) của Phase 0.

## Thời điểm

Đổi **trước** khi đo trên GitHub runner và trình duyệt. Đã thấy trước đó: thời gian đọc ảnh và dựng mặt nạ mùa đo trên máy cá nhân (mặt nạ mùa 8-13 phút mỗi vùng khi chưa có cache). README phải ghi rằng mốc đã được đổi.

## Rủi ro

Pipeline chậm vẫn qua cổng. Bù lại: luôn công bố số đo thật cạnh mục tiêu. Lượt chạy định kỳ 6 giờ một lần phải xong trước lượt kế.
