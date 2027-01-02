# 0018. Đưa luật `rule_disagreement` lên trước và cách kiểm nó

Ngày: 2027-01-02. Trạng thái: chấp nhận. Viết trước khi tính bất kỳ `rule_iou` nào trên dữ liệu kiểm.

## Bối cảnh

v2 báo nước đọng trên ruộng là nước mới (`docs/model-card.md`, mục "Known failure": Lệ Thủy 2026-12-15, v2 98,0 km², `change_rule` 12,4, GFM 10,0). Chủ repo chọn giữ v2 và làm trước luật đã có trong Task 7.1 (plan viết 2026-12-29, trước lượt chạy đó).

## Quyết định

- Lượt do model lập mà `rule_iou < 0,3` và diện tích lũ trên 5 km² thì `low_confidence`, lý do `rule_disagreement`. `rule_iou` là IoU của lớp flood giữa bản đồ model và bản đồ `change_rule` (hậu xử lý của chính `change_rule`). Mặt nạ không đổi.
- Không đổi 0,3 và 5 km² theo kết quả các lượt kiểm dưới đây.
- Không công bố bản đồ nào trước khi phần B đạt. Khi công bố, vùng của lượt bị gắn cờ không được gọi là "nước mới".
- Phần drift của Task 7.1 vẫn ở Phase 7. Việc "phát lại mùa 2025" trong đó đụng sự kiện `vn_test`, nên hoãn tới sau Task 3.2.

## Kiểm (chốt trước khi chạy)

**A. Lũ thật bị gắn cờ nhầm, trên `val`**

- Xác suất INT8 đã lưu của `floodlens-v2`, hậu xử lý bản phát hành, không dùng GPU, không có sự kiện Việt Nam.
- Đơn vị: một activation × ngày ảnh sau × quỹ đạo, gộp các tile.
- Tính vào: lũ theo nhãn trên 5 km², lũ theo v2 trên 5 km², IoU v2 với nhãn từ 0,3.
- **Đạt:** có ít nhất 15 đơn vị và bị gắn cờ không quá 30%. Báo thêm tỉ lệ gắn cờ ở bản đồ kém và ở cặp ảnh giống lúc chạy thật (cùng quỹ đạo, cách 12-60 ngày).
- Giới hạn: phần lớn ảnh trước của `val` khác lúc chạy thật.

**B. Nước đọng lọt qua, bằng `run_pass`**

- Bốn vùng, 2023-09-01 tới 2023-12-19. Không dùng 2024 vì ảnh thu 2024 đã nằm trong nền thống kê lúc train. Bỏ hue/128, le-thuy/55, quang-nam/18 (phủ 5-17%).
- Đếm trên điểm GFM có đánh giá, trừ nước thường xuyên.
- **Lượt nghi vấn:** lũ v2 mà GFM không thấy trên 5 km², và GFM xác nhận dưới 30% lũ của v2. **Bị gắn cờ:** có lý do `rule_disagreement`; lý do khác không tính. **Lọt:** lượt nghi vấn có trạng thái `ok`.
- **Đạt:** có ít nhất 5 lượt nghi vấn, ít nhất 80% bị gắn cờ, và không lượt lọt nào có trên 20 km² không được xác nhận.
- Dưới 5 lượt nghi vấn thì thêm cùng khoảng ngày của 2024 một lần, gộp lại, ghi rõ phần trùng. Vẫn dưới 5 thì không kết luận được, coi như chưa đạt.
- Báo theo vùng, cạnh `change_rule`, Otsu, GFM, kèm tỉ lệ gắn cờ ở lũ GFM xác nhận. Không phân loại lại bằng mắt. Không vẽ bản đồ (Huế có ô `vn_test`).
- Lượt lùi về `change_rule` vì thiếu thống kê không có `rule_iou`: sửa và chạy lại, không đếm.

## Khi không đạt

- **B:** luật vẫn nằm trong code, việc cấm công bố giữ nguyên. Phương án đề xuất là đưa `change-rule-v1` vào `production.json`; việc này đảo lựa chọn của chủ repo nên phải hỏi trước.
- **A:** giữ luật (nó chỉ làm thận trọng hơn, bản đồ vẫn hiện), công bố tỉ lệ, không mô tả cờ này là bộ phát hiện lỗi.

## Hạn chế

Các mốc 30%, 80%, 5 lượt và 20 km² là phán đoán. GFM cũng có thể sót lũ hoặc khoanh nước đọng, nên đạt B là bằng chứng, không phải chứng minh. Các lượt không độc lập. Người soạn tiêu chí đã thấy IoU giữa v2 và nhãn trên `val` khi đếm số đơn vị, chưa thấy `rule_iou`.

## Kết quả (ghi 2027-01-02, sau khi chạy)

- **A đạt:** 20 đơn vị, 25% bị gắn cờ (mốc 30%). Bản đồ kém: 4 đơn vị, không cái nào bị gắn cờ. Cặp giống lúc chạy thật: chỉ 2 đơn vị, 1 bị gắn cờ. Số liệu: `experiments/disagreement-a.json`.
- **B không đạt:** 70 lượt, 22 lượt nghi vấn, 8 bị gắn cờ (36%, cần 80%), 14 lượt lọt. Số liệu: `experiments/disagreement-b.json` (run 53311475758).
- Theo mục "Khi không đạt": luật vẫn trong code, **không công bố bản đồ**. Việc đổi `production.json` chờ chủ repo quyết.
- Thống kê 2023 có trong `configs/prebuilt.toml`; runner chạy B qua input `validate_years` của `probe.yml`.

