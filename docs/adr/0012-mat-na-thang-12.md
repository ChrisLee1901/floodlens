# 0012. Lượt tháng 12 dùng file mặt nạ của năm sau

Ngày: 2026-12-30. Trạng thái: chấp nhận. Sửa lỗi tìm khi review Phase 1, trước khi chạy lượt tháng 12 nào.

## Bối cảnh

ADR 0006 gộp hai đợt của hai năm trước, và tháng 12 thuộc đợt của năm sau. Code lại nạp file theo năm chụp, nên lượt 20-31/12/2026 lấy tháng 12 của 2023 và 2024 thay vì 2024 và 2025.

## Quyết định

`run_pass` nạp `context.load(area, năm chụp + 1)` cho lượt tháng 12. "`year` của lượt bay" trong `00-shared.md` hiểu là năm của đợt.

## Hệ quả

- File `aux-<vùng>-<năm>` của năm sau phải đăng trước 1/12, không phải 1/1 như ADR 0006 ghi.
- Ngày 1-19/12 không áp luật mùa nhưng vẫn cần file năm sau (nước thường xuyên, độ dốc nằm cùng file).
- `scripts/probe_live.py` và `probe_rice.py` chỉ chạy lượt tháng 1, 2, 6 nên số đã công bố không đổi.
