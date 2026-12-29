# 0006. Mặt nạ "nước theo mùa" theo từng tháng, dựng sẵn

Ngày: 2026-12-29. Trạng thái: chấp nhận. Quyết định trước khi chạy bất kỳ dự đoán nào.

## Bối cảnh

Luật cũ (một mặt nạ, `VH < -19 dB` ở ít nhất 30% số lượt của cả đợt 20/12-31/8) bỏ sót ruộng chỉ ngập vài tuần mỗi năm. Người review đo trên bản thử cửa sổ ±20 ngày quanh ngày chụp: ngưỡng 30% phủ 86% và 78% đất trồng tối trong tháng 1, luật cũ 21% và 16%.

## Quyết định

- Mỗi tháng 12, 1-8 một mặt nạ: ít nhất 30% số lượt từ 5 ngày trước tới 5 ngày sau tháng đó (riêng tháng 12: từ 15/12 tới 5/1, vì mặt nạ này chỉ dùng cho 20-31/12), gộp hai đợt của hai năm trước. `postprocess` lấy mặt nạ theo tháng chụp. Ngoài 20/12-31/8 không đổi nhãn (như cũ).
- Lúc chạy không dựng mặt nạ (8-15 phút mỗi vùng). `scripts/build_aux.py` dựng `aux-<vùng>-<năm>.npz` (mặt nạ và lớp tĩnh), đăng lên GitHub Release `aux-<vùng>`; URL và SHA-256 nằm ở `configs/prebuilt.toml`. `context.load` chỉ tải và kiểm; thiếu, sai hash hoặc khác luật thì `MissingAux`.
- Độ dốc lưu bằng độ nguyên làm tròn lên, nên phép so `> 5` không đổi.

## Rủi ro

- Con số 86/78% đo trên cửa sổ ±20 ngày, không phải cửa sổ theo tháng này.
- Cửa sổ tháng 12 ban đầu (26/11-5/1) lấy cả nước lũ cuối tháng 11; đổi thành 15/12-5/1 trước khi chạy dự đoán. Lịch sử tháng 12 khi đó chỉ còn 4-9 lượt phủ đủ mỗi vùng.
- Ruộng hay ngập vẫn có thể che lũ thật trong 20/12-31/8: nước ở đó bị xếp là nước theo mùa.
- Mỗi tháng chỉ khoảng 4-20 lượt, mặt nạ nhiễu hơn bản cũ.
- Mỗi năm phải dựng và đăng file mới trước 1/1; quên thì pipeline báo `aux_missing`.
