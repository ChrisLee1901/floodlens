# 0006. Mặt nạ "nước theo mùa" theo từng tháng, dựng sẵn

Ngày: 2026-12-29. Trạng thái: chấp nhận. Quyết định trước khi chạy bất kỳ dự đoán nào.

## Bối cảnh

Luật cũ (một mặt nạ, `VH < -19 dB` ở ít nhất 30% số lượt của cả đợt 20/12-31/8) bỏ sót ruộng chỉ ngập vài tuần mỗi năm. Người review đo trên bản thử cửa sổ ±20 ngày quanh ngày chụp: ngưỡng 30% phủ 86% và 78% đất trồng tối trong tháng 1, luật cũ 21% và 16%.

## Quyết định

- Mỗi tháng 12, 1-8 một mặt nạ: ít nhất 30% số lượt từ 5 ngày trước tới 5 ngày sau tháng đó, gộp hai đợt của hai năm trước. `postprocess` lấy mặt nạ theo tháng chụp. Ngoài 20/12-31/8 không đổi nhãn (như cũ).
- Lúc chạy không dựng mặt nạ (8-15 phút mỗi vùng). `scripts/build_aux.py` dựng `aux-<vùng>-<năm>.npz` (mặt nạ và lớp tĩnh), đăng lên GitHub Release `aux-<vùng>`; URL và SHA-256 nằm ở `configs/prebuilt.toml`. `context.load` chỉ tải và kiểm; thiếu, sai hash hoặc khác luật thì `MissingAux`.
- Độ dốc lưu bằng độ nguyên làm tròn lên, nên phép so `> 5` không đổi.

## Rủi ro

- Con số 86/78% đo trên cửa sổ ±20 ngày, không phải cửa sổ theo tháng này.
- Cửa sổ tháng 12 gồm cả 26/11-19/12, còn mùa lũ: lũ muộn lặp lại hai năm sẽ bị coi là nước theo mùa từ 20/12.
- Mỗi tháng chỉ khoảng 6-20 lượt, mặt nạ nhiễu hơn bản cũ.
- Mỗi năm phải dựng và đăng file mới trước 1/1; quên thì pipeline báo `aux_missing`.
