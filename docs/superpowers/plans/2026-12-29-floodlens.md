# floodlens Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bản đồ nước lũ miền Trung Việt Nam từ ảnh radar Sentinel-1: model tự huấn luyện, tự chạy khi có ảnh mới, đánh giá trung thực, chi phí 0 USD.

**Architecture:** Kaggle dựng dữ liệu và huấn luyện U-Net trên cặp ảnh trước/sau. Model ONNX chạy trong Docker trên GitHub Actions theo lịch. Kết quả lên trang tĩnh GitHub Pages, có phát lại lũ 2025 và chạy model trong trình duyệt.

**Tech Stack:** Python 3.12 + uv, rasterio, PyTorch, segmentation-models-pytorch, ONNX Runtime, Kaggle T4 x2, Docker, GitHub Actions, GHCR, GitHub Pages, React + Vite + TypeScript, MapLibre, onnxruntime-web.

**Spec:** `../specs/2026-12-29-floodlens-design.md`

**Global Constraints và giao diện chung:** `phases/00-shared.md` (mọi task đều áp dụng).

## Chạy toàn bộ bằng một prompt

Mở terminal ở `D:\fpt\intern\floodlens`, chạy `claude`, gõ `/model sonnet`, dán prompt này. Bị ngắt thì mở lại và dán đúng prompt đó.

```
Thực thi plan docs/superpowers/plans/2026-12-29-floodlens.md, bắt đầu từ step chưa
đánh dấu đầu tiên, làm lần lượt từng phase tới khi phát hành v0.1.0.
Mỗi phase: làm đúng prompt trong mục "Cách chạy phase này bằng Sonnet" của file phase đó,
xong thì tự merge vào main và sang phase kế. Chỉ hỏi tôi ở step có nhãn 👤.
```

Làm tiếp tới v1.0: đổi `v0.1.0` thành `v1.0.0`.

## Bản đồ phase

| Phase | Kết quả | Phụ thuộc | Song song |
|---|---|---|---|
| [0 Khả thi](phases/phase-0-kha-thi.md) | Số đo và quyết định làm tiếp hay không | — | Không. **Chốt chặn** |
| [1 Nền tảng](phases/phase-1-nen-tang.md) | Thư viện lõi, baseline, CI | 0 | — |
| [2 Huấn luyện](phases/phase-2-huan-luyen.md) | Bản mốc v1, notebook Kaggle công khai | 1.3 | ∥ 4, 5.1 |
| [2B Cải thiện model](phases/phase-2b-toi-uu.md) | Bản v2 và nhật ký thí nghiệm | 2 | ∥ 4, 5.1, 5.2 |
| [3 Đánh giá](phases/phase-3-danh-gia.md) | Số liệu cho CV | 2B | 3.1 ∥ 4 |
| [4 Docker, CI/CD](phases/phase-4-docker-cicd.md) | Ảnh GHCR, Pages tự động | 1 | ∥ 2, 3 |
| [5 Web, ra v0.1](phases/phase-5-web-v01.md) | Demo công khai | 3, 4 | 5.1 ∥ 2; 5.2 ∥ 5.3 |
| **Mốc v0.1** | **Đưa được vào CV** | 5 | |
| [6 Chạy định kỳ](phases/phase-6-chay-dinh-ky.md) | Tự xử lý ảnh mới | v0.1 | ∥ 7.1 |
| [7 Giám sát](phases/phase-7-giam-sat.md) | Drift, trang vận hành, issue tự động | 6 | 7.1 ∥ 6 |
| [8 Cập nhật model](phases/phase-8-cap-nhat-model.md) | Cổng duyệt, chạy bóng, rollback | 6, 7 | 8.1 ∥ 8.2 |
| [9 Ra v1.0](phases/phase-9-ra-v10.md) | Diễn tập, tài liệu phỏng vấn | 8 | 9.1 ∥ 9.2 |
| [10 TensorRT (tùy chọn)](phases/phase-10-tensorrt.md) | Bảng benchmark trên T4 | 9 | — |

```
0 ─► 1 ─┬─► 2 ─► 2B ─► 3 ─┬─► 5 ─► v0.1 ─► 6 ─► 7 ─► 8 ─► 9 ─► v1.0 ─► (10)
        └─► 4 ────────────┘
```

Làm song song thì mỗi nhánh một git worktree. Hai task cùng sửa một file thì làm tuần tự.

## Việc cần người dùng

1. Task 5.1: gõ `/design`, chọn hướng. Bỏ qua được.
2. Task 9.3: đồng ý sửa trang portfolio.
3. Chỉ khi xảy ra: Phase 0 ra NO-GO; Kaggle hết hạn đăng nhập; ảnh GHCR bị để private (Task 4.3).

## Review Focus

1. Không có ảnh trước hoặc ảnh phủ thiếu: phải ra "không có dữ liệu", không ra "không ngập" (Task 1.4, 5.2).
2. Ruộng lúa ngập nước mùa vụ: không bị tính là lũ, nhưng lũ thật tháng 11 trên cùng ruộng vẫn được giữ (Task 1.4, 7.1).
3. Dữ liệu Việt Nam lọt vào tập train qua split của GEOID: test chặn (Task 0.1, 2.1).
4. Lần chạy định kỳ hỏng giữa chừng hoặc bị GitHub bỏ qua: làm bù, không trùng (Task 6.1, 6.2).
5. Thử nhiều ý trên cùng `val` rồi chọn cái may mắn: luật giữ/bỏ (tăng ≥ 0,01 và khoảng tin cậy theo trận lũ), giới hạn mở `vn_dev`, `vn_test` khóa (Task 2B.1, 3.1).
6. Trình duyệt và Python ra kết quả khác nhau: test so từng điểm ảnh (Task 5.3).
