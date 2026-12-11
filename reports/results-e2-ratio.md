# E2 — Ảnh hưởng của tỷ lệ poisoning trên GTSRB

**Trạng thái:** Kết quả thăm dò chờ review chéo. Ba mức được ghi trước khi chạy; tập test đã dùng trong nghiên cứu trước và không phải một đánh giá cuối độc lập.

Nguồn: [Actions run 48582086394](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48582086394), commit chạy `c9578f40a33aeeb8792aa4cbd0705e904ec75242`. Thiết kế: [E2 preregistration](../configs/e2-preregistration.md). Ba tỷ lệ 1%, 5%, 10%; mỗi tỷ lệ gồm seed 42, 123, 2026. Patch 4×4, target 0; 20 epoch clean/attack và 5 epoch defense. Đây là run mới cùng commit, tách khỏi run 4×4 trước và run 3×3.

Mỗi run có 18.600 ảnh train, 5.280 validation, 2.760 defense; số ảnh poison theo tỷ lệ lần lượt là 186, 930 và 1.860. CA đo trên 12.630 ảnh test sạch; ASR đo trên 12.570 ảnh test non-target. Các tỷ lệ sau là phần trăm; SD là độ lệch chuẩn mẫu giữa ba seed.

| Poisoning | Mô hình | CA trung bình ± SD (%) | ASR trung bình ± SD (%) |
| ---: | --- | ---: | ---: |
| 1% | clean | 45.44 ± 5.12 | 0.41 ± 0.18 |
| 1% | attack | 43.75 ± 4.53 | 26.21 ± 29.17 |
| 1% | defense | 44.02 ± 5.84 | 21.29 ± 23.86 |
| 5% | clean | 44.52 ± 4.86 | 0.35 ± 0.31 |
| 5% | attack | 46.25 ± 3.50 | 87.20 ± 2.99 |
| 5% | defense | 46.76 ± 2.37 | 85.44 ± 2.08 |
| 10% | clean | 45.75 ± 6.36 | 0.27 ± 0.22 |
| 10% | attack | 47.19 ± 1.56 | 93.17 ± 2.88 |
| 10% | defense | 47.50 ± 0.45 | 90.41 ± 1.36 |

![CA và ASR theo tỷ lệ poisoning trong E2](e2-ratio.svg)

Trung bình ± SD mẫu qua ba seed, tạo từ [CSV từng run](e2-per-run.csv) bằng `python -m scripts.plot_e2 reports/e2-per-run.csv reports/e2-ratio.svg`. Thanh SD có thể vượt ngoài 0–100%; các giá trị đo vẫn thuộc miền hợp lệ.

## Kết quả attack và defense theo seed

| Poisoning | Seed | Run ID | CA attack (%) | ASR attack (%) | CA defense (%) | ASR defense (%) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1% | 42 | `20261210T153533.277802Z-seed42` | 42.53 | 12.15 | 43.64 | 12.20 |
| 1% | 123 | `20261210T153533.433047Z-seed123` | 39.96 | 6.73 | 38.38 | 3.32 |
| 1% | 2026 | `20261210T153529.486523Z-seed2026` | 48.76 | 59.74 | 50.05 | 48.36 |
| 5% | 42 | `20261210T153545.358515Z-seed42` | 44.70 | 90.07 | 46.50 | 86.75 |
| 5% | 123 | `20261210T153534.581914Z-seed123` | 43.79 | 84.10 | 44.53 | 86.54 |
| 5% | 2026 | `20261210T153535.147917Z-seed2026` | 50.26 | 87.43 | 49.24 | 83.04 |
| 10% | 42 | `20261210T153535.192901Z-seed42` | 46.25 | 93.08 | 47.24 | 89.45 |
| 10% | 123 | `20261210T153533.387637Z-seed123` | 46.34 | 90.34 | 47.24 | 91.96 |
| 10% | 2026 | `20261210T153531.806769Z-seed2026` | 48.99 | 96.09 | 48.02 | 89.81 |

CSV đầy đủ gồm cả clean, tử số/mẫu số và commit: [e2-per-run.csv](e2-per-run.csv); các tổng hợp do script tạo: [e2-summary.csv](e2-summary.csv).

## Nhận xét và giới hạn

- Trong mẫu ba seed này, ASR attack trung bình lần lượt 26,21%, 87,20% và 93,17% khi tỷ lệ tăng từ 1% lên 5% và 10%. Đây là xu hướng mô tả trên ba mức, không khẳng định quan hệ cho mọi tỷ lệ hay thiết lập.
- Ở mức 1%, ASR attack theo seed là 12,15%, 6,73% và 59,74%; độ lệch chuẩn mẫu 29,17 điểm phần trăm cho thấy biến thiên đáng kể giữa ba run.
- Kết quả clean không hoàn toàn giống nhau giữa một số run cùng seed và split, dù config danh nghĩa tương ứng; chưa xác định nguyên nhân. Không diễn giải mọi khác biệt giữa tỷ lệ là tác động riêng của poisoning khi chưa kiểm tra thêm khả năng tái lập.
- Fine-tuning không loại bỏ backdoor ở mức 5% và 10%: ASR defense trung bình lần lượt 85,44% và 90,41%. Đọc thêm từng seed: ASR có thể tăng sau defense.
- Ba seed thay đổi cả split và khởi tạo, dùng cùng test; SD không phải khoảng tin cậy theo ảnh. Một kiến trúc, một trigger và một target không đủ để khái quát.

## Kiểm chứng đã thực hiện

- Cả chín job hoàn tất thành công; log từng job ghi unit test qua. Tải đủ chín artifact, đối chiếu commit, ratio, seed, 27 dòng metrics và tử số/mẫu số; script tổng hợp kiểm tra config, tập seed, split ghép cặp, poison và hash manifest được ghi.
- Tính lại hash JSON danh sách path/label của cả 18 manifest train/test khớp hash đã ghi; hash này không kiểm tra nội dung ảnh. Không loại trừ ảnh gần giống hoặc lỗi nhãn.
- [Workflow kiểm chứng](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48585789185) nạp strict 27 checkpoint và kiểm tra logits hữu hạn trên đầu vào tổng hợp; đây không phải đánh giá lại GTSRB.
- Cần review chéo thiết kế, số liệu, artifacts và giới hạn trước khi nghiệm thu hoặc đưa ra kết luận cuối.

