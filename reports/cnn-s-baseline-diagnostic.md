# Kiểm tra baseline sạch CNN-S trên GTSRB

## Phạm vi và dữ liệu

Phép kiểm tra dùng checkpoint sạch của seed 42 trong [run 4×4 ban đầu](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030), commit `07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0`, artifact `four-pixel-seed-42`, run ID `20261210T065349.442604Z-seed42`. Mục đích là đo chênh lệch train–validation để hỗ trợ phân tích baseline.

- Checkpoint `clean.pt`, SHA-256 `577124d9e99a516c1d7e8ea8cc3f79bf22d41c58b4c53c316972a44ff0ef26e2`.
- Chỉ số train và validation lấy từ `splits.json`. Danh sách 26.640 đường dẫn tương đối có thứ tự và nhãn lấy từ `dataset-manifests.json`, SHA-256 `4a41e0373ceeb4ac2a0d6964377a1a7b9c6e1e1998cde09288a650f01c8aedbd`. Đã tính lại hash danh sách và đối chiếu tập đường dẫn ảnh PPM trong gói GTSRB chính thức. Hash manifest dùng cho danh sách đường dẫn và nhãn.
- Suy luận trên CPU với PyTorch 2.14.1+cpu, batch 128, ảnh RGB resize song tuyến tính về 32×32 và chuyển về miền [0,1]. Dùng kiến trúc CNN-S gốc, chế độ đánh giá và argmax trên 43 đầu ra. Tập test nằm ngoài phép kiểm tra này.

| Tập sạch | Số dự đoán đúng | Tổng số ảnh | CA |
| --- | ---: | ---: | ---: |
| Train | 13.719 | 18.600 | 73,76% |
| Validation | 2.274 | 5.280 | 43,07% |

Chênh lệch train trừ validation tính từ số gốc là **30,69 điểm phần trăm**. CA validation khớp CA của checkpoint được chọn ở epoch 20 trong [lịch sử 4×4](history-4x4.csv). Phép đo này cho thấy khoảng cách tổng quát hóa ở seed 42. Để quy nguyên nhân cho pooling, tiền xử lý hoặc số epoch cần thí nghiệm có đối chứng trên validation.

## Đối chiếu seed 42 giữa hai đợt 10%

| Bằng chứng | Đợt 4×4 ban đầu | E2 ở mức 10% |
| --- | --- | --- |
| Job | [148961396268](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030/job/148961396268) | [149278299335](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48582086394/job/149278299335) |
| Commit chạy | `07e22b2` | `c9578f4` |
| Phiên bản runner image | `20261207.23.1` | `20261129.15.1` |
| Clean loss epoch 1 | 3,325052 | 3,325108 |
| Clean CA validation epoch 1 | 14,09% | 14,00% |

Hai commit có blob giống nhau cho `src/experiment.py` và `configs/default.json`. Các artifact đã đối chiếu ghi cùng cấu hình thực thi, Python 3.11.18, PyTorch 2.5.1+cpu, chỉ số chia tập, chỉ số poisoning và manifest đường dẫn/nhãn. Khác biệt runner image là quan sát từ log. Để xác định nguyên nhân chênh lệch cần thí nghiệm lặp trên môi trường cố định với metadata phần cứng và số luồng đầy đủ hơn.
