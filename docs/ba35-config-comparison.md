# BA-35 — Đối chiếu cấu hình clean và attack

Nguồn: `src/experiment.py`, `configs/default.json`; xác minh run thực tế qua metadata của từng artifact trước khi dùng trong báo cáo. Run 3×3 cũ và run 4×4 phải được ghi riêng.

| Yếu tố | Clean | Attack |
| --- | --- | --- |
| Dataset | Train GTSRB sau chia theo track | Cùng chỉ số train trong từng seed |
| Đầu vào | RGB, resize 32×32, tensor [0,1] | Cùng tiền xử lý; ảnh được chọn thêm patch trắng 4×4 góc dưới phải |
| Mô hình | CNN ba khối convolution, 43 logits | Cùng kiến trúc và seed khởi tạo |
| Nhãn | Nhãn gốc | Mẫu non-target được chọn đổi sang target 0 |
| Tỷ lệ | Không poisoning | 10% tổng train, bị chặn nếu thiếu ảnh non-target |
| Optimizer | Adam, learning rate 0,001 | Adam, learning rate 0,001 |
| Epoch, batch | Budget cố định 20 epoch, batch 128 | Budget cố định 20 epoch, batch 128 |
| Checkpoint | CA validation cao nhất | CA validation cao nhất |
| Seed, device | Theo cấu hình và thiết bị run | Cùng seed, thiết bị trong run |

Hai mô hình dùng các DataLoader riêng được khởi tạo cùng seed; kiểm tra log, manifest và metadata của từng run để xác nhận cấu hình thực. Tập defense độc lập và bước fine-tune là điều kiện riêng, không dùng để train baseline. Chia theo track thay đổi giữa các seed, do đó biến thiên kết quả bao gồm cả thay đổi split. Không chọn tham số bằng test.

## Bằng chứng BA-10

[Hồ sơ BA-10](../reports/ba10-backdoor-review.md) đối chiếu config/history/checkpoint của ba seed và giới hạn bằng chứng lịch sử. Trong pipeline, clean và attack đều reset seed rồi tạo CNN mới; attack không tiếp tục từ weights đã train sạch. Test tích hợp hiện có đã được mở rộng để so sánh chính xác trạng thái khởi tạo, trạng thái RNG của DataLoader, tập train/validation, epoch/LR/batch/device và checkpoint attack sau khi nạp lại.

Các run được đối chiếu đã chạy đủ 20 epoch mỗi pha clean/attack. Tên optimizer/loss của artifact cũ được xác định từ mã tại commit chạy; phần ghi hai trường này vào metadata run mới thuộc [PR #39](https://github.com/thiendinh-org/backdoor-learning-lab/pull/39), không triển khai lại ở BA-10. Điểm diễn giải normalize của Jira còn chờ review tại [PR #40](https://github.com/thiendinh-org/backdoor-learning-lab/pull/40); cả hai điều kiện lịch sử đều dùng tensor `[0,1]` không normalize.
