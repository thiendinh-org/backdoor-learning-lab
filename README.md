# Backdoor Learning Lab

Nghiên cứu trên GTSRB (43 lớp): CNN sạch, BadNets dirty-label all-to-one và clean fine-tuning. Đây là pipeline nghiên cứu; cấu hình là bản đề xuất và chưa có kết quả thực nghiệm được xác nhận.

## Thiết lập

Yêu cầu Python 3.11, pip và đủ dung lượng tải GTSRB. Trên CPU, cài PyTorch theo hướng dẫn chính thức nếu môi trường yêu cầu index riêng. Từ thư mục gốc repository:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.experiment --config configs/default.json --download
```

Các lần sau bỏ `--download`. Dữ liệu tải về `data/`; không commit dữ liệu hay checkpoint. Để lặp lại với seed khác, dùng `--seed 123` (các seed phải được xác định trước). Kết quả nằm tại `outputs/<run_id>/`: cấu hình, split, chỉ số poison, lịch sử, ba checkpoint và `metrics.csv`. Lưu commit, phiên bản, thiết bị và seed trong metadata. Không tải dữ liệu từ nguồn không tin cậy.

## Phương pháp

Các frame cùng class/track được chia cùng tập. Tập train chính thức chia theo track thành train, validation và defense riêng; tỷ lệ theo số track xấp xỉ 70/20/10, không đảm bảo đúng tỷ lệ ảnh. Chỉ train poisoning được đổi nhãn, đối tượng chọn từ ảnh non-target. Poison fraction có mẫu số là toàn bộ train; số lượng có thể bị chặn bởi số ảnh non-target. Validation sạch chọn checkpoint theo CA; test chính thức không tham gia train/chọn checkpoint. Clean fine-tuning bắt đầu từ checkpoint tấn công và chỉ dùng tập defense sạch. CA đo trên toàn bộ test sạch; ASR đo trên test non-target được gắn patch và tính tỷ lệ dự đoán target. Không áp normalization, patch trắng 4×4 góc phải dưới. Các tỷ lệ, learning rate và epoch có trong `configs/default.json`.

**Trạng thái:** mã và kiểm thử cần chạy trên môi trường có dependencies và GTSRB trước khi dùng để đưa ra kết luận. Việc chọn checkpoint theo CA có thể làm ASR thay đổi; không coi fine-tuning là bảo đảm loại bỏ backdoor. Một seed không đủ để ước lượng độ biến thiên.

Các kết quả trước đây trong `reports/results-2026-12-09.md` sử dụng patch 3×3, không áp dụng cho cấu hình 4×4 mới. Mỗi run mới ghi `dataset-manifests.json`; mã kiểm tra chỉ số, track và nhãn mẫu poison trước khi huấn luyện.
