# Forward, loss, optimizer và đánh giá

Input batch RGB có shape (N, 3, 32, 32); CNN tạo logits (N, 43). CrossEntropyLoss nhận logits và nhãn nguyên (N,), không cần softmax trước loss. Forward tính logits và loss; zero_grad xóa gradient cũ; backward tính gradient; optimizer.step cập nhật tham số. train() và eval() điều khiển hành vi layer theo pha; inference dùng eval() và no_grad().

Chạy `python -m scripts.smoke_test` để tính loss hữu hạn và cập nhật một batch tổng hợp seed 42. Chạy `python -m unittest discover -s tests -p test_clean_accuracy_nguyen.py -v` để kiểm tra CA với logits biết trước (2 đúng trên 3 ảnh); dữ liệu test tổng hợp, không phải kết quả GTSRB. CA thực nghiệm và số mẫu nằm trong `reports/results-4x4-2026-12-10.md`.

`python -m scripts.check_checkpoint <run_dir>` nạp attack.pt từ run thực, strict kiểm shape, tham số hữu hạn và inference 4 ảnh giả, output logits (4,43). Phép kiểm này không đánh giá chất lượng trên GTSRB. `python -m scripts.poison_comparison` tạo hình ảnh tổng hợp sạch và poison, không ghi đè tập dữ liệu. Các test trong `tests/test_poison_protocol.py` kiểm vị trí patch, tỷ lệ, seed và bất biến mẫu gốc.

Để kiểm tra baseline sạch, dùng `python -m scripts.check_checkpoint <run_dir> --model clean`. Run mới ghi thêm tên optimizer/hàm loss trong `metadata.json`; metadata lịch sử giữ nguyên, tên lớp của run cũ được đối chiếu từ commit nguồn. [Hồ sơ BA-8](../reports/ba8-baseline-review.md) tổng hợp epoch tốt nhất theo history, hyperparameters, CA có mẫu số và kiểm chứng clean checkpoint ba seed.
