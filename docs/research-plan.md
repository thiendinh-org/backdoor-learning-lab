# Kế hoạch nghiên cứu: BadNets trên GTSRB

Trạng thái: bản đề xuất để nhóm review; chưa có kết quả thực nghiệm.

## Câu hỏi nghiên cứu

1. Một CNN nhỏ có đạt độ chính xác phân loại ảnh sạch như thế nào trên GTSRB?
2. Với cùng kiến trúc và ngân sách huấn luyện, dirty-label all-to-one poisoning ảnh hưởng thế nào đến clean accuracy (CA) và attack success rate (ASR)?
3. Clean fine-tuning trên dữ liệu tin cậy thay đổi CA và ASR thế nào so với checkpoint backdoor trước phòng thủ?

## Phạm vi

GTSRB 43 lớp; ảnh RGB 32×32; CNN nhỏ; trigger patch cố định; BadNets dirty-label all-to-one; phòng thủ clean fine-tuning. Không khẳng định kết quả trước khi có output thực nghiệm. Các thông số dưới đây là đề xuất ban đầu, cần nhóm chấp thuận và khóa trước khi chạy.

## Protocol dự kiến

- Phân chia train/validation từ tập train chính thức theo lớp, seed cố định; tập test chính thức chỉ dùng đánh giá cuối. Không dùng test để chọn epoch, tham số hoặc trigger. Kiểm tra trùng ảnh và rò rỉ theo chuỗi cảnh khi metadata cho phép.
- Đề xuất chia theo track train/validation/defense xấp xỉ 70/20/10, seed 42; chọn mô hình theo CA validation. Dành một tập con sạch, tin cậy tách khỏi dữ liệu dùng train mô hình backdoor để fine-tune; ghi số lượng và phân bố từng lớp. Không dùng validation/test để fine-tune.
- Đề xuất trigger patch trắng 4×4 ở góc dưới phải trên ảnh 32×32, áp dụng trước chuẩn hóa; target class 0; poison rate 10% của tập train tấn công. Chỉ chọn ảnh non-target để gắn trigger và đổi nhãn sang target; lưu seed, chỉ số mẫu và mẫu minh họa.
- Ba điều kiện: CNN huấn luyện sạch; CNN cùng kiến trúc và cấu hình huấn luyện trên tập bị poisoning; checkpoint backdoor sau clean fine-tuning. Xác định learning rate, epochs, batch size và quy tắc chọn checkpoint trong config trước khi chạy.
- CA = số dự đoán đúng / tổng số ảnh test sạch. ASR = số ảnh test có nhãn gốc khác target mà sau khi gắn trigger được dự đoán thành target / tổng số ảnh test có nhãn gốc khác target. Báo cáo mẫu số; tính CA và ASR cho cả ba mô hình.
- Chạy tối thiểu ba seed nếu tài nguyên cho phép; lưu từng kết quả cùng trung bình và độ lệch chuẩn. Nếu chỉ chạy một seed, nêu rõ hạn chế, không kết luận về độ ổn định.
- Mỗi run lưu cấu hình, seed, phiên bản phần mềm, mã/commit, checkpoint, lịch sử huấn luyện, CA, ASR, mẫu số và run ID. Báo cáo bảng đối chiếu và chênh lệch trước/sau defense; phân biệt quan sát và suy đoán.

## Giới hạn

Patch và target chỉ đại diện một cấu hình tấn công; fine-tuning không đảm bảo loại bỏ mọi backdoor. Cần công bố kích thước tập sạch, phân bố lớp, khả năng trùng ảnh, tính ngẫu nhiên và chi phí tính toán. Sơ đồ, cấu hình và kết quả cuối phải đối chiếu với mã và log thực tế.
